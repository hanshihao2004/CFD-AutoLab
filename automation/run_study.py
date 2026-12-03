#!/usr/bin/env python3
"""CFD-AutoLab: serial, isolated OpenFOAM cavity experiments (Linux/WSL)."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

# Bound numeric libraries before importing them.
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import yaml
from core.foam import field, generate, control
from core.analysis import postprocess, mesh_compare

ROOT = Path(__file__).resolve().parent


def save(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(c):
    if c['solver'].get('pressure_solver','PCG') not in ('PCG','GAMG'):
        raise ValueError('pressure_solver must be PCG or GAMG')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', str(c['study'])):
        raise ValueError('study must be a simple directory name')
    for section, keys in {'fluid':['U','L','thickness'], 'solver':['max_time','checkpoint_interval','delta_t_max','target_co','abort_co'], 'steady':['min_time','relative_rate','consecutive'], 'resources':['threads','memory_mb','wall_seconds','max_cells','min_free_gb']}.items():
        for key in keys:
            v = c[section][key]
            if isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f'{section}.{key} must be positive and finite')
    if c['resources']['threads'] != 1:
        raise ValueError('Version 1 supports one thread and serial execution only')
    if c['steady']['consecutive'] != int(c['steady']['consecutive']):
        raise ValueError('consecutive must be an integer')
    if c['solver']['abort_co'] <= c['solver']['target_co']:
        raise ValueError('abort_co must exceed target_co')
    seen = set()
    for e in c['experiments']:
        if isinstance(e['Re'], bool) or not math.isfinite(e['Re']) or e['Re'] <= 0:
            raise ValueError('Re must be positive')
        for n in e['meshes']:
            if isinstance(n,bool) or not isinstance(n,int) or n < 4 or n*n > c['resources']['max_cells']:
                raise ValueError('Invalid mesh or cell limit exceeded')
            if (e['Re'],n) in seen:
                raise ValueError('Duplicate experiment')
            seen.add((e['Re'],n))
    if not seen:
        raise ValueError('No experiments')


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def command(args, case, log, cfg, deadline):
    def limits():
        cap = int(cfg['resources']['memory_mb'] * 1024**2)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        os.nice(10)
    if time.monotonic() >= deadline:
        raise TimeoutError('Per-case wall time exhausted')
    max_co = 0.0
    pending = ''
    with log.open('x') as output, log.open() as reader:
        proc = subprocess.Popen(args, cwd=case, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=limits)
        try:
            while True:
                pending += reader.read()
                split = pending.rfind('\n')
                chunk,pending = (pending[:split+1],pending[split+1:]) if split>=0 else ('',pending)
                co = re.findall(r'Courant Number mean:\s*\S+\s+max:\s*(\S+)', chunk)
                for v in co:
                    value = float(v)
                    if not math.isfinite(value) or value > cfg['solver']['abort_co']:
                        raise RuntimeError(f'Courant safety limit exceeded: {v}')
                    max_co = max(max_co, value)
                if proc.poll() is not None:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('Per-case wall time exhausted')
                time.sleep(0.2)
            if proc.returncode:
                raise RuntimeError(f'{args[0]} exited {proc.returncode}; see {log}')
        finally:
            stop(proc)
    text = log.read_text()
    for v in re.findall(r'Courant Number mean:\s*\S+\s+max:\s*(\S+)', text):
        value = float(v)
        if not math.isfinite(value) or value > cfg['solver']['abort_co']:
            raise RuntimeError('Courant safety limit exceeded')
        max_co = max(max_co, value)
    if 'FOAM FATAL' in text or re.search(r'^Floating point exception(?:\s|$)',text,re.M):
        raise RuntimeError(f'OpenFOAM failure: {log}')
    return max_co


def times(case):
    return sorted((float(p.name), p) for p in case.iterdir()
                  if p.is_dir() and re.fullmatch(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?', p.name))


def steady_eligible(time_value, rate, cfg):
    # OpenFOAM decimal time accumulation can fall a few 1e-11 below t*=10.
    # This tolerance applies only to the time boundary, never the rate threshold.
    convective_time=time_value*cfg['fluid']['U']/cfg['fluid']['L']
    return convective_time >= cfg['steady']['min_time']-1e-9 and rate < cfg['steady']['relative_rate']


def steady_streak(history, cfg):
    count=0;later=None
    interval=cfg['solver']['checkpoint_interval']*cfg['fluid']['L']/cfg['fluid']['U']
    for point in reversed(history):
        if later is not None and not (0 < later-point['time'] <= interval*(1+1e-7)):
            break
        if not steady_eligible(point['time'],point['relative_rate'],cfg):break
        count+=1;later=point['time']
    return count


def experiment(study, cfg, re_value, n, resume):
    case = study/f'Re{re_value:g}_N{n}'
    signature = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    status = case/'status.json'
    if case.exists():
        if not resume:
            raise FileExistsError(f'{case} exists; use --resume or a new study name')
        state = json.loads(status.read_text())
        if state['config_sha256'] != signature:
            raise ValueError('Resume configuration changed; use a new study name')
        if state['state'] == 'completed':
            if 'error' in state:
                state.setdefault('previous_errors',[]).append(state.pop('error'))
                save(status,state)
            print(f'Skipping completed {case.name}', flush=True)
            return
    else:
        shutil.copytree(ROOT/'templates/cavity', case)
        state = dict(state='created', Re=re_value, mesh=n, config_sha256=signature,
                     nu=cfg['fluid']['U']*cfg['fluid']['L']/re_value,
                     steady=False, consecutive=0, history=[], max_courant=0, elapsed_seconds=0)
        save(status, state)
        generate(case, cfg, re_value, n)
    logdir = case/'logs'
    logdir.mkdir(exist_ok=True)
    started = time.monotonic()
    elapsed_before = state.get('elapsed_seconds',0)
    deadline = started + cfg['resources']['wall_seconds'] - state.get('elapsed_seconds',0)
    def run(args):
        return command(args, case, logdir/f'{time.time_ns()}_{args[0]}.log', cfg, deadline)
    try:
        if 'error' in state:
            state.setdefault('previous_errors',[]).append(state.pop('error'))
        if not (case/'constant/polyMesh/points').exists():
            state['state'] = 'meshing'; save(status,state)
            run(['blockMesh'])
        run(['checkMesh'])
        check = sorted(logdir.glob('*_checkMesh.log'))[-1].read_text()
        if 'Mesh OK.' not in check:
            raise RuntimeError('checkMesh did not report Mesh OK')
        # A steady coarser grid at the SAME Re supplies only an initial guess.
        # The target still advances independently and must pass its own steady test.
        if times(case)[-1][0]==0 and 'initialization' not in state:
            sources=[]
            for candidate in study.glob(f'Re{re_value:g}_N*'):
                if candidate==case or not (candidate/'status.json').exists():continue
                record=json.loads((candidate/'status.json').read_text())
                if record['state']=='completed' and record['steady'] and record['mesh']<n:
                    sources.append((record['mesh'],candidate,record))
            if sources and cfg.get('initialization','coarse_steady')=='coarse_steady':
                _,source,source_record=max(sources,key=lambda item:item[0])
                if not shutil.which('mapFields'):raise RuntimeError('mapFields is required for coarse steady initialization')
                control(case,0,1,1,.001)
                run(['mapFields',str(source),'-consistent','-sourceTime','latestTime','-mapMethod','cellPointInterpolate'])
                field(case/'0/U',n*n,3);field(case/'0/p',n*n)
                state['initialization']=dict(method='mapFields cellPointInterpolate',source=str(source.relative_to(ROOT)),
                    source_mesh=source_record['mesh'],source_time=source_record['final_time'],same_Re=True)
            else:state['initialization']=dict(method='rest')
            save(status,state)
        state['state'] = 'solving'; save(status,state)
        U,L = cfg['fluid']['U'],cfg['fluid']['L']
        # icoFoam v2606 uses a fixed timestep. Do not rely on adjustTimeStep.
        dt_limit = min(cfg['solver']['delta_t_max'], cfg['solver']['target_co']*L/(n*U))
        current, folder = times(case)[-1]
        if abs(current-state.get('final_time',0)) > 1e-9:
            # A checkpoint may have been written just before an interrupted status update.
            state['consecutive'] = 0
            state['steady'] = False
        else:
            state['consecutive']=steady_streak(state['history'],cfg)
            state['steady']=state['consecutive']>=cfg['steady']['consecutive']
        previous = field(folder/'U',n*n,3)
        max_time = cfg['solver']['max_time']*L/U
        interval = cfg['solver']['checkpoint_interval']*L/U
        while current < max_time-1e-9 and not state['steady']:
            if shutil.disk_usage(case).free < cfg['resources']['min_free_gb']*1024**3:
                raise RuntimeError('Disk free-space limit reached')
            end = min(current+interval, max_time)
            steps = math.ceil((end-current)/dt_limit)
            control(case,current,end,steps,(end-current)/steps)
            state['max_courant'] = max(state['max_courant'],run(['icoFoam']))
            actual,folder = times(case)[-1]
            if abs(actual-end) > 1e-7*max(1,end):
                raise RuntimeError(f'Solver did not reach checkpoint {end}: {actual}')
            velocity = field(folder/'U',n*n,3)
            # Relative field change per convective time, independent of checkpoint spacing.
            rate = float(np.linalg.norm(velocity-previous)/max(np.linalg.norm(velocity),1e-30)/((actual-current)*U/L))
            eligible = steady_eligible(actual,rate,cfg)
            state['consecutive'] = state['consecutive']+1 if eligible else 0
            state['steady'] = state['consecutive'] >= cfg['steady']['consecutive']
            state['history'].append(dict(time=actual,relative_rate=rate))
            state['final_time'] = actual
            state['elapsed_seconds'] = elapsed_before+time.monotonic()-started
            save(status,state)
            print(f'{case.name}: t={actual:g}, relative rate={rate:.3e}, steady={state["steady"]}',flush=True)
            previous,current = velocity,actual
        state['state'] = 'postprocessing'; save(status,state)
        run(['postProcess','-func','writeCellCentres','-latestTime'])
        run(['postProcess','-func','vorticity','-latestTime'])
        postprocess(case,cfg,re_value,n,state)
        state['state'] = 'completed' if state['steady'] else 'not_converged'
    except BaseException as exc:
        state['state'] = 'interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed'
        state['error'] = str(exc) or type(exc).__name__
        raise
    finally:
        state['elapsed_seconds'] = elapsed_before+time.monotonic()-started
        save(status,state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config/trial.yaml')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text()); validate(cfg)
    if args.dry_run:
        for e in cfg['experiments']:
            for n in e['meshes']:
                print(f'Re={e["Re"]:g}, {n}x{n}, nu={cfg["fluid"]["U"]*cfg["fluid"]["L"]/e["Re"]:g}, serial')
        return 0
    # One lock across ALL studies, automatically released on process death.
    with (ROOT/'.run.lock').open('a+') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another AutoLab study is running')
        for app in ('blockMesh','checkMesh','icoFoam','postProcess'):
            if not shutil.which(app): raise RuntimeError(f'{app} unavailable: source OpenFOAM bashrc first')
        study = ROOT/'runs'/cfg['study']; study.mkdir(parents=True,exist_ok=True)
        if not args.analyze_only:
            snapshot = study/'config.json'
            if snapshot.exists() and json.loads(snapshot.read_text()) != cfg:
                raise ValueError('Study config differs from snapshot: choose a new study name')
            save(snapshot,cfg)
            failures = []
            for e in cfg['experiments']:
                for n in e['meshes']:
                    try:
                        experiment(study,cfg,e['Re'],n,args.resume)
                        record=json.loads((study/f'Re{e["Re"]:g}_N{n}'/'status.json').read_text())
                        if record['state']!='completed':
                            from summarize_study import summarize
                            summarize(cfg)
                            save(study/'result.json',dict(exit_code=2,stopped_at=f'Re{e["Re"]:g}_N{n}',
                                reason='Steady criterion not met; later cases were not started.'))
                            return 2
                    except Exception as exc:
                        failures.append(str(exc)); print(str(exc),file=sys.stderr)
                        # Fail fast: later high resolution jobs must not start after a failure.
                        save(study/'failure.json',dict(error=str(exc))); return 1
        from summarize_study import summarize
        audit=summarize(cfg)
        states = {p.parent.name:json.loads(p.read_text())['state'] for p in study.glob('Re*/status.json')}
        code = 0 if states and all(s=='completed' for s in states.values()) and not audit['incomplete'] else 2
        save(study/'result.json',dict(cases=states,exit_code=code))
        return code


if __name__ == '__main__':
    try: sys.exit(main())
    except KeyboardInterrupt: sys.exit(130)
    except Exception:
        traceback.print_exc(); sys.exit(1)
