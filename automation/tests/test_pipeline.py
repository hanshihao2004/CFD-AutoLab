import copy
import fcntl
import subprocess
import sys
import tempfile
import time
import json
import unittest
from unittest import mock
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_study import validate, command, ROOT
import run_study
from core.foam import field,control
from core.vortex import poisson_dirichlet,streamfunction,vortices
from core.analysis import centerlines,interpolate_grid,metrics,ordered,postprocess,mesh_compare


class PipelineTests(unittest.TestCase):
    def test_steady_time_boundary_precision_and_resume_streak(self):
        from run_study import steady_eligible,steady_streak
        cfg=yaml.safe_load((ROOT/'config/trial.yaml').read_text())
        history=[dict(time=9.999999999981103,relative_rate=7.2e-8),
                 dict(time=10.999999999979167,relative_rate=5.5e-8),
                 dict(time=11.99999999997723,relative_rate=4.2e-8)]
        self.assertEqual(steady_streak(history,cfg),3)
        self.assertFalse(steady_eligible(9.99,1e-8,cfg))
        self.assertFalse(steady_eligible(10,1e-5,cfg))
        history[0]['time']=9.9
        self.assertEqual(steady_streak(history,cfg),2)

    def setUp(self):
        self.cfg=yaml.safe_load((ROOT/'config/trial.yaml').read_text())

    def test_config_rejects_resource_overflow_and_duplicates(self):
        validate(self.cfg)
        self.cfg['experiments'][0]['meshes']=[1000]
        with self.assertRaises(ValueError): validate(self.cfg)
        self.cfg['experiments'][0]['meshes']=[100,100]
        with self.assertRaises(ValueError): validate(self.cfg)

    def test_ascii_fields_and_size_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'U'
            p.write_text('FoamFile {format ascii;} internalField nonuniform List<vector> 2 ((1 2 3) (4 5 6));')
            np.testing.assert_allclose(field(p,2,3),[[1,2,3],[4,5,6]])
            with self.assertRaises(ValueError):field(p,3,3)
            p.write_text('FoamFile {format ascii;} internalField uniform (0 0 0);')
            self.assertEqual(field(p,9,3).shape,(9,3))
            p.write_text('FoamFile {format binary;} internalField uniform 0;')
            with self.assertRaises(ValueError):field(p,9)

    def test_even_mesh_midline_and_boundary_values(self):
        xy=np.array([.125,.375,.625,.875]);X,Y=np.meshgrid(xy,xy)
        vel=np.stack([X+2*Y,3*X-Y,np.zeros_like(X)],axis=2)
        a,b=centerlines(xy,xy,vel,1,1)
        np.testing.assert_allclose(a[1][1:-1],.5+2*xy)
        np.testing.assert_allclose(b[1][1:-1],3*xy-.5)
        self.assertEqual(tuple(a[1][[0,-1]]),(0,1))

    def test_grid_interpolation_is_exact_for_linear_field(self):
        x=np.linspace(.05,.95,10);X,Y=np.meshgrid(x,x)
        target=np.linspace(.1,.9,5);A,B=np.meshgrid(target,target)
        result=interpolate_grid((x,x,2*X-3*Y),target,target)
        np.testing.assert_allclose(result,2*A-3*B,atol=1e-14)

    def test_command_failure_and_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(RuntimeError):
                command([sys.executable,'-c','raise SystemExit(7)'],p,p/'fail.log',self.cfg,time.monotonic()+10)
            with self.assertRaises(TimeoutError):
                command([sys.executable,'-c','import time;time.sleep(10)'],p,p/'timeout.log',self.cfg,time.monotonic()+.3)

    def test_courant_abort_and_normal_banner(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            command([sys.executable,'-c','print("trapFpe: Floating point exception trapping enabled")'],p,p/'normal.log',self.cfg,time.monotonic()+10)
            with self.assertRaises(RuntimeError):
                command([sys.executable,'-c','print("Courant Number mean: 0.1 max: 1.2")'],p,p/'co.log',self.cfg,time.monotonic()+10)

    def test_lock_blocks_second_scheduler(self):
        with (ROOT/'.run.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:self.skipTest('Actual study is running')
            result=subprocess.run([sys.executable,str(ROOT/'run_study.py')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Another AutoLab study',result.stderr)

    def test_ghia_re100_anchor(self):
        for name,value in [('ghiau.txt',-.20581),('ghiav.txt',.05454)]:
            data=np.loadtxt(ROOT/'benchmarks'/name)
            self.assertEqual(data[np.isclose(data[:,0],.5),1][0],value)

    def test_checkpoint_write_uses_restored_step_index(self):
        with tempfile.TemporaryDirectory() as d:
            case=Path(d);(case/'system').mkdir();(case/'1/uniform').mkdir(parents=True)
            (case/'1/uniform/time').write_text('index 667;')
            control(case,1,1.015,10,.0015)
            text=(case/'system/controlDict').read_text()
            self.assertIn('writeInterval 677;',text)

    def test_nonconverged_case_stops_later_mesh(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=copy.deepcopy(self.cfg)
            cfg['study']='gate_test';cfg['experiments']=[dict(Re=100,meshes=[100,200])]
            config=root/'config.yaml';config.write_text(yaml.safe_dump(cfg))
            started=[]
            def fake_experiment(study,c,re_value,n,resume):
                started.append(n);case=study/f'Re{re_value:g}_N{n}';case.mkdir()
                (case/'status.json').write_text(json.dumps(dict(state='not_converged',steady=False)))
            with mock.patch.object(run_study,'ROOT',root),mock.patch.object(sys,'argv',['run_study.py','--config',str(config)]), \
                 mock.patch.object(run_study,'experiment',side_effect=fake_experiment),mock.patch.object(run_study.shutil,'which',return_value='/bin/true'), \
                 mock.patch('summarize_study.summarize',return_value=dict(incomplete=['case'])):
                self.assertEqual(run_study.main(),2)
            self.assertEqual(started,[100])

    def test_discrete_poisson_manufactured_solution(self):
        n=32;x=np.arange(1,n)/n;X,Y=np.meshgrid(x,x)
        exact=-np.sin(np.pi*X)*np.sin(np.pi*Y)
        eigenvalue=4*(np.cos(np.pi/n)-1)*n*n
        psi=poisson_dirichlet(eigenvalue*exact)
        np.testing.assert_allclose(psi[1:-1,1:-1],exact,atol=1e-13)
        result=vortices(psi)
        self.assertAlmostEqual(result['primary']['x'],.5,places=12)
        self.assertAlmostEqual(result['primary']['y'],.5,places=12)
        self.assertEqual(result['secondary_candidates'],[])

    def test_vorticity_reconstruction_second_order(self):
        errors=[]
        for n in (16,32):
            x=(np.arange(n)+.5)/n;X,Y=np.meshgrid(x,x)
            omega=-2*np.pi**2*np.sin(np.pi*X)*np.sin(np.pi*Y)
            psi=streamfunction(omega)
            nodes=np.linspace(0,1,n+1);A,B=np.meshgrid(nodes,nodes)
            errors.append(np.max(abs(psi+np.sin(np.pi*A)*np.sin(np.pi*B))))
        self.assertGreater(errors[0]/errors[1],3.9)

    def test_export_reordering_and_mesh_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            study=Path(d)
            cfg=copy.deepcopy(self.cfg)
            cfg['experiments']=[dict(Re=400,meshes=[4,8,16])]
            for n in (4,8):
                case=study/f'Re400_N{n}';folder=case/'1';folder.mkdir(parents=True)
                x=(np.arange(n)+.5)/n;X,Y=np.meshgrid(x,x)
                centres=np.column_stack([X.ravel(),Y.ravel(),np.full(n*n,.05)])
                u=np.column_stack([Y.ravel(),-X.ravel(),np.zeros(n*n)])
                def write(name,data):
                    values=['('+ ' '.join(map(str,row))+')' for row in data] if data.ndim==2 else list(map(str,data))
                    kind='vector' if data.ndim==2 else 'scalar'
                    (folder/name).write_text('FoamFile {format ascii;} internalField nonuniform List<'+kind+'> '+str(n*n)+' (\n'+'\n'.join(values[::-1])+'\n);')
                write('C',centres);write('U',u);write('p',(X+Y).ravel())
                write('vorticity',np.column_stack([np.zeros(n*n),np.zeros(n*n),np.full(n*n,-2)]))
                state=dict(nu=.0025,steady=True,history=[dict(time=1,relative_rate=1e-6)],final_time=1,state='completed')
                (case/'status.json').write_text(json.dumps(state))
                # Directory names may retain a floating-point tail beyond display precision.
                renamed=case/'0.999999999998'
                folder.rename(renamed)
                postprocess(case,cfg,400,n,state)
                exported=np.genfromtxt(case/'exports/fullfield.csv',delimiter=',',names=True)
                self.assertEqual(len(exported),n*n)
                np.testing.assert_allclose(exported['u'],exported['y'])
                result=json.loads((case/'exports/metrics.json').read_text())
                self.assertEqual(result['v(x)']['points_used'],16)
                self.assertEqual(result['omega_min'],-2)
            excluded=study/'Re400_N16';excluded.mkdir()
            (excluded/'status.json').write_text(json.dumps(dict(state='not_converged',steady=False)))
            mesh_compare(study,cfg)
            result=json.loads((study/'analysis/mesh_comparison.json').read_text())
            self.assertEqual(len(result['comparisons']),1)
            self.assertEqual(len(result['excluded']),1)
            self.assertLess(result['comparisons'][0]['velocity_relative_l2'],1e-12)


if __name__=='__main__':unittest.main()
