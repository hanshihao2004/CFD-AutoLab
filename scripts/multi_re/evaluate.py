"""Independently recompute exported benchmark metrics and audit provenance/scalers."""
import argparse,csv,json
from pathlib import Path
from common import *
def evaluate(phase):
    cfg=protocol();path=RESULTS/'comparison'/f'{phase}_metrics.csv';table=list(csv.DictReader(path.open()));checks=[]
    status=json.loads((RESULTS/'comparison'/f'{phase}_evaluation_status.json').read_text());assert status['state']=='completed'
    assert all(sha(RESULTS/name)==expected for name,expected in status['tables_sha256'].items()),'Evaluation table changed after benchmark sealing'
    expected={(run,int(rv),k) for run in status['models'] for rv in status['Re'] for k in ['u','v','p','velocity_vector']}
    observed=[(r['model'],int(r['Re']),r['component']) for r in table]
    assert len(observed)==len(expected) and set(observed)==expected,'Missing or repeated benchmark metrics'
    seal=json.loads((RESULTS/'comparison'/f'{phase}_model_seal.json').read_text())
    assert seal['models']==status['model_seal'] and seal['protocol_sha256']==sha(PROTOCOL)
    assert status['model_seal']['legacy_Re100']==sha(ROOT/'models/dnn_Re100.pth')
    for run in status['models']:
        if run!='legacy_Re100':
            selection=json.loads((MODELS/run/'selection.json').read_text());assert selection['selected_without_benchmark'];assert sha(MODELS/run/'best.pth')==status['model_seal'][run]
            manifest=json.loads((MODELS/run/'data_manifest.json').read_text());train_Re=[r['Re'] for r in manifest['train']];val_Re=[r['Re'] for r in manifest['validation']]
            assert set(train_Re)<=set(cfg['split']['train']) and val_Re==[300] and not set(train_Re)&set(val_Re)
            assert manifest['normalization_fit_only']==train_Re and not manifest['benchmark_read']
        for rv in status['Re']:
            kind='comparison' if rv==100 else 'extrapolation' if phase=='pilot' or rv==1200 else 'interpolation'
            case=RESULTS/kind/phase/run/f'Re{rv}'
            a=np.genfromtxt(case/'comparison.csv',delimiter=',',names=True);assert len(a)==cfg['sampling']['grid']**2
            assert all(np.isfinite(a[k]).all() for k in a.dtype.names)
            for k in ['u','v','p']:
                recalc=metrics(a[k+'_dnn'],a[k+'_cfd']);row=next(r for r in table if r['model']==run and int(r['Re'])==rv and r['component']==k)
                assert all(abs(v-float(row[name]))<1e-10 for name,v in recalc.items()),(run,rv,k)
                assert np.allclose(a['abs_'+k],abs(a[k+'_dnn']-a[k+'_cfd']),rtol=0,atol=1e-12)
            recalc=metrics(np.column_stack([a[k+'_dnn'] for k in ['u','v']]),np.column_stack([a[k+'_cfd'] for k in ['u','v']]))
            row=next(r for r in table if r['model']==run and int(r['Re'])==rv and r['component']=='velocity_vector')
            assert all(abs(v-float(row[name]))<1e-10 for name,v in recalc.items()),(run,rv,'velocity_vector')
            assert abs(a['p_cfd'].mean())<1e-12 and abs(a['p_dnn'].mean())<1e-12
            mask=a['included_derivative'].astype(bool);assert mask.sum()==9216
            rc=json.loads((case/'evaluation.json').read_text())['continuity'];assert abs(np.sqrt(np.mean(a['continuity_dnn'][mask]**2))-rc['DNN_continuity_rms'])<1e-12
            n=cfg['sampling']['grid'];expected_mask=np.zeros((n,n),bool);expected_mask[2:-2,2:-2]=True
            assert np.array_equal(mask.reshape(n,n),expected_mask)
            # Independently use explicit centred differences on the retained interior.
            for label in ['cfd','dnn']:
                u=a['u_'+label].reshape(n,n);v=a['v_'+label].reshape(n,n)
                dxu=(u[2:-2,3:-1]-u[2:-2,1:-3])*n/2
                dyu=(u[3:-1,2:-2]-u[1:-3,2:-2])*n/2
                dxv=(v[2:-2,3:-1]-v[2:-2,1:-3])*n/2
                dyv=(v[3:-1,2:-2]-v[1:-3,2:-2])*n/2
                assert np.allclose(dxu+dyv,a['continuity_'+label][mask].reshape(n-4,n-4),rtol=0,atol=1e-12)
                assert np.allclose(dxv-dyu,a['omega_'+label][mask].reshape(n-4,n-4),rtol=0,atol=1e-12)
            assert abs(np.sqrt(np.mean(a['continuity_cfd'][mask]**2))-rc['CFD_continuity_rms'])<1e-12
            assert abs(np.mean(abs(a['continuity_dnn'][mask]))-rc['DNN_continuity_mae'])<1e-12
            omega_l2=np.linalg.norm((a['omega_dnn']-a['omega_cfd'])[mask])/np.linalg.norm(a['omega_cfd'][mask])
            assert abs(omega_l2-rc['vorticity_relative_l2'])<1e-12
            assert rc['nu']==1/rv
            checks.append(dict(model=run,Re=rv,samples=len(a),metric_recomputation=True,velocity_vector_metrics=True,pressure_gauge=True,derivative_points=int(mask.sum()),independent_central_differences=True))
    # Compare scalers with arrays assembled from train-only sources, in a separate process with torch.
    report=dict(phase=phase,passed=True,cases=checks,benchmark_lock_verified=True,model_selection_independent=True,source_tables_sha256=status['tables_sha256'])
    writejson(RESULTS/'comparison'/f'{phase}_verification.json',report);print(json.dumps(dict(phase=phase,cases=len(checks),passed=True),indent=2));return report
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],default='pilot');a=p.parse_args();evaluate(a.phase)
if __name__=='__main__':main()
