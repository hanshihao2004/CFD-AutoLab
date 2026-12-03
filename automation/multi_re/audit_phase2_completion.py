"""Requirement-by-requirement current-state completion gate, never run to relabel partial work."""
import sys,json,csv,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,'/home/han123/CFD_AI/scripts/multi_re')
from common import *
from PIL import Image
import pymupdf
cfg=protocol();checks=[]
def check(name,passed,evidence):
    checks.append(dict(requirement=name,passed=bool(passed),evidence=evidence))
for name in ['prepare_multi_re','train_multi_re','benchmark_multi_re','evaluate_multi_re','plot_multi_re']:
    check('Entry '+name,(ROOT/'scripts'/(name+'.py')).is_file(),str(ROOT/'scripts'/(name+'.py')))
check('Frozen complete configuration and README',PROTOCOL.is_file() and (PHASE/'README.md').is_file(),sha(PROTOCOL))
for rv in sorted(map(int,cfg['source_cases'])):
    case=ROOT/cfg['source_cases'][str(rv)];s=json.loads((case/'status.json').read_text());d=json.loads((DATA/f'Re{rv}.json').read_text())
    check(f'Independent steady CFD reference Re{rv}',s['state']=='completed' and s['steady'] and abs(s['nu']-1/rv)<1e-12,dict(case=str(case),state=s['state'],mesh=s['mesh'],time=s.get('final_time')))
    check(f'Balanced dataset Re{rv}, pressure and provenance',d['samples']==10000 and d['source_sha256']==sha(case/'exports/fullfield.csv') and d['npz_sha256']==sha(DATA/f'Re{rv}.npz') and d['csv_sha256']==sha(DATA/f'Re{rv}.csv'),d)
for phase,model_names,cases,figures in [('pilot',['pilot_three','legacy_Re100'],4,6),('full',['full_two','full_four','full_six','legacy_Re100'],16,13)]:
    v=json.loads((RESULTS/'comparison'/f'{phase}_verification.json').read_text());status=json.loads((RESULTS/'comparison'/f'{phase}_evaluation_status.json').read_text())
    check(phase+' benchmark/evaluation with no omitted cases',v['passed'] and len(v['cases'])==cases and status['models']==model_names,str(RESULTS/'comparison'/f'{phase}_verification.json'))
    check(phase+' interpolation/extrapolation classification',all(r['kind']==('in_distribution' if int(r['Re'])==100 else 'extrapolation' if phase=='pilot' or int(r['Re'])==1200 else 'interpolation') for r in csv.DictReader((RESULTS/'comparison'/f'{phase}_metrics.csv').open())),str(RESULTS/'comparison'/f'{phase}_metrics.csv'))
    all_rows=list(csv.DictReader((RESULTS/'comparison'/f'{phase}_metrics.csv').open()))
    for kind in ['interpolation','extrapolation']:
        selected=[r for r in all_rows if r['kind']==kind]
        if selected:
            path=RESULTS/kind/f'{phase}_metrics.csv'
            saved=list(csv.DictReader(path.open())) if path.exists() else []
            check(phase+' separately exported '+kind+' results',saved==selected,str(path))
    summary_path=RESULTS/'comparison'/f'{phase}_group_summary.csv'
    groups=list(csv.DictReader(summary_path.open())) if summary_path.exists() else []
    check(phase+' per-condition group summaries',bool(groups) and all(int(r['condition_count'])==(1 if phase=='pilot' or r['kind']=='extrapolation' else 2) for r in groups),str(summary_path))
    scalers=json.loads((RESULTS/'comparison'/f'{phase}_scaler_verification.json').read_text())
    check(phase+' train-only scalers and validation-only selection',len(scalers)==len(model_names)-1 and all(r['normalization_train_only_verified'] and r['selected_epoch_is_validation_minimum'] for r in scalers),scalers)
    figure_root=RESULTS/'figures'/phase;registry=json.loads((figure_root/'qa/figure_registry.json').read_text());audits=json.loads((figure_root/'qa/audit_summary.json').read_text())
    check(phase+' complete requested figure groups',len(registry)==figures,registry)
    check(phase+' final source/PDF audits',all(a['exit_code']==0 for a in audits),str(figure_root/'qa/audit_summary.json'))
    manual=json.loads((figure_root/'qa/manual_review.json').read_text())
    check(phase+' all panels manually reviewed',manual['passed'] and manual['panels_reviewed']==sum(r['panels'] for r in registry),manual)
    expected_panels={(r['figure'],letter) for r in registry for letter in 'abcdefghi'[:r['panels']]}
    reviewed_panels={(r['figure'],r['panel']) for r in manual['reviews'] if r['passed'] and r['pdf_sha256']==sha(figure_root/(r['figure']+'.pdf'))}
    check(phase+' review bound to every current PDF panel',reviewed_panels==expected_panels,str(figure_root/'qa/manual_review.json'))
    sources=figure_root/'source_data';manifest=json.loads((sources/'manifest.json').read_text())
    check(phase+' figure source snapshot integrity',bool(manifest) and all(sha(sources/name)==digest for name,digest in manifest.items()),str(sources/'manifest.json'))
    for r in registry:
        stem=r['figure'];ok=True
        for ext in ['pdf','svg','png','tiff']:
            f=figure_root/(stem+'.'+ext);ok &= f.exists() and f.stat().st_size>1000
            if ext=='svg':ok &= '<text' in f.read_text()
            if ext in ['png','tiff']:
                with Image.open(f) as im:ok &= min(im.info.get('dpi',(0,0)))>599
            if ext=='pdf':
                with pymupdf.open(f) as doc:ok &= len(doc)==1
        a=json.loads((figure_root/'qa'/(stem+'.alignment.json')).read_text());ok &= not any(f.get('level')=='FAIL' for f in a.get('findings',[]))
        check(phase+'/'+stem+' final formats and alignment',ok,str(figure_root/(stem+'.pdf')))
for run in ['pilot_three','full_two','full_four','full_six']:
    s=json.loads((MODELS/run/'selection.json').read_text())
    expected_train=cfg['pilot']['train'] if run=='pilot_three' else cfg['ablations'][run.removeprefix('full_')]
    check(run+' exact declared training conditions',s['train_Re']==expected_train and s['validation_Re']==[300],dict(expected=expected_train,observed=s['train_Re']))
    check(run+' actual ROCm training and preserved selected weights',s['hip'] and '880M' in s['device'] and s['model_sha256']==sha(MODELS/run/'best.pth') and (RESULTS/'training'/run/'history.csv').is_file(),s)
resume=json.loads((PHASE/'inspection/gpu_resume_test.json').read_text())
check('GPU optimizer and RNG recovery verified',resume['passed'] and resume['gpu_shuffle_sequence_restored'] and resume['max_parameter_difference_continuous_vs_resumed']<2e-6,resume)
old=json.loads((PHASE/'inspection/preexisting_sources_sha256.json').read_text());check('All preexisting AutoLab sources/results unchanged',all(sha(ROOT/name)==h for name,h in old.items()),dict(files=len(old)))
original=subprocess.run([str(ROOT/'automation/.venv/bin/python'),str(ROOT/'automation/verify_originals.py')],capture_output=True,text=True)
check('Original947 files unchanged',original.returncode==0,json.loads(original.stdout))
check('Research report with measured results',(RESULTS/'阶段研究报告.md').is_file(),str(RESULTS/'阶段研究报告.md'))
report=dict(complete=all(c['passed'] for c in checks),requirements=checks)
writejson(PHASE/'completion_audit.json',report)
print(json.dumps(dict(complete=report['complete'],checks=len(checks),failed=[c['requirement'] for c in checks if not c['passed']]),indent=2))
raise SystemExit(0 if report['complete'] else 1)
