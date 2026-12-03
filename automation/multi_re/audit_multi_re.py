from pathlib import Path
import argparse,json,subprocess,sys,hashlib
import pymupdf
p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],default='pilot');args=p.parse_args()
base=Path('/home/han123/CFD_AI');code=base/'scripts/multi_re';root=base/'results/multi_re/stage2_20261121/figures'/args.phase;qa=root/'qa'
jobs=[('source',[sys.executable,str(code/'validate_figure.py'),str(code/'plot.py'),'--json'])]
registry=json.loads((qa/'figure_registry.json').read_text());assert registry
for r in registry:
    pdf=root/(r['figure']+'.pdf')
    jobs += [(pdf.stem+'.text',[sys.executable,str(code/'audit_pdf_text.py'),str(pdf),'--min-pt','5','--json']),
        (pdf.stem+'.collision',[sys.executable,str(code/'audit_figure_collisions.py'),str(pdf),'--json-out',str(qa/(pdf.stem+'.collision.json')),'--overlay-pdf',str(qa/(pdf.stem+'.collision-overlay.pdf'))])]
results=[]
for name,command in jobs:
    result=subprocess.run(command,capture_output=True,text=True);(qa/(name+'.log')).write_text(result.stdout+result.stderr)
    results.append(dict(audit=name,exit_code=result.returncode))
for r in registry:
    with pymupdf.open(root/(r['figure']+'.pdf')) as d:
        assert len(d)==1;d[0].get_pixmap(dpi=180).save(qa/(r['figure']+'.preview.png'))
assert all(hashlib.sha256((root/'source_data'/n).read_bytes()).hexdigest()==h for n,h in json.loads((root/'source_data/manifest.json').read_text()).items())
(qa/'audit_summary.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
raise SystemExit(int(any(r['exit_code'] for r in results)))
