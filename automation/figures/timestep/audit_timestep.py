from pathlib import Path
import json,subprocess,sys,pymupdf
root=Path('/home/han123/CFD_AI/automation/figures/timestep')
jobs=[('source',[sys.executable,'validate_figure.py','plot_timestep.py','--json'])]
pdfs=sorted(root.glob('fig*.pdf'))
assert len(pdfs)==3
for pdf in pdfs:
    jobs += [(pdf.stem+'.text',[sys.executable,'audit_pdf_text.py',pdf.name,'--min-pt','5','--json']),
        (pdf.stem+'.collision',[sys.executable,'audit_figure_collisions.py',pdf.name,'--json-out',f'qa/{pdf.stem}.collision.json','--overlay-pdf',f'qa/{pdf.stem}.collision-overlay.pdf'])]
results=[]
for name,args in jobs:
    r=subprocess.run(args,cwd=root,capture_output=True,text=True)
    (root/'qa'/f'{name}.log').write_text(r.stdout+r.stderr)
    results.append(dict(audit=name,exit_code=r.returncode))
for pdf in pdfs:
    with pymupdf.open(pdf) as d:
        assert len(d)==1
        d[0].get_pixmap(dpi=180).save(root/'qa'/f'{pdf.stem}.preview.png')
(root/'qa/audit_summary.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
raise SystemExit(int(any(r['exit_code'] for r in results)))
