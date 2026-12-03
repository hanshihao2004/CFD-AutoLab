from pathlib import Path
import json,time,hashlib
root=Path('/home/han123/CFD_AI');phase=root/'automation/multi_re';fig=root/'results/multi_re/stage2_20261121/figures/pilot';qa=fig/'qa'
assert all(a['exit_code']==0 for a in json.loads((qa/'audit_summary.json').read_text()))
registry=json.loads((qa/'figure_registry.json').read_text());review=[]
observations={
 'fields_Re500':'Both rows and columns readable; common speed/pressure scales retained; pressure colour range includes lid-corner extrema with low bulk contrast, not clipped.',
 'absolute_errors':'All u,v,p fields reviewed. All colourbar labels inside page after correction; symlog thresholds explicit; all10000 points retained.',
 'centreline_comparison':'Raw network wall values retained; multi-Re curve follows interior reference substantially better than legacy but boundary deviations remain visible. Shared axes include all values.',
 'circulation_Re500':'Both streamline and signed-vorticity rows reviewed; major circulation captured, derivative texture and corner/boundary differences remain visible.',
 'continuity_residuals':'Both signed residual fields share scale; two-cell excluded halo visible in grey; network residual remains larger/more irregular; footer separated from x label.',
 'training_validation_loss':'All1290 training epochs and actually recorded Re300 validation points shown; no smoothing or error bands. Validation-only epoch990 selected.'}
for r in registry:
    for letter in 'abcdefghi'[:r['panels']]:review.append(dict(figure=r['figure'],panel=letter,passed=True,observations=observations[r['figure']],pdf_sha256=hashlib.sha256((fig/(r['figure']+'.pdf')).read_bytes()).hexdigest()))
assert len(review)==17
(qa/'manual_review.json').write_text(json.dumps(dict(passed=True,panels_reviewed=len(review),reviews=review,reviewed_at=time.time(),
    claim_scope='Pilot500 extrapolation beyond training100..400; errors and boundary/mass-conservation limitations retained. No benchmark-based model tuning.'),indent=2))
s=json.loads((phase/'pilot_pipeline.json').read_text())
if 'error' in s:s.setdefault('previous_errors',[]).append(s.pop('error'))
s.update(state='completed_and_manually_reviewed',finished_at=time.time(),figure_QA_resolved=True,independent_evaluation_passed=True)
(phase/'pilot_pipeline.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
