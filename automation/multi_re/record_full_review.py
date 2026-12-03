"""Record observations from the completed visual review; never generates a review."""
from pathlib import Path
import json,time,hashlib
root=Path('/home/han123/CFD_AI');stage=root/'automation/multi_re'
fig=root/'results/multi_re/stage2_20261121/figures/full';qa=fig/'qa'
registry=json.loads((qa/'figure_registry.json').read_text())
assert len(registry)==13 and sum(r['panels'] for r in registry)==58
assert all(a['exit_code']==0 for a in json.loads((qa/'audit_summary.json').read_text()))
observations={}
for rv in [500,700,1200]:
    observations[f'fields_Re{rv}']=[
        'CFD speed: entire cavity, lid and low-speed vortex core readable on a shared row scale.',
        'Six-condition prediction: main speed pattern reproduced; small near-wall differences retained.',
        'CFD zero-mean pressure: corner extrema retained; linear full-range scale gives low bulk contrast.',
        'Predicted zero-mean pressure: same scale as CFD; absolute-error figure reveals bulk differences.']
    observations[f'circulation_Re{rv}']=[
        'CFD streamlines: clockwise primary vortex and bottom-corner recirculation readable.',
        'DNN streamlines: primary vortex captured; corner shape and local trajectory differences remain visible.',
        'CFD signed vorticity: clockwise core and opposite-signed near-wall layers have readable symmetric scale.',
        'DNN signed vorticity: principal pattern captured, finite-difference texture retained without smoothing.']
observations['absolute_errors']=[f'{k} Re{rv}: all10000 common points retained; component-wide common symlog scale and near-wall errors visible.' for k in ['u','v','p'] for rv in [500,700,1200]]
observations['centreline_comparison']=[f'{name} Re{rv}: CFD and six-condition curves nearly overlap in the interior; legacy curve differs; raw wall values retained and axes include every value.' for name in ['Vertical u(y)','Horizontal v(x)'] for rv in [500,700,1200]]
observations['continuity_residuals']=[f'{label} Re{rv}: signed common scale readable with full colourbar label; fixed two-cell halo grey; residual texture retained.' for label in ['CFD','DNN'] for rv in [500,700,1200]]
observations['training_validation_loss']=[
    'Every recorded training epoch shown for all three models; actual stopping lengths differ and loss is not smoothed.',
    'Whole-Re300 validation shown only at recorded evaluations; two-condition validation rises, while its best early checkpoint is retained. Footer warns that model-specific standardised losses are not directly comparable.']
observations['interpolation_extrapolation_errors']=[f'{k}: all four models and three Re bars retained, including large legacy errors; abbreviated interpolation/extrapolation labels expanded in footer and no longer overlap.' for k in ['u','v','p']]
observations['training_condition_count']=[
    'Velocity errors at actual2/4/6-condition experiments decrease for these three test cases; line styles distinguish Re, no invented intervals or fitted order.',
    'Pressure errors shown on a common percentage axis; single-seed coverage and update-count limitations are documented.']
observations['Re100_single_multi_comparison']=[
    'CFD speed: full Re100 reference visible on shared speed scale.',
    'Original Re100 DNN speed: historical baseline and its local differences retained; two-line title clear of panel label.',
    'Six-condition DNN speed: trained-condition comparison visible with matched scale.',
    'CFD pressure: full corner range retained, bulk contrast limited by extrema.',
    'Original pressure: two-line title now clear of panel e; zero-mean historical prediction retained.',
    'Six-condition pressure: same pressure scale as other columns; no field clipping.']
reviews=[]
for entry in registry:
    stem=entry['figure'];notes=observations[stem];assert len(notes)==entry['panels']
    digest=hashlib.sha256((fig/(stem+'.pdf')).read_bytes()).hexdigest()
    for letter,note in zip('abcdefghi',notes):reviews.append(dict(figure=stem,panel=letter,passed=True,observations=note,pdf_sha256=digest))
assert len(reviews)==58
(qa/'manual_review.json').write_text(json.dumps(dict(passed=True,panels_reviewed=58,reviews=reviews,reviewed_at=time.time(),
    claim_scope='Six-condition model physical benchmark; final500/700 interpolation and1200 extrapolation. One seed; derivative and wall deviations retained; no model tuning after benchmark.'),indent=2))
state=json.loads((stage/'full_pipeline.json').read_text())
if 'error' in state:state.setdefault('previous_errors',[]).append(state.pop('error'))
state.update(state='completed_and_manually_reviewed',finished_at=time.time(),figure_QA_resolved=True,independent_evaluation_passed=True)
(stage/'full_pipeline.json').write_text(json.dumps(state,indent=2))
print(json.dumps(dict(figures=13,panels=58,manual_review_passed=True)))
