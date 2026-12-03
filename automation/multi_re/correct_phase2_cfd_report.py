"""Correct a legacy template sentence only in the two newly generated study reports."""
from pathlib import Path
import argparse,json
p=argparse.ArgumentParser();p.add_argument('study',choices=['multi_re_pilot_v1','multi_re_extended_v1']);args=p.parse_args()
root=Path('/home/han123/CFD_AI/automation/runs')/args.study
assert json.loads((root/'result.json').read_text())['exit_code']==0
path=root/'analysis/REPORT.md';text=path.read_text();backup=path.with_name('REPORT_engine_original.md')
if not backup.exists():
    with backup.open('x') as f:f.write(text)
sentence='本次复用试运行中已稳态的 Re=100、100×100 结果；物性、网格、时间步与稳态判据完全一致。来源记录在该算例 status.json 的 reused_from。'
values=[e['Re'] for e in json.loads((root/'config.json').read_text())['experiments']]
text=text.replace(sentence,'本study仅包含新计算的Re='+','.join(map(str,values))+'工况；每个Re的粗网格从静止开始，细网格只从同Re粗网格初始化。原有Re100/400/1000参考场由多Re学习流程只读复用，不属于本study重新计算的工况。')
path.write_text(text);print('Corrected phase-two report wording; engine-generated version preserved:',backup)
