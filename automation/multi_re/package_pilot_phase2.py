from pathlib import Path
import json,csv,shutil,zipfile,hashlib
import pymupdf
r=Path('/home/han123/CFD_AI');result=r/'results/multi_re/stage2_20261121';fig=result/'figures/pilot';qa=fig/'qa'
assert json.loads((qa/'manual_review.json').read_text())['passed']
assert json.loads((result/'comparison/pilot_verification.json').read_text())['passed']
out=Path('/mnt/c/Users/14581/Documents/Codex/2026-11-19/referenced-chatgpt-conversation-this-is-an/outputs/phase2_pilot');out.mkdir(exist_ok=False)
registry=json.loads((qa/'figure_registry.json').read_text());book=pymupdf.open()
for item in registry:
    with pymupdf.open(fig/(item['figure']+'.pdf')) as d:book.insert_pdf(d)
book.set_toc([[1,f['figure'],i+1] for i,f in enumerate(registry)])
book.save(out/'第二阶段小规模流程结果.pdf');book.close()
for name in ['pilot_metrics.csv','pilot_continuity.csv','pilot_group_summary.csv','pilot_verification.json','pilot_scaler_verification.json']:
    shutil.copyfile(result/'comparison'/name,out/name)
model=r/'models/multi_re/stage2_20261121/pilot_three'
for name in ['selection.json','normalization.json']:shutil.copyfile(model/name,out/name)
(out/'阅读说明.txt').write_text('第二阶段小规模流程已完成：Re100/200/400训练，Re300整工况验证，Re500独立OpenFOAM参考场测试。\nRe500高于本阶段训练上限400，因此本图册标记为外推。新模型速度整体相对L2约9.51%，旧Re100模型约45.75%；这些数值针对共同100×100采样，原生200×200全场指标仍在WSL各测试目录中。\n所有六图和17个面板完成自动及人工检查。网络未显式施加壁面与连续性约束，中心线壁面偏差和较大的导数残差如实保留。\n完整Re100/200/400/600/800/1000训练，以及500/700插值和1200外推研究仍在继续。本文件不宣称全部第二阶段完成。\n')
with zipfile.ZipFile(out/'第二阶段小规模流程包.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in fig.rglob('*'):
        if p.is_file():z.write(p,'figures/'+p.relative_to(fig).as_posix())
    for p in model.iterdir():
        if p.is_file():z.write(p,'model/'+p.name)
    for p in (result/'training/pilot_three').iterdir():
        if p.is_file():z.write(p,'training/'+p.name)
    for p in out.iterdir():
        if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
with zipfile.ZipFile(out/'第二阶段小规模流程包.zip') as z:assert z.testzip() is None
print(out)
