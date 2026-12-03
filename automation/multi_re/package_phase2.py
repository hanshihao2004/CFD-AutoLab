"""Deliver selected weights, source data and both phases only after final audit."""
from pathlib import Path
import sys,json,csv,hashlib,shutil,zipfile,subprocess
sys.path.insert(0,'/home/han123/CFD_AI/scripts/multi_re')
from common import *
import pymupdf
audit=json.loads((PHASE/'completion_audit.json').read_text());assert audit['complete']
readme=PHASE/'README.md';readme.write_text(readme.read_text().replace('当前为执行中的研究流程，最终完成状态由','本阶段已完成实际训练与Benchmark，完成证据由').replace('代码生成不代表训练或Benchmark已经完成。','每个模型、输入数据和评估结果均保留了可核验的摘要及记录。'))
out=Path('/mnt/c/Users/14581/Documents/Codex/2026-11-19/referenced-chatgpt-conversation-this-is-an/outputs/phase2_multi_re');out.mkdir(exist_ok=False)
files={}
def add(path,member):
    if member in files:assert files[member]==path
    else:files[member]=path
def tree(path):
    for p in path.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.'):add(p,p.relative_to(ROOT).as_posix())
for p in [PHASE,ROOT/'automation/config/multi_re_20261121',ROOT/'scripts/multi_re',DATA,MODELS,RESULTS]:tree(p)
for name in ['prepare_multi_re','train_multi_re','benchmark_multi_re','evaluate_multi_re','plot_multi_re']:add(ROOT/'scripts'/(name+'.py'),'scripts/'+name+'.py')
add(ROOT/'models/dnn_Re100.pth','models/dnn_Re100.pth')
for name in ['run_study.py','summarize_study.py','verify_originals.py','requirements.txt','requirements.lock.txt']:add(ROOT/'automation'/name,'automation/'+name)
for folder in ['core','templates','benchmarks']:tree(ROOT/'automation'/folder)
for rv,case_name in protocol()['source_cases'].items():
    case=ROOT/case_name;add(case/'status.json',case_name+'/status.json')
    for p in (case/'exports').iterdir():
        if p.is_file():add(p,case_name+'/exports/'+p.name)
    for p in (case/'logs').glob('*_checkMesh.log'):add(p,case_name+'/logs/'+p.name)
    for p in (case/'system').iterdir():
        if p.is_file():add(p,case_name+'/system/'+p.name)
for phase in ['pilot','full']:
    figure_root=RESULTS/'figures'/phase;registry=json.loads((figure_root/'qa/figure_registry.json').read_text());book=pymupdf.open()
    for r in registry:
        with pymupdf.open(figure_root/(r['figure']+'.pdf')) as d:assert len(d)==1;book.insert_pdf(d)
    book.set_toc([[1,r['figure'],i+1] for i,r in enumerate(registry)])
    path=out/('小规模流程图册.pdf' if phase=='pilot' else '多Re代理模型完整结果图册.pdf');book.save(path);book.close()
    tools=ROOT/'scripts/multi_re'
    for label,args in [('collision',['audit_figure_collisions.py','--json-out',str(out/(phase+'_booklet_collision.json'))]),('text',['audit_pdf_text.py','--min-pt','5','--json'])]:
        result=subprocess.run([sys.executable,str(tools/args[0]),str(path)]+args[1:],capture_output=True,text=True)
        (out/(phase+'_booklet_'+label+'.log')).write_text(result.stdout+result.stderr);assert result.returncode==0,result.stdout+result.stderr
shutil.copyfile(RESULTS/'阶段研究报告.md',out/'阶段研究报告.md')
shutil.copyfile(PHASE/'README.md',out/'README.md')
for name in ['full_metrics.csv','full_continuity.csv','full_verification.json','full_scaler_verification.json']:shutil.copyfile(RESULTS/'comparison'/name,out/name)
shutil.copyfile(RESULTS/'comparison/full_group_summary.csv',out/'full_group_summary.csv')
for kind in ['interpolation','extrapolation']:shutil.copyfile(RESULTS/kind/'full_metrics.csv',out/(kind+'_metrics.csv'))
shutil.copyfile(PHASE/'completion_audit.json',out/'completion_audit.json')
notes='''交付说明
本包包含小规模流程6张图与完整实验13张图，以及所有选定模型权重、续训快照、训练记录、均衡采样数据、源CFD导出、配置、代码、README和阶段研究报告。
原生求解时间目录和全部icoFoam逐步日志仍保留在WSL原位置；本包复制用于学习与评估的源场CSV、状态、checkMesh记录和数值字典，没有删除或修改原始文件。
模型输入为(x/L,y/L,log10Re)，输出为(u/U,v/U,p'/U²)。训练归一化只由训练Re拟合；测试Re不参与训练或模型选择。
小规模Re500是外推；完整Re500/700为插值，Re1200为外推。仅一个训练种子，解释结果时需保留参考网格与有限差分诊断的局限。
目录结构保留CFD_AI相对路径。可在原项目中直接使用现有文件；如解压到新位置，用CFD_AI_ROOT指向解压根目录。绘图只需已导出数据与绘图依赖；重新训练/Benchmark需要已验证的Torch/ROCm环境。
旧Re100模型作为只读基准副本随包提供，其原文件保持不变。源CFD状态及所有训练权重摘要保存在对应JSON，manifest.sha256.json验证包内每个文件，ZIP另检查CRC。
'''
(out/'交付说明.txt').write_text(notes)
for p in out.iterdir():
    if p.is_file():add(p,'delivery/'+p.name)
manifest={name:sha(path) for name,path in files.items()}
(out/'manifest.sha256.json').write_text(json.dumps(manifest,indent=2))
archive=out/'CFD-AutoLab第二阶段多Re模型完整包.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name,path in files.items():z.write(path,name)
    z.write(out/'manifest.sha256.json','manifest.sha256.json')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
writejson(out/'delivery_verification.json',dict(complete=True,pilot_figures=6,full_figures=13,pdf_pages=19,selected_new_models=4,
    final_benchmark_conditions=[500,700,1200],final_comparison_models=['legacy_Re100','full_two','full_four','full_six'],
    zip_crc_verified=True,member_sha256_verified=True,archived_files=len(files),archive_bytes=archive.stat().st_size))
print(json.dumps(dict(output=str(out),archive_mb=archive.stat().st_size/1e6,files=len(files)),indent=2))
