"""Render the stage report only from completed, independently verified experiments."""
from pathlib import Path
import csv,json,sys,hashlib,subprocess
sys.path.insert(0,'/home/han123/CFD_AI/scripts/multi_re')
from common import *
cfg=protocol()
for phase in ['pilot','full']:
    assert json.loads((RESULTS/'comparison'/f'{phase}_verification.json').read_text())['passed']
    assert (RESULTS/'comparison'/f'{phase}_scaler_verification.json').exists()
    audits=json.loads((RESULTS/'figures'/phase/'qa/audit_summary.json').read_text());assert all(a['exit_code']==0 for a in audits)
    assert (RESULTS/'figures'/phase/'qa/manual_review.json').exists()
rows=list(csv.DictReader((RESULTS/'comparison/full_metrics.csv').open()));rc=list(csv.DictReader((RESULTS/'comparison/full_continuity.csv').open()))
assert len(rows)==64 and len(rc)==16
protected=json.loads((PHASE/'inspection/preexisting_sources_sha256.json').read_text())
assert all(sha(ROOT/name)==h for name,h in protected.items())
result=subprocess.run([str(ROOT/'automation/.venv/bin/python'),str(ROOT/'automation/verify_originals.py')],capture_output=True,text=True);assert result.returncode==0
originals=json.loads(result.stdout);writejson(PHASE/'inspection/final_original_verification.json',originals)
gpu=json.loads((PHASE/'inspection/gpu_probe.json').read_text())
text=['# CFD-AutoLab多Re代理模型阶段研究报告','',
 '本阶段实际完成独立CFD补算、ROCm GPU训练、Re隔离验证、未见工况Benchmark、训练工况数量对照及图表检查。下列数值由保存的结果表直接整理。','',
 '## 实验设计与环境','',
 '训练Re=100/200/400/600/800/1000；验证Re=300；插值Benchmark为500/700，外推Benchmark为1200。小规模流程先使用100/200/400训练、300验证、500外推，通过后扩展。',
 f'实际GPU为{gpu["device"]}，Torch={gpu["torch"]}，HIP={gpu["hip"]}。50步GPU前向/反向/Adam探测通过，CPU/GPU前向最大绝对差异为{gpu["forward_max_absolute_cpu_gpu_difference"]:.4g}。进程内启用ROCDXG，没有重新安装原Torch环境。','',
 '## CFD参考与数据','',
 '| Re | 用途 | 原生网格 | nu (m²/s) | 稳态时刻 (L/U) | 来源 |','|---:|---|---:|---:|---:|---|']
for rv in sorted(map(int,cfg['source_cases'])):
    p=ROOT/cfg['source_cases'][str(rv)];s=json.loads((p/'status.json').read_text());assert s['state']=='completed' and s['steady']
    role=next(k for k,v in cfg['split'].items() if rv in v)
    text.append(f'| {rv} | {role} | {s["mesh"]}×{s["mesh"]} | {s["nu"]:.8g} | {s["final_time"]:.6g} | {p.relative_to(ROOT)} |')
text += ['', '每Re统一在相同100×100单元中心采样10000点，避免原生高分辨率网格增加该工况权重。仅训练Re拟合输入与输出标准化，独立检查重新计算了保存的缩放参数。原生网格全部单元上的指标另存于各工况native_grid_metrics.json。',
 '压力为icoFoam运动学压力。CFD原生场去均值后插值至共同网格，再去该网格均值；预测也去自己的均值。压力偏移记录可追溯，CFD均值没有作为网络输入。','',
 '## 实际训练记录','', '| 实验 | 训练Re | 最佳轮次 | 验证MSE | 已完成轮次 | 用时(s) | GPU峰值分配(MiB) |','|---|---|---:|---:|---:|---:|---:|']
for run in ['pilot_three','full_two','full_four','full_six']:
    s=json.loads((MODELS/run/'selection.json').read_text());assert s['selected_without_benchmark'] and '880M' in s['device']
    text.append(f'| {run} | {s["train_Re"]} | {s["best_epoch"]} | {s["best_validation_loss"]:.6g} | {s["epochs_finished"]} | {s["elapsed_seconds"]:.1f} | {s["peak_gpu_allocated"]/1024**2:.1f} |')
text += ['', '新模型均为三输入、四层128节点ReLU、三输出。固定种子20261121。训练配置在Benchmark前冻结；最佳轮次只由Re300验证损失选择。不同训练Re数量使用2、4、6个嵌套集合；增加工况也增加数据量和每轮优化更新次数。','',
 '各实验的输出标准差由各自训练集合拟合，因此不同实验的标准化验证MSE不能直接作为物理误差的横向比较；Benchmark均恢复到统一无量纲物理变量后计算指标。','',
 '## Benchmark指标','', '下面相对L2均以百分比表示。完整MAE、RMSE、相对L2和R²见full_metrics.csv。','',
 '| 模型 | Re | 类型 | u L2(%) | v L2(%) | p L2(%) | 速度向量L2(%) |','|---|---:|---|---:|---:|---:|---:|']
def metric(run,rv,k):return next(float(r['relative_l2'])*100 for r in rows if r['model']==run and int(r['Re'])==rv and r['component']==k)
for run in ['legacy_Re100','full_two','full_four','full_six']:
    for rv in [100,500,700,1200]:
        kind='训练范围内Re100对照' if rv==100 else '外推' if rv==1200 else '插值'
        text.append(f'| {run} | {rv} | {kind} | '+ ' | '.join(f'{metric(run,rv,k):.4g}' for k in ['u','v','p','velocity_vector'])+' |')
text += ['', '## 训练工况数量和泛化边界','']
for rv in [500,700,1200]:
    vals=[metric('full_'+name,rv,'velocity_vector') for name in ['two','four','six']]
    direction='依次下降' if vals[0]>vals[1]>vals[2] else '未呈严格单调下降'
    text.append(f'Re={rv}在2/4/6训练工况下的速度向量L2依次为{vals[0]:.4g}%、{vals[1]:.4g}%、{vals[2]:.4g}%，本次结果{direction}。')
interp=np.mean([metric('full_six',r,'velocity_vector') for r in [500,700]]);extra=metric('full_six',1200,'velocity_vector')
text += [f'六工况模型在两个插值工况上的平均速度向量L2为{interp:.4g}%，在Re1200外推工况为{extra:.4g}%。该比较只覆盖本次两个插值点和一个外推点，不能推广为所有Re的误差规律。',
 f'Re从500到700再到1200时，运动黏度依次为{1/500:.8g}、{1/700:.8g}、{1/1200:.8g} m²/s，六工况模型的速度向量相对L2依次为{metric("full_six",500,"velocity_vector"):.4g}%、{metric("full_six",700,"velocity_vector"):.4g}%、{metric("full_six",1200,"velocity_vector"):.4g}%。这同时伴随Re、黏度、插值/外推类别及部分参考网格的变化，描述的是本次实验的联合变化，不能单独归因于黏度。',
 '原Re100网络没有Re输入，是历史单工况基准；它的训练网格、原参考时刻和训练过程也与本阶段不同。不能将全部性能差异只归因于增加Re输入。表中插值/外推分组按完整多Re训练范围定义，旧模型在未知Re下始终是固定函数直接迁移。','',
 '## 连续性与涡量诊断','', '| Re | CFD连续性RMS | 多Re DNN连续性RMS | 涡量相对L2(%) |','|---:|---:|---:|---:|']
for rv in [100,500,700,1200]:
    r=next(r for r in rc if r['model']=='full_six' and int(r['Re'])==rv)
    text.append(f'| {rv} | {float(r["CFD_continuity_rms"]):.6g} | {float(r["DNN_continuity_rms"]):.6g} | {float(r["vorticity_relative_l2"])*100:.6g} |')
text += ['', '两类场采用相同100×100中心差分，固定两单元边框排除后统计9216点，以远离单边导数与最近壁面插值影响。该RMS不覆盖被排除的近壁区域，不能据此宣称全域质量守恒。诊断包含空间插值和差分误差，并非OpenFOAM原生代数残差。普通监督MLP没有显式施加连续性或壁面约束，图像接近不能保证导数和质量守恒同样准确。','',
 '## 证据边界与可重复性','',
 '- Re与nu在固定U、L下满足nu=1/Re，二者变化完全耦合，不能从这组数据分离各自独立的因果影响。',
 '- 每个模型一个固定种子，没有种子方差、置信区间或统计显著性结论。对照线仅连接实际实验，不拟合虚假收敛阶数。工况数量对照还改变Re覆盖密度、分布及优化更新次数，不是孤立点数的因果实验。',
 '- 各Re参考场采用200或300原生网格，标签包含CFD离散误差；共同采样统一输入位置，但不会消除参考场误差。',
 '- 原有947文件与本阶段前的自动化源码、配置和CFD导出摘要均校验未改变。旧模型和旧图像保留，所有新产物在multi_re或独立新study下。',
 '- 配置、样本源SHA256、每轮训练历史、最佳及续训权重、模型封存摘要、Benchmark复算报告、绘图源CSV与最终QA一并保存。',
 '- 运行方法见automation/multi_re/README.md；可用新run-id重做实验并保存独立结果。']
(RESULTS/'阶段研究报告.md').write_text('\n'.join(text)+'\n')
print('Wrote stage report:',RESULTS/'阶段研究报告.md')
