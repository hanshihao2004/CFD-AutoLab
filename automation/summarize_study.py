#!/usr/bin/env python3
"""Read completed experiment results, reconstruct vortices and write an audit/report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from core.analysis import ordered,table,mesh_compare,dump
from core.vortex import streamfunction,vortices

ROOT=Path(__file__).resolve().parent


def summarize(cfg):
    study=ROOT/'runs'/cfg['study']
    if json.loads((study/'config.json').read_text())!=cfg:
        raise ValueError('Configuration does not match study snapshot')
    analysis=study/'analysis';analysis.mkdir(exist_ok=True)
    rows=[];checks=[];finest={};incomplete=[]
    U,L=cfg['fluid']['U'],cfg['fluid']['L']
    for e in cfg['experiments']:
        for n in sorted(e['meshes']):
            case=study/f'Re{e["Re"]:g}_N{n}'
            if not (case/'status.json').exists():
                incomplete.append(dict(case=case.name,state='not_started'));continue
            state=json.loads((case/'status.json').read_text())
            if state['state']!='completed' or not state['steady']:
                incomplete.append(dict(case=case.name,state=state['state']));continue
            out=case/'exports'
            data=np.genfromtxt(out/'fullfield.csv',delimiter=',',names=True)
            if len(data)!=n*n or not all(np.isfinite(data[k]).all() for k in data.dtype.names):
                raise ValueError(f'Invalid fullfield CSV: {case}')
            if not (np.all(data['Re']==e['Re']) and np.allclose(data['nu'],U*L/e['Re'])):
                raise ValueError(f'Wrong physical parameters: {case}')
            x,y,vel,p,omega=ordered(case,n,f'{state["final_time"]:.12g}')
            # Independent curl check away from boundary faces: Gauss linear == centred differences here.
            curl=np.gradient(vel[:,:,1],L/n,axis=1)-np.gradient(vel[:,:,0],L/n,axis=0)
            delta=float(np.max(abs(curl[1:-1,1:-1]-omega[1:-1,1:-1])))
            if delta>1e-6*max(1,U/L):raise ValueError(f'Unexpected vorticity: {case}: {delta}')
            psi=streamfunction(omega,L)
            structure=vortices(psi,L)
            dump(out/'vortices.json',structure)
            vertices=np.linspace(0,L,n+1);X,Y=np.meshgrid(vertices,vertices)
            table(out/'streamfunction.csv',['x','y','psi'],np.column_stack([X.ravel(),Y.ravel(),psi.ravel()]))
            fig,ax=plt.subplots(figsize=(5,5))
            levels=np.linspace(float(psi.min()),0,20)
            ax.contour(X/L,Y/L,psi/(U*L),levels=levels/(U*L),colors='black',linewidths=.7)
            if psi.max()>1e-12:
                ax.contour(X/L,Y/L,psi/(U*L),levels=np.geomspace(max(float(psi.max())*1e-3,1e-12),float(psi.max())*.99,10)/(U*L),colors='tab:red',linewidths=.6)
            primary=structure['primary']
            ax.scatter(primary['x']/L,primary['y']/L,c='tab:blue',s=30,label='Primary estimate')
            for candidate in structure['secondary_candidates']:
                ax.scatter(candidate['x']/L,candidate['y']/L,c='tab:red',s=12)
            ax.set(title=f'Re={e["Re"]:g}, {n}x{n}',xlabel='x/L',ylabel='y/L',aspect='equal')
            ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'streamfunction.png',dpi=180);plt.close(fig)
            m=json.loads((out/'metrics.json').read_text())
            row=dict(Re=e['Re'],mesh=n,cells=n*n,final_time=state['final_time'],wall_seconds=state['elapsed_seconds'],
                     initialization=state.get('initialization',{}).get('method','rest or retained trial'),
                     max_courant=state['max_courant'],relative_rate=state['history'][-1]['relative_rate'],
                     ghia_u_relative_l2=m.get('u(y)',{}).get('relative_l2'),
                     ghia_v_relative_l2=m.get('v(x)',{}).get('relative_l2'),
                     primary_x_over_L=primary['x']/L,primary_y_over_L=primary['y']/L,
                     primary_psi_over_UL=primary['psi']/(U*L),omega_min=m['omega_min'],omega_max=m['omega_max'],
                     omega_rms=m['omega_rms'],secondary_candidates=len(structure['secondary_candidates']))
            rows.append(row)
            checks.append(dict(case=case.name,rows=n*n,finite=True,curl_interior_max_difference=delta))
            finest[e['Re']]=(n,x,y,vel,p,omega,psi,primary)
    if rows:
        with (analysis/'study_summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    mesh_compare(study,cfg)
    mesh=json.loads((analysis/'mesh_comparison.json').read_text())
    if finest:
        fig,axes=plt.subplots(2,len(finest),figsize=(5*len(finest),9),squeeze=False)
        bound=max(float(np.max(abs(record[5]*L/U))) for record in finest.values())
        for col,(re_value,(n,x,y,vel,p,omega,psi,primary)) in enumerate(sorted(finest.items())):
            a=axes[0,col];b=axes[1,col]
            speed=a.pcolormesh(x/L,y/L,np.linalg.norm(vel[:,:,:2],axis=2)/U,vmin=0,vmax=1,cmap='viridis',shading='auto')
            fig.colorbar(speed,ax=a,label='Speed / U')
            a.streamplot(x/L,y/L,vel[:,:,0]/U,vel[:,:,1]/U,color='black',density=1,linewidth=.5)
            a.scatter(primary['x']/L,primary['y']/L,c='white',edgecolors='black',s=30)
            image=b.pcolormesh(x/L,y/L,omega*L/U,cmap='coolwarm',norm=SymLogNorm(linthresh=1,vmin=-bound,vmax=bound),shading='auto')
            fig.colorbar(image,ax=b,label='omega_z L/U (symlog)')
            a.set_title(f'Re={re_value:g}, finest {n}x{n}\nSpeed / U [0, 1]')
            for ax in (a,b):ax.set(xlabel='x/L',ylabel='y/L',aspect='equal',xlim=(0,1),ylim=(0,1))
        fig.tight_layout();fig.savefig(analysis/'reynolds_comparison.png',dpi=170);plt.close(fig)
    # Original input/data/model content remains read-only; verify the initial inventory again.
    manifest=json.loads((ROOT/'inspection/original_sha256.json').read_text())
    changed=[name for name,h in manifest.items() if not (ROOT.parent/name).is_file() or hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=h]
    audit=dict(expected_cases=sum(len(e['meshes']) for e in cfg['experiments']),completed_cases=len(rows),
               incomplete=incomplete,checks=checks,original_files_checked=len(manifest),original_files_changed=changed)
    dump(analysis/'verification.json',audit)
    dump(analysis/'study_summary.json',dict(cases=rows,incomplete=incomplete))
    lines=['# CFD-AutoLab 扩展研究报告','',
           f'已完成 {len(rows)}/{audit["expected_cases"]} 个工况。所有工况按串行单核执行；原有 {len(manifest)} 个文件内容校验，变化 {len(changed)} 个。','',
           '| Re | 网格 | 稳态时间 | Ghia u相对L2 | Ghia v相对L2 | 主涡 x/L | 主涡 y/L |',
           '|---|---|---|---|---|---|---|']
    for row in rows:
        fmt=lambda v:f'{v*100:.3f}%' if v is not None else '无对应基准'
        lines.append(f'| {row["Re"]:g} | {row["mesh"]}×{row["mesh"]} | {row["final_time"]:g} | {fmt(row["ghia_u_relative_l2"])} | {fmt(row["ghia_v_relative_l2"])} | {row["primary_x_over_L"]:.5f} | {row["primary_y_over_L"]:.5f} |')
    lines+=['','## 网格比较','','细网格插值到粗网格中心。压力去除各自均值后比较。',
            '','| Re | 网格对 | 全场速度相对L2 | 垂直中心线相对L2 | 水平中心线相对L2 |','|---|---|---|---|---|']
    for pair in mesh['comparisons']:
        lines.append(f'| {pair["Re"]:g} | {pair["coarse"]}→{pair["fine"]} | {pair["velocity_relative_l2"]*100:.3f}% | {pair["vertical_relative_l2"]*100:.3f}% | {pair["horizontal_relative_l2"]*100:.3f}% |')
    lines+=['','## 方法和边界','',
            '稳态指标为全场速度相对变化率，阈值 1e-5，至少 tU/L=10，并连续 3 次满足。',
            '同一 Re 的细网格可从已稳态的粗网格场映射初始化；表中时间为自各算例初值起的独立松弛时间。最粗网格从静止开始，未跨 Re 复用初值。',
            'Ghia 对比采用 benchmarks 中固定版本的社区转录表。Re=400 的 v(x=0.9063) 疑点按既有规则排除，未擅自修正基准值。',
            '流函数通过 ∇²ψ=-ω_z 重建，四壁 ψ=0；将单元中心涡量平均至内部顶点，用离散正弦变换求解五点离散 Poisson 方程。主涡中心为流函数负极小值附近的局部二次拟合估计。',
            '次级涡旋仅标为重建流函数的局部正极大值候选，不把近角落数值极值直接当作已验证涡旋。',
            '网格间差异、基准误差、主涡位置分别用于判断结果；壁角速度不连续会使局部压力与涡量极值对网格敏感。',
            '这些结果是二维层流方腔模型的数值研究，未执行时间步独立性测试，不自动宣称达到完整网格无关性。','',
            '本次复用试运行中已稳态的 Re=100、100×100 结果；物性、网格、时间步与稳态判据完全一致。来源记录在该算例 status.json 的 reused_from。','']
    if incomplete:lines+=['## 未完成工况','']+[f'- {item["case"]}: {item["state"]}' for item in incomplete]
    (analysis/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if changed:raise RuntimeError('Original file integrity check failed')
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config/expanded.yaml')
    args=parser.parse_args()
    result=summarize(yaml.safe_load(args.config.read_text()))
    print(json.dumps(result,indent=2))
    sys.exit(0 if not result['incomplete'] else 2)
