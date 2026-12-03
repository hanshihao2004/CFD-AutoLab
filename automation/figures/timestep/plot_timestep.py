from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from audit_panel_alignment import require_matplotlib_panel_alignment
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],
    'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
    'legend.frameon':False,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42})
root=Path(__file__).resolve().parent;data=root/'source_data';qa=root/'qa';qa.mkdir(exist_ok=True)
assert json.loads((root/'analysis_state.json').read_text())['complete'],'Both Re groups must finish before final rendering'
for name,h in json.loads((data/'manifest.json').read_text()).items():assert hashlib.sha256((data/name).read_bytes()).hexdigest()==h,name
rows=list(csv.DictReader((root/'timestep_statistics.csv').open()))
assert len(rows)==6
colours=['#737373','#D55E00','#0072B2'];styles=[':','--','-'];labels=['Original Δt','Δt / 2','Δt / 4']
def save(fig,stem,axes):
    for letter,ax in zip('abcd',axes):ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-18,9),textcoords='offset points',fontsize=9,fontweight='bold',annotation_clip=False)
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list('abcd')[:len(axes)],json_out=qa/f'{stem}.alignment.json',
        overlay_svg=qa/f'{stem}.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
    fig.savefig(root/f'{stem}.pdf',dpi=600);fig.savefig(root/f'{stem}.svg',dpi=600)
    fig.savefig(root/f'{stem}.png',dpi=600);fig.savefig(root/f'{stem}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(7.2,5.0));fig.subplots_adjust(left=.09,right=.98,bottom=.10,top=.76,wspace=.30,hspace=.65)
for col,(re_value,n) in enumerate([(100,200),(1000,300)]):
    group=sorted([r for r in rows if int(r['Re'])==re_value],key=lambda r:int(r['factor']))
    delta=float(group[0]['actual_delta_t'])
    for row,name in enumerate(['vertical','horizontal']):
        ax=axes[row,col]
        for record,colour,style in zip(group,colours,styles):
            a=np.loadtxt(data/f'timestep_Re{re_value}_N{n}_d{record["factor"]}'/f'{name}_centerline.csv',delimiter=',',skiprows=1)
            assert np.all(np.diff(a[:,0])>0)
            ax.plot(a[:,0],a[:,1],color=colour,ls=style)
        error=float(group[-1][name+'_relative_l2'])*100
        ax.set(xlim=(0,1),ylim=(-.45,1.05) if row==0 else (-.6,.45),xlabel='y / L' if row==0 else 'x / L',
            ylabel='u / U' if row==0 else 'v / U',title=f'Re={re_value}, N={n}, Δt₀={delta:.6g} s\nQuarter versus original L2 = {error:.4g}%')
        ax.grid(color='#DDDDDD',lw=.4)
handles=[Line2D([],[],color=c,ls=s,label=l) for c,s,l in zip(colours,styles,labels)]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.945),ncol=3)
fig.text(.5,.99,'Steady-restart timestep sensitivity after 12 common convective times',ha='center',va='top',fontsize=8.5)
save(fig,'fig10_timestep_centrelines',list(axes.ravel()))

fig,axes=plt.subplots(1,2,figsize=(7.2,3.1));fig.subplots_adjust(left=.11,right=.98,bottom=.20,top=.74,wspace=.35)
shifts=np.array([float(r[k])*1e6 for r in rows for k in ['primary_dx','primary_dy']])
shift_pad=.08*max(float(np.ptp(shifts)),1e-12)
for ax,(re_value,n) in zip(axes,[(100,200),(1000,300)]):
    group=sorted([r for r in rows if int(r['Re'])==re_value],key=lambda r:int(r['factor']))
    x=np.array([1/int(r['factor']) for r in group])
    ax.plot(x,[float(r['primary_dx'])*1e6 for r in group],'o-',color='#0072B2',ms=4,label='Shift in x')
    ax.plot(x,[float(r['primary_dy'])*1e6 for r in group],'s--',color='#D55E00',ms=4,label='Shift in y')
    ax.set(xticks=[.25,.5,1],xticklabels=['1/4','1/2','1'],xlabel='Δt / Δt₀',ylabel='Centre shift / L (× 10⁻⁶)',title=f'Re={re_value}, N={n}',
        ylim=(float(shifts.min())-shift_pad,float(shifts.max())+shift_pad))
    ax.grid(color='#DDDDDD',lw=.4)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.55,.98),ncol=2)
save(fig,'fig10b_timestep_primary_centre_shifts',list(axes))

fig,axes=plt.subplots(1,2,figsize=(7.2,3.5));fig.subplots_adjust(left=.085,right=.82,bottom=.20,top=.78,wspace=.32)
arrays=[]
for re_value,n in [(100,200),(1000,300)]:
    a=np.loadtxt(root/f'vorticity_difference_Re{re_value}_quarter_minus_base.csv',delimiter=',',skiprows=1)
    assert len(a)==n*n and np.isfinite(a).all()
    a=a[np.lexsort((a[:,0],a[:,1]))];arrays.append((a[:,0].reshape(n,n)[0],a[:,1].reshape(n,n)[:,0],a[:,2].reshape(n,n)))
bound=max(float(np.max(abs(a[2]))) for a in arrays)
norm=SymLogNorm(linthresh=1e-7,vmin=-bound,vmax=bound)
for ax,(re_value,n),(x,y,a) in zip(axes,[(100,200),(1000,300)],arrays):
    value=next(float(r['vorticity_relative_l2']) for r in rows if int(r['Re'])==re_value and int(r['factor'])==4)
    im=ax.pcolormesh(x,y,a,norm=norm,cmap='coolwarm',shading='auto',rasterized=True)
    ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='x / L',ylabel='y / L',title=f'Re={re_value}, N={n}\nVorticity L2 = {value*100:.4g}%')
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.spines[['top','right']].set_visible(True)
cax=fig.add_axes([.88,.25,.015,.43]);fig.colorbar(im,cax=cax,label='Vorticity difference L/U (symlog)',ticks=[v for v in [-1,-.01,-.0001,0,.0001,.01,1] if abs(v)<=bound])
fig.text(.46,.025,'Quarter step minus original step; shared linear threshold = 0.0000001',ha='center',fontsize=7.5)
save(fig,'fig10c_timestep_vorticity_differences',list(axes))
(qa/'display_protocol.json').write_text(json.dumps(dict(no_order_fit=True,no_statistical_errorbars=True,vorticity_shared_symlog_threshold=1e-7,
    vorticity_shared_absolute_bound=bound,initial_states_verified_identical_within_Re=True,
    equal_restart_duration_verified=True,limitation='Steady-restart sensitivity, not transient-startup accuracy verification'),indent=2))
print('Rendered timestep centreline, centre-location and vorticity comparisons.')
