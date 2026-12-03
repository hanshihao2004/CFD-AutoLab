"""Additional deterministic CFD panels: inter-grid differences, grid summary, psi."""
from pathlib import Path
import json,csv,sys,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import SymLogNorm
from audit_panel_alignment import require_matplotlib_panel_alignment
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],
    'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':7.5,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42})
BLUE='#0072B2';ORANGE='#D55E00'
root=Path(__file__).resolve().parent;data=root/'source_data';qa=root/'qa';qa.mkdir(exist_ok=True)
for name,expected in json.loads((data/'manifest.json').read_text()).items():
    assert hashlib.sha256((data/name).read_bytes()).hexdigest()==expected,name

def load_field(n):
    a=np.genfromtxt(data/f'Re100_N{n}/fullfield.csv',delimiter=',',names=True)
    assert len(a)==n*n and all(np.isfinite(a[k]).all() for k in a.dtype.names)
    a=a[np.lexsort((a['x'],a['y']))]
    x=a['x'].reshape(n,n)[0];y=a['y'].reshape(n,n)[:,0]
    assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
    return x,y,np.stack([a[k].reshape(n,n) for k in ('u','v','w')],axis=2)

def interpolate(x,y,a,xc,yc):
    assert xc.min()>=x.min() and xc.max()<=x.max() and yc.min()>=y.min() and yc.max()<=y.max()
    ax=np.array([np.interp(xc,x,row) for row in a])
    return np.array([np.interp(yc,y,col) for col in ax.T]).T

def save(fig,stem,axes):
    for letter,ax in zip('abc',axes):
        ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-18,9),textcoords='offset points',fontsize=9,fontweight='bold',annotation_clip=False)
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list('abc')[:len(axes)],json_out=qa/f'{stem}.alignment.json',
        overlay_svg=qa/f'{stem}.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
    fig.savefig(root/f'{stem}.pdf',dpi=600);fig.savefig(root/f'{stem}.svg',dpi=600)
    fig.savefig(root/f'{stem}.png',dpi=600);fig.savefig(root/f'{stem}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

comparison=list(csv.DictReader((data/'mesh_comparison.csv').open()))
differences=[]
for nc,nf in [(50,100),(100,200)]:
    xc,yc,uc=load_field(nc);xf,yf,uf=load_field(nf)
    mapped=np.stack([interpolate(xf,yf,uf[:,:,k],xc,yc) for k in range(3)],axis=2)
    delta=uc-mapped;mag=np.linalg.norm(delta,axis=2)
    relative=float(np.linalg.norm(delta)/np.linalg.norm(mapped))
    row=next(r for r in comparison if int(r['Re'])==100 and int(r['coarse'])==nc and int(r['fine'])==nf)
    assert abs(relative-float(row['velocity_relative_l2']))<1e-9
    X,Y=np.meshgrid(xc,yc)
    np.savetxt(root/f'velocity_difference_{nc}_{nf}.csv',np.column_stack([X.ravel(),Y.ravel(),delta.reshape(-1,3),mag.ravel()]),
        delimiter=',',header='x_over_L,y_over_L,delta_u_over_U,delta_v_over_U,delta_w_over_U,magnitude_over_U',comments='')
    differences.append((nc,nf,xc,yc,mag,relative))

fig,axes=plt.subplots(1,2,figsize=(7.2,3.5));fig.subplots_adjust(left=.085,right=.82,bottom=.20,top=.77,wspace=.32)
vmax=max(float(r[4].max()) for r in differences)
for ax,(nc,nf,x,y,mag,relative) in zip(axes,differences):
    image=ax.pcolormesh(x,y,mag,cmap='magma',norm=SymLogNorm(linthresh=1e-4,vmin=0,vmax=vmax),shading='auto',rasterized=True)
    ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='x / L',ylabel='y / L',title=f'{nc} → {nf}\nRelative L2 = {relative*100:.3f}%')
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.spines[['top','right']].set_visible(True)
cax=fig.add_axes([.88,.25,.015,.43]);fig.colorbar(image,cax=cax,label='Velocity difference / U',ticks=[0,1e-4,1e-3,.01,.1])
fig.text(.46,.025,'Shared logarithmic scale; linear below 0.0001',ha='center',fontsize=7.5)
save(fig,'fig02_Re100_velocity_differences',list(axes))

fig,ax=plt.subplots(figsize=(7.2,3.2));fig.subplots_adjust(left=.12,right=.97,bottom=.24,top=.85)
values=np.array([float(r['velocity_relative_l2'])*100 for r in comparison]);positions=np.arange(len(values))
ax.bar(positions,values,color=BLUE,width=.55,zorder=3)
ax.set_xticks(positions,[f'Re={r["Re"]}\n{r["coarse"]} → {r["fine"]}' for r in comparison])
ax.set(ylim=(0,float(values.max())*1.22),ylabel='Full-field velocity relative L2 (%)',title='Available inter-grid differences')
ax.grid(axis='y',color='#DDDDDD',lw=.4,zorder=0)
for x,value in zip(positions,values):ax.text(x,value+float(values.max())*.035,f'{value:.3f}%',ha='center',va='bottom',fontsize=8)
save(fig,'fig03_grid_difference_summary',[ax])

fig,axes=plt.subplots(1,3,figsize=(7.2,3.25));fig.subplots_adjust(left=.07,right=.98,bottom=.29,top=.82,wspace=.25)
negative=np.array([-.115,-.105,-.095,-.08,-.06,-.04,-.02,-.01,-.005,-.001])
positive=np.array([1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3])
for ax,(re_value,n) in zip(axes,[(100,200),(400,200),(1000,300)]):
    a=np.loadtxt(data/f'Re{re_value}_N{n}/streamfunction.csv',delimiter=',',skiprows=1)
    assert len(a)==(n+1)**2 and np.isfinite(a).all()
    a=a[np.lexsort((a[:,0],a[:,1]))];X=a[:,0].reshape(n+1,n+1);Y=a[:,1].reshape(n+1,n+1);psi=a[:,2].reshape(n+1,n+1)
    ax.contour(X,Y,psi,levels=negative,colors='#303030',linewidths=.65,linestyles='solid')
    ax.contour(X,Y,psi,levels=positive,colors=ORANGE,linewidths=.65,linestyles='dashed')
    record=json.loads((data/f'Re{re_value}_N{n}/vortices.json').read_text());p=record['primary']
    ax.plot(p['x'],p['y'],'o',mfc='white',mec=BLUE,ms=4,mew=.9)
    for c in record['secondary_candidates']:ax.plot(c['x'],c['y'],'^',mfc='none',mec=ORANGE,ms=3.5,mew=.7)
    ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='x / L',ylabel='y / L',title=f'Re={re_value}, N={n}')
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.spines[['top','right']].set_visible(True)
handles=[Line2D([],[],color='#303030',label='ψ / (UL) < 0'),Line2D([],[],color=ORANGE,ls='--',label='ψ / (UL) > 0'),
    Line2D([],[],ls='none',marker='o',mfc='white',mec=BLUE,label='Primary centre estimate'),
    Line2D([],[],ls='none',marker='^',mfc='none',mec=ORANGE,label='Secondary candidates')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.012),ncol=2)
save(fig,'fig08_streamfunction_contours',list(axes))
(qa/'data_checks.json').write_text(json.dumps(dict(difference_sign='coarse minus fine interpolated to coarse centres',
    magnitude_shared_range=[0,vmax],magnitude_symlog_linear_threshold=1e-4,relative_l2=[d[-1] for d in differences],no_extrapolation=True,no_order_fit=True,
    negative_psi_levels=negative.tolist(),positive_psi_levels=positive.tolist(),all_points_used=True),indent=2))
print('Rendered fig02, fig03 and fig08.')
