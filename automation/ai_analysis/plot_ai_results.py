"""Figures 11--15: preserved Re100-only model, explicit direct-transfer protocol."""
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
    'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':7.5,'legend.frameon':False,'axes.linewidth':.65,'axes.spines.top':False,
    'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
BLUE='#0072B2';ORANGE='#D55E00'
root=Path(__file__).resolve().parent;data=root/'source_data';qa=root/'qa';qa.mkdir(exist_ok=True)
provenance=json.loads((root/'provenance.json').read_text())
for name,h in provenance['sources'].items():assert hashlib.sha256((data/name).read_bytes()).hexdigest()==h,name
selected=[(100,200),(400,200),(1000,300)];records={};metrics=[]

def table(path,header,a):np.savetxt(path,a,delimiter=',',header=header,comments='')
def metric(pred,true):
    error=pred-true
    return dict(relative_l2=float(np.linalg.norm(error)/max(np.linalg.norm(true),1e-30)),
        rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))))
def save(fig,stem,axes):
    for letter,ax in zip('abcdefghi',axes):
        ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-18,9),textcoords='offset points',fontsize=9,fontweight='bold',annotation_clip=False)
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list('abcdefghi')[:len(axes)],json_out=qa/f'{stem}.alignment.json',
        overlay_svg=qa/f'{stem}.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
    fig.savefig(root/f'{stem}.pdf',dpi=600);fig.savefig(root/f'{stem}.svg',dpi=600)
    fig.savefig(root/f'{stem}.png',dpi=600);fig.savefig(root/f'{stem}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
def square(ax,xlabel='x / L',ylabel='y / L'):
    ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel=xlabel,ylabel=ylabel)
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.spines[['top','right']].set_visible(True)

for re_value,n in selected:
    case=data/f'Re{re_value}_N{n}';a=np.genfromtxt(case/'fullfield.csv',delimiter=',',names=True)
    p=np.loadtxt(case/'dnn_on_cfd_grid.csv',delimiter=',',skiprows=1)
    assert len(a)==len(p)==n*n and np.isfinite(p).all()
    np.testing.assert_allclose(p[:,:2],np.column_stack([a['x'],a['y']]),atol=1e-12)
    order=np.lexsort((a['x'],a['y']));a=a[order];p=p[order]
    x=a['x'].reshape(n,n)[0];y=a['y'].reshape(n,n)[:,0]
    assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
    true=np.stack([a[k].reshape(n,n) for k in ['u','v','p_kinematic']],axis=2)
    pred=p[:,2:].reshape(n,n,3)
    pressure_offsets=[float(true[:,:,2].mean()),float(pred[:,:,2].mean())]
    true[:,:,2]-=pressure_offsets[0];pred[:,:,2]-=pressure_offsets[1]
    records[re_value]=(n,x,y,true,pred)
    for k,component in enumerate(['u','v','p_gauge_aligned']):
        metrics.append(dict(Re=re_value,mesh=n,component=component,**metric(pred[:,:,k],true[:,:,k])))
    metrics.append(dict(Re=re_value,mesh=n,component='velocity_vector',**metric(pred[:,:,:2],true[:,:,:2])))
    X,Y=np.meshgrid(x,y)
    table(root/f'transfer_error_Re{re_value}.csv','x,y,abs_u_error,abs_v_error,abs_p_gauge_aligned_error',np.column_stack([X.ravel(),Y.ravel(),abs(pred-true).reshape(-1,3)]))

# Fig 11: original training record, all epochs, no smoothing or synthetic bands.
history=np.genfromtxt(data/'training_history.csv',delimiter=',',names=True)
assert np.all(np.diff(history['epoch'])>0) and np.all(history['train_loss']>0) and np.all(history['val_loss']>0)
fig,ax=plt.subplots(figsize=(7.2,3.2));fig.subplots_adjust(left=.105,right=.975,bottom=.22,top=.82)
ax.plot(history['epoch'],history['train_loss'],color=BLUE,label='Training')
ax.plot(history['epoch'],history['val_loss'],color=ORANGE,ls='--',label='Validation')
ax.set_yscale('log');ax.set(xlabel='Epoch',ylabel='Standardised MSE loss',title='Existing Re=100 DNN training record')
ax.legend(loc='upper right');ax.grid(color='#DDDDDD',lw=.4)
best=int(np.argmin(history['val_loss']))
fig.text(.5,.025,f'Minimum recorded validation loss: {history["val_loss"][best]:.4g} at epoch {int(history["epoch"][best])}',ha='center',fontsize=7.5)
save(fig,'fig11_existing_DNN_loss',[ax])

# Fig 12: all cell centres, refined steady truth versus fixed Re100-only model.
fig,axes=plt.subplots(2,3,figsize=(7.2,5.1));fig.subplots_adjust(left=.07,right=.87,bottom=.10,top=.80,wspace=.30,hspace=.70)
speed_max=max(1,max(float(np.linalg.norm(a[:,:,:2],axis=2).max()) for _,_,_,t,p in records.values() for a in [t,p]))
for col,(re_value,n) in enumerate(selected):
    _,x,y,true,pred=records[re_value]
    velocity_error=next(m['relative_l2'] for m in metrics if m['Re']==re_value and m['component']=='velocity_vector')
    for row,a in enumerate([true,pred]):
        ax=axes[row,col];square(ax)
        im=ax.pcolormesh(x,y,np.linalg.norm(a[:,:,:2],axis=2),shading='auto',cmap='viridis',vmin=0,vmax=speed_max,rasterized=True)
        ax.set_title(f'CFD, Re={re_value}, N={n}' if row==0 else f'DNN transferred to Re={re_value}\nVelocity L2 = {velocity_error*100:.2f}%')
fig.text(.5,.98,'Existing Re=100-only DNN; no Re input; direct-transfer test',ha='center',va='top',fontsize=8.5)
cax=fig.add_axes([.92,.28,.015,.43]);fig.colorbar(im,cax=cax,label='Speed / U',ticks=[0,.5,1])
save(fig,'fig12_existing_DNN_direct_transfer',list(axes.ravel()))

# Fig 13: common error mapping per component; retain all values, no clipped tails.
fig,axes=plt.subplots(3,3,figsize=(7.2,6.7));fig.subplots_adjust(left=.07,right=.86,bottom=.12,top=.88,wspace=.30,hspace=.75)
for row,component in enumerate(['u','v',"p'"]):
    bound=max(float(np.max(abs(t[:,:,row]-p[:,:,row]))) for _,_,_,t,p in records.values())
    norm=SymLogNorm(linthresh=1e-4,vmin=0,vmax=max(bound,1e-4))
    for col,(re_value,n) in enumerate(selected):
        _,x,y,true,pred=records[re_value];ax=axes[row,col];square(ax)
        im=ax.pcolormesh(x,y,abs(pred[:,:,row]-true[:,:,row]),shading='auto',cmap='magma',norm=norm,rasterized=True)
        ax.set_title(f'{component}, Re={re_value}')
    fig.canvas.draw();position=axes[row,-1].get_position()
    cax=fig.add_axes([.91,position.y0,.015,position.height]);fig.colorbar(im,cax=cax,label='Absolute error (symlog)')
fig.text(.5,.985,"Existing Re=100-only DNN direct transfer; p' is zero-mean pressure",ha='center',va='top',fontsize=8)
fig.text(.5,.02,'Common error scale within each row; linear threshold = 0.0001',ha='center',fontsize=7.5)
save(fig,'fig13_existing_DNN_absolute_errors',list(axes.ravel()))

# Fig 14: raw network boundary predictions retained, not replaced by exact walls.
fig,axes=plt.subplots(2,3,figsize=(7.2,5.0));fig.subplots_adjust(left=.085,right=.985,bottom=.10,top=.76,wspace=.38,hspace=.65)
centre_metrics=[]
for col,(re_value,n) in enumerate(selected):
    for row,(name,gname,labels,limits) in enumerate([
        ('vertical','ghiau_comparison.csv',('y / L','u / U'),(-.45,1.05)),
        ('horizontal','ghiav_comparison.csv',('x / L','v / U'),(-.60,.45))]):
        cfd=np.loadtxt(data/f'Re{re_value}_N{n}/{name}_centerline.csv',delimiter=',',skiprows=1)
        dnn=np.loadtxt(data/f'existing_dnn_{name}_centreline.csv',delimiter=',',skiprows=1)
        ref=np.loadtxt(data/f'Re{re_value}_N{n}'/gname,delimiter=',',skiprows=1)
        included=ref[:,3].astype(bool);assert np.all(np.diff(dnn[:,0])>0)
        pred=np.interp(ref[:,0],dnn[:,0],dnn[:,row+1]);e=metric(pred[included],ref[included,1])
        centre_metrics.append(dict(Re=re_value,component='u(y)' if row==0 else 'v(x)',included=int(included.sum()),**e))
        ax=axes[row,col]
        ax.plot(cfd[:,0],cfd[:,1],color=BLUE)
        ax.plot(dnn[:,0],dnn[:,row+1],color=ORANGE,ls='--')
        ax.plot(ref[included,0],ref[included,1],'o',mfc='none',mec='black',ms=3.2,mew=.7)
        if not included.all():ax.plot(ref[~included,0],ref[~included,1],'D',mfc='none',mec='#009E73',ms=3.5)
        ax.set(xlim=(-.025,1.025),ylim=limits,xlabel=labels[0],ylabel=labels[1],title=f'Re={re_value}\nDNN L2 = {e["relative_l2"]*100:.2f}%')
        ax.set_xticks([0,.5,1]);ax.grid(color='#DDDDDD',lw=.4)
handles=[Line2D([],[],color=BLUE,label='CFD'),Line2D([],[],color=ORANGE,ls='--',label='Existing Re100 DNN'),
    Line2D([],[],color='black',ls='none',marker='o',mfc='none',label='Ghia transcription'),
    Line2D([],[],color='#009E73',ls='none',marker='D',mfc='none',label='Suspect point (excluded)')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=2)
fig.text(.5,.99,'Existing Re=100-only DNN; identical centreline function across comparison Re',ha='center',va='top',fontsize=8)
save(fig,'fig14_existing_DNN_Ghia_comparison',list(axes.ravel()))

def grid_interpolate(x,y,a,target):
    assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0) and target.min()>=max(x.min(),y.min()) and target.max()<=min(x.max(),y.max())
    along=np.array([np.interp(target,x,row) for row in a]);return np.array([np.interp(target,y,col) for col in along.T]).T
def residuals(u,v,p,h,re_value):
    ux=np.gradient(u,h,axis=1,edge_order=2);uy=np.gradient(u,h,axis=0,edge_order=2)
    vx=np.gradient(v,h,axis=1,edge_order=2);vy=np.gradient(v,h,axis=0,edge_order=2)
    px=np.gradient(p,h,axis=1,edge_order=2);py=np.gradient(p,h,axis=0,edge_order=2)
    def lap(a):
        out=np.full_like(a,np.nan)
        out[1:-1,1:-1]=(a[1:-1,2:]+a[1:-1,:-2]+a[2:,1:-1]+a[:-2,1:-1]-4*a[1:-1,1:-1])/h**2
        return out
    return ux+vy,u*ux+v*uy+px-lap(u)/re_value,u*vx+v*vy+py-lap(v)/re_value

# Independent manufactured solid rotation exactly satisfies these steady equations.
target=(np.arange(50)+.5)/50;X,Y=np.meshgrid(target,target);h=.02
manufactured=residuals(-Y,X,(X**2+Y**2)/2,h,100)
assert max(float(np.max(abs(a[2:-2,2:-2]))) for a in manufactured)<1e-10
n,x,y,true,_=records[100]
reference=np.stack([grid_interpolate(x,y,true[:,:,i],target) for i in range(3)],axis=2)
sample=np.loadtxt(data/'existing_dnn_common_grid.csv',delimiter=',',skiprows=1)
np.testing.assert_allclose(sample[:,:2],np.column_stack([X.ravel(),Y.ravel()]),atol=1e-12)
network=sample[:,2:].reshape(50,50,3);mask=np.zeros((50,50),dtype=bool);mask[2:-2,2:-2]=True
diagnostics=[];arrays=[]
for name,a in [('CFD',reference),('DNN',network)]:
    rc,ru,rv=residuals(a[:,:,0],a[:,:,1],a[:,:,2],h,100);rm=np.sqrt(ru**2+rv**2)
    diagnostics.append(dict(model=name,Re=100,grid=50,points_before=2500,points_included=int(mask.sum()),
        continuity_rms=float(np.sqrt(np.mean(rc[mask]**2))),momentum_rms=float(np.sqrt(np.mean(rm[mask]**2)))))
    table(root/f'residual_diagnostic_{name}_Re100.csv','x,y,u,v,p,continuity,momentum_x,momentum_y,included',
        np.column_stack([X.ravel(),Y.ravel(),a.reshape(-1,3),rc.ravel(),ru.ravel(),rv.ravel(),mask.ravel().astype(int)]))
    arrays.append((rc,rm))
fig,axes=plt.subplots(2,2,figsize=(7.2,5.6));fig.subplots_adjust(left=.08,right=.84,bottom=.10,top=.78,wspace=.35,hspace=.65)
for row in range(2):
    bound=max(float(np.max(abs(a[row][mask]))) for a in arrays)
    norm=SymLogNorm(linthresh=1e-4,vmin=-bound if row==0 else 0,vmax=bound)
    for col in range(2):
        ax=axes[row,col];square(ax)
        a=np.ma.masked_where(~mask,arrays[col][row]);ax.set_facecolor('#ECECEC')
        im=ax.pcolormesh(target,target,a,shading='auto',cmap='coolwarm' if row==0 else 'magma',norm=norm,rasterized=True)
        value=diagnostics[col]['continuity_rms' if row==0 else 'momentum_rms']
        ax.set_title(f'{diagnostics[col]["model"]}, Re=100\nInterior RMS = {value:.3g}')
    fig.canvas.draw();position=axes[row,-1].get_position();cax=fig.add_axes([.89,position.y0,.015,position.height])
    fig.colorbar(im,cax=cax,label='Continuity (symlog)' if row==0 else 'Momentum magnitude (symlog)')
fig.text(.5,.98,'Steady finite-difference diagnostics on a common 50 x 50 grid',ha='center',va='top',fontsize=8.5)
fig.text(.5,.94,'Grey border excluded from residual statistics: two-cell derivative halo',ha='center',va='top',fontsize=7.5)
save(fig,'fig15_existing_DNN_physics_residuals',list(axes.ravel()))

for name,rows in [('transfer_metrics.csv',metrics),('dnn_ghia_metrics.csv',centre_metrics),('residual_metrics.csv',diagnostics)]:
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(qa/'data_protocol.json').write_text(json.dumps(dict(full_field_cells_used=170000,no_retraining=True,no_Re_input=True,
    source_hashes_verified=True,pressure_comparison='Each pressure field has its own spatial mean removed; pressure gradients unaffected.',
    residual_grid=50,residual_included=2116,residual_total=2500,residual_exclusion='Two-cell halo for common finite-difference stencil, not an accuracy-based exclusion',
    residuals='Steady nondimensional Navier-Stokes, central first derivatives and three-point Laplacian; interpolation and finite-difference error remain. These are not native OpenFOAM algebraic residuals.',
    manufactured_rotation_check=True,uncertainty='No error bars, single preserved deterministic model and simulation per configuration'),indent=2))
print('Rendered five existing-model figures with explicit direct-transfer limitations.')
