"""Source-data-only plots: this entry never reads model weights or trains."""
import argparse,csv,json,hashlib,shutil
from pathlib import Path
from common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from audit_panel_alignment import require_matplotlib_panel_alignment
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],
 'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
 'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none'})
BLUE='#0072B2';ORANGE='#D55E00';GREY='#777777';GREEN='#009E73'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['pilot','full'],default='pilot');args=parser.parse_args()
    phase=args.phase;pilot=phase=='pilot';cfg=protocol();run='pilot_three' if pilot else 'full_six';res=[500] if pilot else [500,700,1200]
    status=json.loads((RESULTS/'comparison'/(phase+'_evaluation_status.json')).read_text());assert status['state']=='completed'
    out=RESULTS/'figures'/phase;out.mkdir(parents=True,exist_ok=True);qa=out/'qa';qa.mkdir(exist_ok=True);source=out/'source_data';source.mkdir(exist_ok=True)
    registry=[];sources={}
    def capture(path):
        path=Path(path);relative=path.relative_to(ROOT).as_posix();target=source/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==sha(path),'Figure source changed after snapshot'
        else:shutil.copyfile(path,target)
        sources[relative]=sha(path);return target
    capture(PROTOCOL);capture(ROOT/'automation/multi_re/figure_contracts.json')
    capture(RESULTS/'comparison'/(phase+'_evaluation_status.json'))
    rows=list(csv.DictReader(capture(RESULTS/'comparison'/(phase+'_metrics.csv')).open()))
    capture(RESULTS/'comparison'/(phase+'_continuity.csv'));capture(RESULTS/'comparison'/(phase+'_model_seal.json'))
    records={};paths={};n=cfg['sampling']['grid']
    for rv in [100]+res:
        kind='comparison' if rv==100 else 'extrapolation' if pilot or rv==1200 else 'interpolation'
        p=RESULTS/kind/phase/run/f'Re{rv}';paths[rv]=p
        a=np.genfromtxt(capture(p/'comparison.csv'),delimiter=',',names=True);assert len(a)==n*n
        assert all(np.isfinite(a[k]).all() for k in a.dtype.names);records[rv]=a
        capture(p/'evaluation.json')
    def save(fig,stem,axes):
        for letter,ax in zip('abcdefghijkl',axes):ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-18,9),textcoords='offset points',fontsize=9,fontweight='bold',annotation_clip=False)
        require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list('abcdefghijkl')[:len(axes)],json_out=qa/(stem+'.alignment.json'),overlay_svg=qa/(stem+'.alignment.svg'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
        fig.savefig(out/(stem+'.pdf'),dpi=600)
        fig.savefig(out/(stem+'.svg'),dpi=600)
        fig.savefig(out/(stem+'.png'),dpi=600)
        fig.savefig(out/(stem+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        registry.append(dict(figure=stem,panels=len(axes),width_mm=fig.get_figwidth()*25.4,height_mm=fig.get_figheight()*25.4));plt.close(fig)
    def square(ax,title):
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='x / L',ylabel='y / L',title=title)
        ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.spines[['top','right']].set_visible(True)
    def mesh(ax,a,value,**kwargs):
        return ax.pcolormesh(a['x'].reshape(n,n)[0],a['y'].reshape(n,n)[:,0],np.ma.asarray(value).reshape(n,n),shading='auto',rasterized=True,**kwargs)
    def group_title(rv):return f'Re={rv} '+('(pilot extrapolation)' if pilot else '(extrapolation)' if rv==1200 else '(interpolation)')
    # Matched CFD/prediction fields: speed and pressure use separate physical scales.
    for rv in res:
        a=records[rv];fig,axes=plt.subplots(2,2,figsize=(7.2,5.4));fig.subplots_adjust(left=.08,right=.84,bottom=.11,top=.81,wspace=.40,hspace=.65)
        for row,component in enumerate(['speed','pressure']):
            values=[np.hypot(a['u_'+name],a['v_'+name]) if row==0 else a['p_'+name] for name in ['cfd','dnn']]
            bound=max(float(np.max(abs(v))) for v in values)
            for col,v in enumerate(values):
                ax=axes[row,col];square(ax,('CFD' if col==0 else 'Multi-Re DNN')+', '+component)
                im=mesh(ax,a,v,cmap='viridis' if row==0 else 'coolwarm',vmin=0 if row==0 else -bound,vmax=max(1,bound) if row==0 else bound)
            fig.canvas.draw();p=axes[row,-1].get_position();cax=fig.add_axes([.90,p.y0,.015,p.height]);fig.colorbar(im,cax=cax,label='Speed / U' if row==0 else "Pressure p' / U²")
        fig.text(.5,.98,group_title(rv),ha='center',va='top',fontsize=8.5);save(fig,f'fields_Re{rv}',list(axes.ravel()))
    # All three variables retained; common component scale across benchmark conditions.
    fig,axes=plt.subplots(3,len(res),figsize=(3.5 if pilot else 7.2,7.1),squeeze=False);fig.subplots_adjust(left=.16 if pilot else .07,right=.73 if pilot else .86,bottom=.10,top=.90,wspace=.30,hspace=.65)
    for row,k in enumerate(['u','v','p']):
        bound=max(float(records[rv]['abs_'+k].max()) for rv in res);norm=SymLogNorm(linthresh=1e-4,vmin=0,vmax=max(bound,1e-4))
        for col,rv in enumerate(res):
            ax=axes[row,col];square(ax,f'{k}, Re={rv}');im=mesh(ax,records[rv],records[rv]['abs_'+k],cmap='magma',norm=norm)
        fig.canvas.draw();p=axes[row,-1].get_position();cax=fig.add_axes([.81 if pilot else .91,p.y0,.018 if pilot else .015,p.height]);fig.colorbar(im,cax=cax,label='Absolute error (symlog)')
    fig.text(.5,.985,'Multi-Re DNN absolute errors',ha='center',va='top',fontsize=8.5)
    fig.text(.5,.02,'Pressure independently zero-mean; linear threshold = 0.0001',ha='center',fontsize=7.5);save(fig,'absolute_errors',list(axes.ravel()))
    # Profiles include original preserved single-condition baseline.
    fig,axes=plt.subplots(2,len(res),figsize=(7.2,5.1),squeeze=False);fig.subplots_adjust(left=.085,right=.985,bottom=.10,top=.76,wspace=.38,hspace=.70)
    for col,rv in enumerate(res):
        kind='extrapolation' if pilot or rv==1200 else 'interpolation'
        for row,name in enumerate(['vertical','horizontal']):
            q=np.loadtxt(capture(paths[rv]/(name+'_centerline.csv')),delimiter=',',skiprows=1)
            old=np.loadtxt(capture(RESULTS/kind/phase/'legacy_Re100'/f'Re{rv}'/(name+'_centerline.csv')),delimiter=',',skiprows=1)
            ax=axes[row,col];ax.plot(q[:,0],q[:,1],color=GREY,ls=':',label='CFD');ax.plot(q[:,0],q[:,2],color=BLUE,label='Multi-Re DNN');ax.plot(old[:,0],old[:,2],color=ORANGE,ls='--',label='Original Re100 DNN')
            ax.set(xlim=(0,1),ylim=(-.55,1.08) if row==0 else (-.65,.55),xlabel='y / L' if row==0 else 'x / L',ylabel='u / U' if row==0 else 'v / U',title=f'Re={rv}');ax.grid(color='#DDDDDD',lw=.4)
    # Include every raw predicted wall/interior value, including extrapolation overshoot.
    for row in range(2):
        values=np.concatenate([line.get_ydata() for ax in axes[row] for line in ax.lines])
        assert np.isfinite(values).all()
        pad=.05*max(float(np.ptp(values)),1e-12)
        for ax in axes[row]:ax.set_ylim(float(values.min())-pad,float(values.max())+pad)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.96),ncol=3);save(fig,'centreline_comparison',list(axes.ravel()))
    # Streamline and signed vorticity on exactly the same uniform grid/stencil.
    for rv in res:
        a=records[rv];fig,axes=plt.subplots(2,2,figsize=(7.2,5.6));fig.subplots_adjust(left=.08,right=.84,bottom=.10,top=.82,wspace=.40,hspace=.65)
        bound=max(float(np.max(abs(a['omega_'+s]))) for s in ['cfd','dnn']);norm=SymLogNorm(linthresh=1,vmin=-bound,vmax=bound)
        for col,s in enumerate(['cfd','dnn']):
            x=a['x'].reshape(n,n)[0];y=a['y'].reshape(n,n)[:,0]
            square(axes[0,col],('CFD' if col==0 else 'DNN')+' streamlines');axes[0,col].streamplot(x,y,a['u_'+s].reshape(n,n),a['v_'+s].reshape(n,n),density=1.3,color='#303030',linewidth=.45,arrowsize=.65)
            square(axes[1,col],('CFD' if col==0 else 'DNN')+' signed vorticity');im=mesh(axes[1,col],a,a['omega_'+s],cmap='coolwarm',norm=norm)
        fig.canvas.draw();p=axes[1,-1].get_position();cax=fig.add_axes([.90,p.y0,.015,p.height]);fig.colorbar(im,cax=cax,label='Vorticity L/U (symlog)')
        fig.text(.5,.98,group_title(rv),ha='center',va='top',fontsize=8.5);save(fig,f'circulation_Re{rv}',list(axes.ravel()))
    # Continuity: fixed derivative halo, shared signed scale for all six panels.
    bound=max(float(np.max(abs(records[rv]['continuity_'+s][records[rv]['included_derivative'].astype(bool)]))) for rv in res for s in ['cfd','dnn'])
    norm=SymLogNorm(linthresh=1e-4,vmin=-bound,vmax=bound)
    fig,axes=plt.subplots(2,len(res),figsize=(3.5 if pilot else 7.2,5.4),squeeze=False);fig.subplots_adjust(left=.14 if pilot else .07,right=.70 if pilot else .83,bottom=.18 if pilot else .12,top=.82,wspace=.30,hspace=.65)
    for col,rv in enumerate(res):
        a=records[rv]
        for row,s in enumerate(['cfd','dnn']):
            ax=axes[row,col];square(ax,f'{s.upper()}, Re={rv}');ax.set_facecolor('#ECECEC')
            im=mesh(ax,a,np.ma.masked_where(~a['included_derivative'].astype(bool),a['continuity_'+s]),cmap='coolwarm',norm=norm)
    cax=fig.add_axes([.78 if pilot else .87,.30,.02 if pilot else .015,.40]);fig.colorbar(im,cax=cax,label='Continuity residual (symlog)')
    fig.text(.5,.985,'Matched finite-difference continuity diagnostic',ha='center',va='top',fontsize=8)
    fig.text(.5,.025,'Two-cell halo: 10000 → 9216\nCommon linear threshold = 0.0001' if pilot else 'Two-cell halo excluded: 10000 → 9216; common linear threshold = 0.0001',ha='center',fontsize=7.5);save(fig,'continuity_residuals',list(axes.ravel()))
    # All recorded epochs, validation points shown only when actually evaluated.
    model_names=['pilot_three'] if pilot else ['full_two','full_four','full_six'];colours=[BLUE] if pilot else [GREY,ORANGE,BLUE]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4));fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.73,wspace=.35)
    for name,c in zip(model_names,colours):
        h=list(csv.DictReader(capture(RESULTS/'training'/name/'history.csv').open()));epochs=np.array([int(r['epoch']) for r in h]);train=np.array([float(r['train_loss']) for r in h]);assert np.all(train>0)
        observed=[r for r in h if r['val_loss']!=''];v=np.array([float(r['val_loss']) for r in observed]);assert np.all(v>0)
        display={'pilot_three':'3 training Re','full_two':'2 training Re','full_four':'4 training Re','full_six':'6 training Re'}[name]
        axes[0].plot(epochs,train,color=c,label=display);axes[1].plot([int(r['epoch']) for r in observed],v,color=c)
    for ax,title in zip(axes,['Training','Validation: held-out Re=300']):ax.set(xlabel='Epoch',ylabel='Standardised MSE loss',yscale='log',title=title);ax.grid(color='#DDDDDD',lw=.4)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.98),ncol=3)
    if not pilot:fig.text(.5,.025,'Each model uses its own training-only scaler; compare physical errors in Benchmark',ha='center',fontsize=7.5)
    save(fig,'training_validation_loss',list(axes))
    if not pilot:
        models=['legacy_Re100','full_two','full_four','full_six'];colours=[GREY,GREEN,ORANGE,BLUE]
        fig,axes=plt.subplots(1,3,figsize=(7.2,3.5));fig.subplots_adjust(left=.08,right=.985,bottom=.25,top=.72,wspace=.40)
        for ax,component in zip(axes,['u','v','p']):
            for index,(model,c) in enumerate(zip(models,colours)):
                values=[next(float(r['relative_l2'])*100 for r in rows if r['model']==model and int(r['Re'])==rv and r['component']==component) for rv in res]
                label={'legacy_Re100':'Original Re100 DNN','full_two':'2 training Re','full_four':'4 training Re','full_six':'6 training Re'}[model]
                ax.bar(np.arange(3)+(index-1.5)*.18,values,width=.18,color=c,label=label)
            ax.set(xticks=np.arange(3),xticklabels=['500\nInterp.','700\nInterp.','1200\nExtrap.'],ylabel='Relative L2 (%)',title=component);ax.grid(axis='y',color='#DDDDDD',lw=.4)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.98),ncol=2)
        fig.text(.5,.045,'Interp. = interpolation; Extrap. = extrapolation',ha='center',fontsize=7.5)
        save(fig,'interpolation_extrapolation_errors',list(axes))
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.4));fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.73,wspace=.35)
        for rv,c,style in zip(res,[GREEN,BLUE,ORANGE],['o-','s--','^:']):
            for ax,component in zip(axes,['velocity_vector','p']):
                values=[next(float(r['relative_l2'])*100 for r in rows if r['model']=='full_'+name and int(r['Re'])==rv and r['component']==component) for name in ['two','four','six']]
                ax.plot([2,4,6],values,style,color=c,label=f'Re={rv}')
        for ax,title in zip(axes,['Velocity vector','Zero-mean pressure']):ax.set(xticks=[2,4,6],xlabel='Number of training Reynolds conditions',ylabel='Relative L2 (%)',title=title);ax.grid(color='#DDDDDD',lw=.4)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.98),ncol=3);save(fig,'training_condition_count',list(axes))
        # Existing-model comparison at its own original condition as requested.
        a=records[100];old=np.genfromtxt(capture(RESULTS/'comparison'/phase/'legacy_Re100/Re100/comparison.csv'),delimiter=',',names=True)
        fig,axes=plt.subplots(2,3,figsize=(7.2,5.0));fig.subplots_adjust(left=.07,right=.87,bottom=.10,top=.84,wspace=.30,hspace=.65)
        for row in range(2):
            values=[np.hypot(a['u_cfd'],a['v_cfd']),np.hypot(old['u_dnn'],old['v_dnn']),np.hypot(a['u_dnn'],a['v_dnn'])] if row==0 else [a['p_cfd'],old['p_dnn'],a['p_dnn']]
            bound=max(float(np.max(abs(v))) for v in values)
            for col,(v,title) in enumerate(zip(values,['CFD','Original Re100 DNN','Multi-Re DNN'])):
                ax=axes[row,col];square(ax,title+'\n'+('Speed' if row==0 else 'Pressure'));im=mesh(ax,a,v,cmap='viridis' if row==0 else 'coolwarm',vmin=0 if row==0 else -bound,vmax=max(bound,1) if row==0 else bound)
            fig.canvas.draw();p=axes[row,-1].get_position();cax=fig.add_axes([.92,p.y0,.015,p.height]);fig.colorbar(im,cax=cax,label='Speed / U' if row==0 else "Pressure p' / U²")
        save(fig,'Re100_single_multi_comparison',list(axes.ravel()))
    writejson(source/'manifest.json',sources);writejson(qa/'figure_registry.json',registry)
    writejson(qa/'display_protocol.json',dict(phase=phase,benchmark_Re=res,model=run,source_hashes=sources,all_common_samples=10000,derivative_samples=9216,
        sampling='Declared common100x100 interpolation; native grids retained and evaluated separately',uncertainty='One fixed seed, no error bars; connecting lines guide eye only',pressure='Independently zero-mean',residuals='Finite-difference diagnostics, not native solver residuals',no_data_clipping=True))
    (qa/'notes.txt').write_text('The source preflight seed/mean warning refers to one fixed training seed and spatial pressure-mean alignment, not a seed aggregate. No independent repeated seeds exist, so variance/error bars cannot be estimated. All 10000 common field samples are retained. The derivative diagnostic alone excludes a fixed two-cell halo (10000 to 9216), marked in grey; no accuracy-based filtering. Centreline axes include all raw network values. Editable PDF/SVG text, colour meshes embedded at600dpi. Final rendered audits and manual review are recorded separately.\n')
    print(json.dumps(dict(figures=len(registry),panels=sum(r['panels'] for r in registry),output=str(out)),indent=2))
if __name__=='__main__':main()
