#!/usr/bin/env python3
"""Render the six priority CFD figures from the bundled, unmodified source data."""
import argparse
from pathlib import Path
import csv, json, hashlib, shutil, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],
    'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':7.5,'axes.linewidth':.65,'lines.linewidth':1.1,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':600})
BLUE='#0072B2'; ORANGE='#D55E00'; GREY='#737373'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).parent/'source_data')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent)
    args=parser.parse_args();data=args.data;out=args.output;out.mkdir(exist_ok=True,parents=True)
    qa=out/'qa';qa.mkdir(exist_ok=True)
    manifest=json.loads((data/'manifest.json').read_text())
    for name,h in manifest['sha256'].items():
        assert hashlib.sha256((data/name).read_bytes()).hexdigest()==h, name
    registry=[]

    def load(re_value,n,name):
        return np.loadtxt(data/f'Re{re_value}_N{n}'/name,delimiter=',',skiprows=1)

    def field(re_value,n):
        values=np.genfromtxt(data/f'Re{re_value}_N{n}/fullfield.csv',delimiter=',',names=True)
        assert len(values)==n*n and all(np.isfinite(values[k]).all() for k in values.dtype.names)
        order=np.lexsort((values['x'],values['y']));values=values[order]
        x=values['x'].reshape(n,n)[0];y=values['y'].reshape(n,n)[:,0]
        assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
        assert np.allclose(values['x'].reshape(n,n),x[None,:]) and np.allclose(values['y'].reshape(n,n),y[:,None])
        assert np.all(values['Re']==re_value) and np.allclose(values['nu'],1/re_value)
        return x,y,{k:values[k].reshape(n,n) for k in ('u','v','w','omega_z')}

    def mark(ax,letter):
        ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-18,9),textcoords='offset points',
                    fontsize=9,fontweight='bold',annotation_clip=False)

    def save(fig,stem,axes):
        for letter,ax in zip('abcdef',axes):mark(ax,letter)
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list('abcdef')[:len(axes)],
            json_out=qa/f'{stem}.alignment.json',overlay_svg=qa/f'{stem}.alignment.svg',
            tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
        fig.savefig(out/f'{stem}.pdf',dpi=600)
        fig.savefig(out/f'{stem}.svg',dpi=600)
        fig.savefig(out/f'{stem}.png',dpi=600)
        fig.savefig(out/f'{stem}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        registry.append(dict(figure=stem,panels=len(axes),width_mm=float(fig.get_figwidth()*25.4),height_mm=float(fig.get_figheight()*25.4)))
        plt.close(fig)

    # Fig 4: one component per row, matched axes between Reynolds numbers.
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.8))
    fig.subplots_adjust(left=.085,right=.985,bottom=.10,top=.84,wspace=.38,hspace=.65)
    metrics=[]
    for col,(re_value,n) in enumerate([(100,200),(400,200),(1000,300)]):
        for row,(filename,ghia,label,ylimits) in enumerate([
            ('vertical_centerline.csv','ghiau_comparison.csv',('y / L','u / U'),(-.45,1.05)),
            ('horizontal_centerline.csv','ghiav_comparison.csv',('x / L','v / U'),(-.60,.45))]):
            ax=axes[row,col];curve=load(re_value,n,filename);reference=load(re_value,n,ghia)
            assert np.all(np.diff(curve[:,0])>0)
            predicted=np.interp(reference[:,0],curve[:,0],curve[:,1])
            np.testing.assert_allclose(predicted,reference[:,2],atol=1e-10)
            included=reference[:,3].astype(bool)
            assert len(reference)==17 and included.sum()==(16 if (re_value==400 and row==1) else 17)
            relative=float(np.linalg.norm(predicted[included]-reference[included,1])/np.linalg.norm(reference[included,1]))
            metrics.append(dict(Re=re_value,mesh=n,component='u(y)' if row==0 else 'v(x)',relative_l2=relative,included=int(included.sum()),total=len(reference)))
            ax.plot(curve[:,0],curve[:,1],color=BLUE,label='OpenFOAM')
            ax.plot(reference[included,0],reference[included,1],linestyle='none',marker='o',ms=3.5,
                    markerfacecolor='none',markeredgewidth=.7,color='black',label='Ghia transcription')
            if not included.all():
                ax.plot(reference[~included,0],reference[~included,1],linestyle='none',marker='D',ms=4,
                        markerfacecolor='none',color=ORANGE,label='Suspect point (excluded)')
            ax.set(xlim=(-.025,1.025),ylim=ylimits,xlabel=label[0],ylabel=label[1],
                   title=f'Re={re_value}, N={n}\nRelative L2 = {relative*100:.3f}%')
            ax.set_xticks([0,.5,1]);ax.grid(color='#DDDDDD',linewidth=.4,zorder=0)
    handles=[Line2D([],[],color=BLUE,label='OpenFOAM'),Line2D([],[],color='black',ls='none',marker='o',mfc='none',ms=4,label='Ghia transcription'),
             Line2D([],[],color=ORANGE,ls='none',marker='D',mfc='none',ms=4,label='Suspect point (excluded)')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.995),ncol=3)
    save(fig,'fig04_ghia_centerlines',list(axes.ravel()))
    with (out/'ghia_error_statistics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)

    # Fig 1: use every available centreline point; line style is redundant with colour.
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.9))
    fig.subplots_adjust(left=.09,right=.985,bottom=.19,top=.72,wspace=.32)
    for n,color,style in [(50,GREY,':'),(100,ORANGE,'--'),(200,BLUE,'-')]:
        for ax,filename in zip(axes,['vertical_centerline.csv','horizontal_centerline.csv']):
            curve=load(100,n,filename);assert np.all(np.diff(curve[:,0])>0)
            ax.plot(curve[:,0],curve[:,1],color=color,ls=style,label=f'{n} x {n}')
    for ax,labels,lim,title in zip(axes,[('y / L','u / U'),('x / L','v / U')],[(-.3,1.05),(-.3,.25)],['Vertical centreline','Horizontal centreline']):
        ax.set(xlim=(0,1),ylim=lim,xlabel=labels[0],ylabel=labels[1],title=title);ax.grid(color='#DDDDDD',lw=.4)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.55,.98),ncol=3,title='Re=100')
    save(fig,'fig01_Re100_grid_centerlines',list(axes))

    selected=[(100,200),(400,200),(1000,300)]
    fields={re_value:field(re_value,n) for re_value,n in selected}
    centres={re_value:json.loads((data/f'Re{re_value}_N{n}/vortices.json').read_text()) for re_value,n in selected}

    def triptych():
        fig,axes=plt.subplots(1,3,figsize=(7.2,2.85))
        fig.subplots_adjust(left=.07,right=.90,bottom=.22,top=.81,wspace=.25)
        for ax,(re_value,n) in zip(axes,selected):
            ax.set(xlim=(0,1),ylim=(0,1),xlabel='x / L',ylabel='y / L',aspect='equal',title=f'Re={re_value}, N={n}')
            ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.spines[['top','right']].set_visible(True)
        return fig,axes

    fig,axes=triptych()
    for ax,(re_value,n) in zip(axes,selected):
        x,y,a=fields[re_value];speed=np.sqrt(a['u']**2+a['v']**2+a['w']**2)
        assert speed.min()>=0 and speed.max()<=1+1e-6
        image=ax.pcolormesh(x,y,speed,cmap='viridis',vmin=0,vmax=1,shading='auto',rasterized=True)
    cax=fig.add_axes([.93,.25,.015,.49]);fig.colorbar(image,cax=cax,ticks=[0,.5,1]);cax.set_title('Speed / U',loc='right',fontsize=8,pad=24)
    save(fig,'fig05_speed_fields',list(axes))

    fig,axes=triptych()
    for ax,(re_value,n) in zip(axes,selected):
        x,y,a=fields[re_value]
        ax.streamplot(x,y,a['u'],a['v'],color='#303030',density=1.5,linewidth=.45,arrowsize=.65)
        record=centres[re_value];primary=record['primary']
        ax.plot(primary['x'],primary['y'],'o',ms=4,mfc='white',mec=BLUE,mew=.9)
        for candidate in record['secondary_candidates']:
            ax.plot(candidate['x'],candidate['y'],'^',ms=3.5,mfc='none',mec=ORANGE,mew=.7)
            # Additional unmodified-velocity integration seeds make weak corner circulation inspectable.
            starts=np.array([[candidate['x']+3/n,candidate['y']],[candidate['x'],candidate['y']+3/n]])
            starts=starts[(starts[:,0]>x[0])&(starts[:,0]<x[-1])&(starts[:,1]>y[0])&(starts[:,1]<y[-1])]
            if len(starts):ax.streamplot(x,y,a['u'],a['v'],start_points=starts,color='#303030',density=1.5,
                linewidth=.45,arrowsize=.65,integration_direction='both',broken_streamlines=False,maxlength=3)
    handles=[Line2D([],[],color=BLUE,ls='none',marker='o',mfc='white',ms=4,label='Primary centre estimate'),
             Line2D([],[],color=ORANGE,ls='none',marker='^',mfc='none',ms=4,label='Secondary candidates')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2)
    save(fig,'fig06_streamlines',list(axes))

    fig,axes=triptych()
    bound=max(float(np.max(abs(fields[re_value][2]['omega_z']))) for re_value,n in selected)
    norm=SymLogNorm(linthresh=1,vmin=-bound,vmax=bound,base=10)
    for ax,(re_value,n) in zip(axes,selected):
        x,y,a=fields[re_value]
        image=ax.pcolormesh(x,y,a['omega_z'],cmap='coolwarm',norm=norm,shading='auto',rasterized=True)
    cax=fig.add_axes([.93,.25,.015,.49]);fig.colorbar(image,cax=cax,ticks=[-100,-10,-1,0,1,10,100]);cax.set_title('ωz L/U',loc='right',fontsize=8,pad=24)
    fig.text(.5,.035,'Common symmetric-log scale; linear threshold = 1',ha='center',fontsize=7.5)
    save(fig,'fig07_signed_vorticity',list(axes))

    # Fig 9: connect only the three deterministic observations; no fit or uncertainty invention.
    res=np.array([r for r,n in selected]);px=np.array([centres[r]['primary']['x'] for r in res]);py=np.array([centres[r]['primary']['y'] for r in res])
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6))
    fig.subplots_adjust(left=.095,right=.98,bottom=.18,top=.79,wspace=.38)
    for ax in axes:ax.set_box_aspect(1)
    axes[0].plot(res,px,'o-',color=BLUE,ms=4,label='x / L')
    axes[0].plot(res,py,'s--',color=ORANGE,ms=4,label='y / L')
    axes[0].set(xlim=(30,1070),ylim=(.5,.78),xticks=res,xlabel='Reynolds number',ylabel='Centre coordinate / L',title='Coordinates versus Re')
    axes[0].grid(color='#DDDDDD',lw=.4)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.15,.985),ncol=2)
    axes[1].plot(px,py,'o-',color=BLUE,ms=4)
    for r,x,y,offset in zip(res,px,py,[(8,7),(-53,7),(10,-15)]):
        axes[1].annotate(f'Re={r}',(x,y),xytext=offset,textcoords='offset points',fontsize=8)
    axes[1].set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],xlabel='x / L',ylabel='y / L',title='Location in the cavity')
    axes[1].spines[['top','right']].set_visible(True)
    save(fig,'fig09_primary_vortex',list(axes))
    with (out/'primary_centre_coordinates.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['Re','mesh','x_over_L','y_over_L','psi_over_UL'])
        for r,n in selected:writer.writerow([r,n,centres[r]['primary']['x'],centres[r]['primary']['y'],centres[r]['primary']['psi']])
    (qa/'figure_registry.json').write_text(json.dumps(registry,indent=2))
    (qa/'normalisation.json').write_text(json.dumps(dict(U=1,L=1,speed_range=[0,1],vorticity_symmetric_bound=bound,
        vorticity_symlog_linear_threshold=1,field_grids=dict(selected),source_rows_used=sum(n*n for r,n in selected),
        replicates='one deterministic steady solution per configuration; no statistical error bars',
        source_hashes_checked=True),indent=2))
    print('Rendered six priority figures; source hashes verified.')


if __name__=='__main__':main()
