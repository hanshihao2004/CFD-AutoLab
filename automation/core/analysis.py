"""Exports and comparisons for a single uniform, orthogonal, 2-D block."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from .foam import field


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def table(path, names, values):
    np.savetxt(path,values,delimiter=',',header=','.join(names),comments='',fmt='%.12g')


def metrics(pred, ref):
    err = np.asarray(pred)-ref
    return dict(mae=float(np.mean(abs(err))),rmse=float(np.sqrt(np.mean(err**2))),
                relative_l2=float(np.linalg.norm(err)/max(np.linalg.norm(ref),1e-30)))


def ordered(case,n,time):
    folder = case/time
    if not (folder/'U').exists():
        target=float(time);candidates=[]
        for p in case.iterdir():
            if not p.is_dir() or not (p/'U').exists():continue
            try:delta=abs(float(p.name)-target)
            except ValueError:continue
            if delta<1e-8*max(1,abs(target)):candidates.append((delta,p))
        if not candidates:raise FileNotFoundError(f'No saved fields near time {time}: {case}')
        folder=min(candidates,key=lambda pair:pair[0])[1]
    centers = field(folder/'C',n*n,3)
    order = np.lexsort((centers[:,0], centers[:,1]))
    c = centers[order].reshape(n,n,3)
    x,y = c[0,:,0],c[:,0,1]
    if not (np.allclose(c[:,:,0],x[None,:]) and np.allclose(c[:,:,1],y[:,None])):
        raise ValueError('Expected an orthogonal, uniformly structured mesh')
    vel = field(folder/'U',n*n,3)[order].reshape(n,n,3)
    p = field(folder/'p',n*n)[order].reshape(n,n)
    omega = field(folder/'vorticity',n*n,3)[order].reshape(n,n,3)[:,:,2]
    return x,y,vel,p,omega


def centerlines(x,y,velocity,U,L):
    # Average/interpolate bracketing cell centres, including even meshes.
    u = np.array([np.interp(L/2,x,row) for row in velocity[:,:,0]])/U
    v = np.array([np.interp(L/2,y,col) for col in velocity[:,:,1].T])/U
    return (np.r_[0,y/L,1],np.r_[0,u,1]),(np.r_[0,x/L,1],np.r_[0,v,0])


def postprocess(case,cfg,re_value,n,state):
    out = case/'exports'; out.mkdir(exist_ok=True)
    U,L = cfg['fluid']['U'],cfg['fluid']['L']
    time = max((p for p in case.iterdir() if p.is_dir() and (p/'U').exists()),key=lambda p:float(p.name)).name
    x,y,velocity,p,omega = ordered(case,n,time)
    X,Y = np.meshgrid(x,y)
    table(out/'fullfield.csv',['x','y','z','u','v','w','p_kinematic','omega_z','Re','nu','time'],
          np.column_stack([X.ravel(),Y.ravel(),np.full(n*n,cfg['fluid']['thickness']/2),
          velocity.reshape(-1,3),p.ravel(),omega.ravel(),np.full(n*n,re_value),
          np.full(n*n,state['nu']),np.full(n*n,float(time))]))
    vertical,horizontal = centerlines(x,y,velocity,U,L)
    table(out/'vertical_centerline.csv',['y_over_L','u_over_U'],np.column_stack(vertical))
    table(out/'horizontal_centerline.csv',['x_over_L','v_over_U'],np.column_stack(horizontal))
    table(out/'convergence.csv',['time','relative_rate'],np.array([[v['time'],v['relative_rate']] for v in state['history']]).reshape(-1,2))
    summary = dict(Re=re_value,mesh=n,steady=state['steady'],time=float(time),
                   omega_min=float(omega.min()),omega_max=float(omega.max()),
                   omega_rms=float(np.sqrt(np.mean(omega**2))))
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    root = Path(__file__).resolve().parents[1]
    for ax,filename,line,label in zip(axes,['ghiau.txt','ghiav.txt'],[vertical,horizontal],['u(y)','v(x)']):
        coord,value = line
        ax.plot(coord,value,label=f'CFD {n}x{n}')
        if re_value in (100,400,1000):
            data = np.loadtxt(root/'benchmarks'/filename)
            reference = data[:,{100:1,400:2,1000:3}[re_value]]
            predicted = np.interp(data[:,0],coord,value)
            used = np.ones(len(data),dtype=bool)
            if re_value==400 and filename=='ghiav.txt':
                used &= ~np.isclose(data[:,0],0.9063)
            summary[label] = metrics(predicted[used],reference[used])
            summary[label]['points_used'] = int(used.sum())
            table(out/f'{filename[:-4]}_comparison.csv',['coordinate','reference','cfd','included'],
                  np.column_stack([data[:,0],reference,predicted,used.astype(int)]))
            ax.scatter(data[used,0],reference[used],marker='x',label='Ghia transcription')
            if not used.all(): ax.scatter(data[~used,0],reference[~used],facecolors='none',edgecolors='red',label='Excluded suspect point')
        ax.set(xlabel='y/L' if label=='u(y)' else 'x/L',ylabel='u/U' if label=='u(y)' else 'v/U',title=label)
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle(f'Re={re_value:g}, steady={state["steady"]}')
    fig.tight_layout(); fig.savefig(out/'ghia.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,data,title in zip(axes,[np.linalg.norm(velocity[:,:,:2],axis=2)/U,p/U**2,omega*L/U],['Speed / U','Kinematic pressure / U²','Signed vorticity L/U']):
        options=dict(cmap='viridis') if title=='Speed / U' else dict(cmap='coolwarm')
        if title=='Signed vorticity L/U':
            bound=max(float(np.max(abs(data))),1e-12)
            options['norm']=SymLogNorm(linthresh=min(1,bound),vmin=-bound,vmax=bound)
            title+=' (symlog)'
        elif title=='Kinematic pressure / U²':
            bound=max(float(np.max(abs(data))),1e-12)
            options.update(vmin=-bound,vmax=bound)
        image=ax.pcolormesh(X/L,Y/L,data,shading='auto',**options)
        fig.colorbar(image,ax=ax); ax.set(title=title,xlabel='x/L',ylabel='y/L',aspect='equal')
    axes[0].streamplot(x/L,y/L,velocity[:,:,0]/U,velocity[:,:,1]/U,color='k',density=1,linewidth=.4)
    fig.tight_layout(); fig.savefig(out/'fields.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots()
    if state['history']:
        ax.semilogy([h['time']*U/L for h in state['history']],[max(h['relative_rate'],1e-16) for h in state['history']],'-o')
    ax.axhline(cfg['steady']['relative_rate'],color='r',ls='--'); ax.set(xlabel='t U/L',ylabel='Relative velocity change per convective time')
    fig.tight_layout();fig.savefig(out/'convergence.png',dpi=160);plt.close(fig)
    dump(out/'metrics.json',summary)


def interpolate_grid(source,xnew,ynew):
    x,y,data = source
    alongx=np.array([np.interp(xnew,x,row) for row in data])
    return np.array([np.interp(ynew,y,col) for col in alongx.T]).T


def mesh_compare(study,cfg):
    out=study/'analysis';out.mkdir(exist_ok=True)
    rows=[];excluded=[]
    for e in cfg['experiments']:
        available=[]
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for n in sorted(e['meshes']):
            case=study/f'Re{e["Re"]:g}_N{n}'
            status=case/'status.json'
            if not status.exists(): continue
            state=json.loads(status.read_text())
            if state['state']!='completed' or not state['steady']:
                excluded.append(dict(case=case.name,state=state['state'])); continue
            for ax,filename in zip(axes,['vertical_centerline.csv','horizontal_centerline.csv']):
                data=np.loadtxt(case/'exports'/filename,delimiter=',',skiprows=1)
                ax.plot(data[:,0],data[:,1],label=f'{n}x{n}')
            available.append((n,case,state))
        for (nc,coarse,sc),(nf,fine,sf) in zip(available,available[1:]):
            xc,yc,uc,pc,wc=ordered(coarse,nc,f'{sc["final_time"]:.12g}')
            xf,yf,uf,pf,wf=ordered(fine,nf,f'{sf["final_time"]:.12g}')
            # Fine -> coarse centres: no extrapolation or wall clamping.
            uv=np.stack([interpolate_grid((xf,yf,uf[:,:,i]),xc,yc) for i in (0,1)],axis=2)
            pi=interpolate_grid((xf,yf,pf),xc,yc); wi=interpolate_grid((xf,yf,wf),xc,yc)
            row=dict(Re=e['Re'],coarse=nc,fine=nf,velocity_relative_l2=metrics(uc[:,:,:2],uv)['relative_l2'],
                     pressure_relative_l2=metrics(pc-pc.mean(),pi-pi.mean())['relative_l2'],
                     vorticity_relative_l2=metrics(wc,wi)['relative_l2'])
            for name in ('vertical','horizontal'):
                a=np.loadtxt(coarse/'exports'/f'{name}_centerline.csv',delimiter=',',skiprows=1)
                b=np.loadtxt(fine/'exports'/f'{name}_centerline.csv',delimiter=',',skiprows=1)
                row[name+'_relative_l2']=metrics(a[:,1],np.interp(a[:,0],b[:,0],b[:,1]))['relative_l2']
            rows.append(row)
        for ax,label in zip(axes,['u(y)','v(x)']):
            ax.set(title=label,xlabel='coordinate / L',ylabel='velocity / U');ax.grid(alpha=.3)
            if available: ax.legend()
        fig.suptitle(f'Re={e["Re"]:g}: {len(available)} steady grids')
        fig.tight_layout();fig.savefig(out/f'mesh_Re{e["Re"]:g}.png',dpi=160);plt.close(fig)
    dump(out/'mesh_comparison.json',dict(comparisons=rows,excluded=excluded,
        note='Pairwise differences on coarse cell centres, not a grid-independence certificate. At least two steady grids required.'))
    if rows:
        with (out/'mesh_comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
