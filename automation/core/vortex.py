"""Streamfunction reconstruction on square uniform meshes, no SciPy dependency."""
import numpy as np


def dst1(values, axis):
    """Unnormalised DST-I, equivalent to 2*sum(a_j sin(pi*j*k/(m+1)))."""
    a=np.moveaxis(np.asarray(values,dtype=float),axis,0)
    extended=np.zeros((2*(len(a)+1),)+a.shape[1:])
    extended[1:len(a)+1]=a
    extended[len(a)+2:]=-a[::-1]
    result=-np.fft.fft(extended,axis=0).imag[1:len(a)+1]
    return np.moveaxis(result,0,axis)


def poisson_dirichlet(rhs, length=1.0):
    """Solve discrete Laplacian(psi)=rhs at interior nodes, psi=0 on walls."""
    m=rhs.shape[0]
    if rhs.shape!=(m,m) or m<2:
        raise ValueError('Expected square interior nodal values')
    n=m+1;h=length/n
    eigen1=(2*np.cos(np.pi*np.arange(1,n)/n)-2)/h**2
    coefficients=dst1(dst1(rhs,0),1)/(eigen1[:,None]+eigen1[None,:])
    interior=dst1(dst1(coefficients,0),1)/(2*n)**2
    psi=np.zeros((n+1,n+1));psi[1:-1,1:-1]=interior
    return psi


def streamfunction(omega,length=1.0):
    """Cell-centred curl -> vertex psi, with u=psi_y, v=-psi_x."""
    if omega.ndim!=2 or omega.shape[0]!=omega.shape[1]:
        raise ValueError('Only square uniform cavity grids supported')
    nodal=(omega[:-1,:-1]+omega[1:,:-1]+omega[:-1,1:]+omega[1:,1:])/4
    return poisson_dirichlet(-nodal,length)


def extremum(psi, row, col, length):
    n=psi.shape[0]-1;h=length/n
    y,x=row*h,col*h
    value=float(psi[row,col]);offset=np.zeros(2)
    if 0<row<n and 0<col<n:
        grad=np.array([(psi[row,col+1]-psi[row,col-1])/(2*h),
                       (psi[row+1,col]-psi[row-1,col])/(2*h)])
        cross=(psi[row+1,col+1]-psi[row+1,col-1]-psi[row-1,col+1]+psi[row-1,col-1])/(4*h*h)
        hessian=np.array([[(psi[row,col+1]-2*value+psi[row,col-1])/h**2,cross],
                          [cross,(psi[row+1,col]-2*value+psi[row-1,col])/h**2]])
        if abs(np.linalg.det(hessian))>1e-20:
            delta=-np.linalg.solve(hessian,grad)
            if np.max(abs(delta))<=h:
                offset=delta;value+=float(grad@delta+delta@hessian@delta/2)
    return dict(x=float(x+offset[0]),y=float(y+offset[1]),psi=value,
                node_x=float(x),node_y=float(y),method='local quadratic extremum of reconstructed streamfunction')


def vortices(psi,length=1.0):
    """Primary global negative extremum; secondary extrema are candidates only."""
    n=len(psi)-1
    primary=extremum(psi,*np.unravel_index(np.argmin(psi),psi.shape),length)
    candidates=[]
    threshold=max(abs(primary['psi'])*1e-6,1e-15)
    for row in range(1,n):
        for col in range(1,n):
            value=psi[row,col]
            if value<=threshold:continue
            neighbours=np.delete(psi[row-1:row+2,col-1:col+2].ravel(),4)
            if np.all(value>neighbours):
                candidates.append(extremum(psi,row,col,length))
    return dict(primary=primary,secondary_candidates=candidates,
                note='Derived from a discrete Poisson reconstruction; secondary candidates require mesh/flow inspection.')
