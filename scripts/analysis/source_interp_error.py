#!/usr/bin/env python3
# yvvyee: DCTIF interpolation error and high-frequency share of source luma frames (<clip>_f<idx>.y, luma only).
# usage: source_interp_error.py <dir with *.y>
import numpy as np, glob, os, collections, sys
F={1:[0,1,-3,63,4,-2,1,0],2:[-1,2,-5,62,8,-3,1,0],3:[-1,3,-8,60,13,-4,1,0],4:[-1,4,-10,58,17,-5,1,0],5:[-1,4,-11,52,26,-8,3,-1],6:[-1,3,-9,47,31,-10,4,-1],7:[-1,4,-11,45,34,-10,4,-1],8:[-1,4,-11,40,40,-11,4,-1]}
d=sys.argv[1]; R=collections.defaultdict(list)
for f in sorted(glob.glob(d+'/*.y')):
    n=os.path.basename(f).rsplit('_f',1)[0]; wh=n.split('_')[1]; w,h=map(int,wh.split('x')); ten='10bit' in n
    x=np.fromfile(f,dtype='<u2' if ten else 'u1').astype(np.float64).reshape(h,w)
    if ten: x/=4.0
    # high-frequency share (Hann window, AC energy)
    win=np.outer(np.hanning(h),np.hanning(w)); X=np.abs(np.fft.fft2((x-x.mean())*win))**2
    wy=np.abs(np.fft.fftfreq(h))[:,None]*2; wx=np.abs(np.fft.fftfreq(w))[None,:]*2   # 1.0 = Nyquist
    tot=X.sum(); hf50=X[np.maximum(wy,wx)>0.5].sum()/tot*100; hf25=X[np.maximum(wy,wx)>0.25].sum()/tot*100
    var=x.var(); grad=np.mean(np.abs(np.diff(x,axis=1)))
    # DCTIF vs ideal fractional shift (horizontal), circular, 32-sample border cropped
    Xf=np.fft.fft(x,axis=1); om=2*np.pi*np.fft.fftfreq(w)[None,:]; e={}
    for p,c in F.items():
        y=sum(c[k]*np.roll(x,-(k-3),axis=1) for k in range(8))/64.0
        Hi=np.exp(1j*om*p/16.0)
        if w%2==0: Hi[0,w//2]=np.cos(np.pi*p/16.0)
        yi=np.real(np.fft.ifft(Xf*Hi,axis=1))
        e[p]=np.mean((y-yi)[32:-32,32:-32]**2)
    R[n].append([hf50,hf25,var,grad,e[8],e[4],np.mean([e[p] for p in F])])
print('%-44s %7s %7s %8s %6s %8s %8s %8s'%('clip','hf>.5','hf>.25','var','grad','e_half','e_qtr','e_mean'))
for n,v in R.items():
    m=np.mean(v,axis=0); print('%-44s %7.4f %7.3f %8.1f %6.3f %8.4f %8.4f %8.4f'%(n,*m))
