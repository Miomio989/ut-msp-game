import numpy as np, json
v=np.load('/tmp/work/vocals_44k.npy').astype(np.float32); m=v.mean(0)
sr=44100; fps=24; hop=sr//fps  # 1837 samples; use 1/fps hop
n=int(len(m)/ (sr/fps)); N=4096
f=np.fft.rfftfreq(N,1/sr); win=np.hanning(N)
E=np.zeros(n);F1=np.zeros(n);F2=np.zeros(n);Cn=np.zeros(n);flat=np.zeros(n)
for i in range(n):
    c=int((i+0.5)*sr/fps); a=max(0,c-N//2); seg=m[a:a+N]
    if len(seg)<N: seg=np.pad(seg,(0,N-len(seg)))
    S=np.abs(np.fft.rfft(seg*win))+1e-9
    E[i]=np.sqrt((seg**2).mean())
    band=(f>200)&(f<4000)
    # spectral envelope via smoothing (cepstral-ish): moving avg over 150Hz
    k=int(150/(f[1])); env=np.convolve(S,np.ones(k)/k,'same')
    b1=(f>250)&(f<1000); b2=(f>1000)&(f<3000)
    F1[i]=(env[b1]*f[b1]).sum()/env[b1].sum(); F2[i]=(env[b2]*f[b2]).sum()/env[b2].sum()
    Cn[i]=(S[band]*f[band]).sum()/S[band].sum()
# sections of vocal activity
thr=max(E.max()*0.04,1e-4)
act=(E>thr).astype(int)
# fill short gaps (<0.35s) and drop blips (<0.25s)
def runs(a):
    r=[];s=None
    for i,x in enumerate(a):
        if x and s is None:s=i
        if not x and s is not None:r.append([s,i]);s=None
    if s is not None:r.append([s,len(a)])
    return r
rs=runs(act); mg=[]
for r in rs:
    if mg and r[0]-mg[-1][1]<9: mg[-1][1]=r[1]
    else: mg.append(r)
mg=[r for r in mg if r[1]-r[0]>=6]
print('vocal phrases (s):',[(round(a/fps,1),round(b/fps,1)) for a,b in mg])
print('max E',E.max(),'thr',thr)
json.dump(dict(fps=fps,energy=[round(float(x),5) for x in E/ E.max()],f1=[int(x) for x in F1],f2=[int(x) for x in F2],phrases=[[a/fps,b/fps] for a,b in mg]),open('/tmp/work/vocal.json','w'))
