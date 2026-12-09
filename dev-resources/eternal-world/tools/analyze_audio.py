import numpy as np, subprocess, json
subprocess.run(['/tmp/work/ffmpeg','-y','-loglevel','error','-i','/tmp/work/track0/nostalogic.mp4','-ac','1','-ar','22050','-f','f32le','/tmp/work/track_22k.f32'],check=True)
x=np.fromfile('/tmp/work/track_22k.f32',dtype=np.float32); sr=22050; N=2048; H=512
win=np.hanning(N); nfr=1+(len(x)-N)//H
fr=np.lib.stride_tricks.as_strided(x,(nfr,N),(x.strides[0]*H,x.strides[0])).copy()*win
S=np.abs(np.fft.rfft(fr,axis=1)).astype(np.float32)
# mel-ish bands
f=np.fft.rfftfreq(N,1/sr); edges=np.geomspace(40,9000,41); B=np.stack([S[:,(f>=edges[i])&(f<edges[i+1])].sum(1) for i in range(40)],1)
L=np.log1p(B*10); flux=np.maximum(0,np.diff(L,axis=0)).sum(1); flux=np.r_[0,flux]; flux=(flux-flux.mean())/flux.std()
fps=sr/H
# tempo via autocorr
ac=np.correlate(flux,flux,'full')[len(flux)-1:]; lo=int(fps*60/200); hi=int(fps*60/60)
cand=np.arange(lo,hi); sc=ac[lo:hi]
# weight prior around 120
bpms=60*fps/cand; prior=np.exp(-0.5*(np.log2(bpms/120))**2/0.6**2); sc=sc*prior
best=cand[np.argmax(sc)]; bpm=60*fps/best
print('tempo est',bpm, 'top5',[ (round(60*fps/c,1)) for c in cand[np.argsort(-sc)[:8]]])
# refine bpm by scanning beat grid score
def grid_score(bpm,ph):
    per=60/bpm*fps; idx=np.round(np.arange(ph,len(flux)-1,per)).astype(int); return flux[idx].sum()
bs=None
for b in np.arange(bpm-6,bpm+6,0.05):
    for ph in np.arange(0,60/b*fps,1.0):
        s=grid_score(b,ph)
        if bs is None or s>bs[0]: bs=(s,b,ph)
print('refined',bs)
_,bpm,ph=bs; per=60/bpm
t0=ph/fps
rms=np.sqrt((fr**2).mean(1)/ (win**2).mean())
sec=[]
for t in range(0,241,4):
    a=int(t*fps);b=int((t+4)*fps); sec.append(round(float(rms[a:b].mean()),3) if b>a else 0)
print('rms/4s',sec)
cent=(S*f).sum(1)/(S.sum(1)+1e-9)
print('cent/4s',[int(cent[int(t*fps):int((t+4)*fps)].mean()) for t in range(0,240,4)])
json.dump(dict(bpm=float(bpm),t0=float(t0),dur=len(x)/sr),open('/tmp/work/beat.json','w'))
np.save('/tmp/work/rms22.npy',rms)
