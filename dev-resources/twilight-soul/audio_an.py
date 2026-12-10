import numpy as np, librosa, json, scipy.signal as ss, os, sys
FPS=24; DUR=241.0; NF=int(DUR*FPS)
sr=22050
y,_=librosa.load('track22.wav',sr=sr,mono=True)
vp='sep/htdemucs/track/vocals.wav'
voc,_=librosa.load(vp,sr=sr,mono=True)
bj=json.load(open('/tmp/repo/dev-resources/eternal-world/data/beat.json')); bpm=bj['bpm']; t0=bj['t0']
per=60.0/bpm; beats=t0+np.arange(0,int((DUR-t0)/per)+1)*per
# verify beat phase via onset strength comb
hop=256; oenv=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop); tt_o=np.arange(len(oenv))*hop/sr
best=None
for off in np.linspace(-0.06,0.06,25):
    sc=np.interp(beats+off,tt_o,oenv).mean()
    if best is None or sc>best[0]: best=(sc,off)
print('beat phase refine offset',best[1]); beats=beats+best[1]
tt=np.arange(NF)/FPS
# vocal energy db
w=int(0.04*sr)
def frame_at(x,t,w): 
    c=int(t*sr); a=max(0,c-w//2); seg=x[a:a+w]; 
    return np.pad(seg,(0,w-len(seg)))
rms=np.array([np.sqrt(np.mean(frame_at(voc,t,int(0.05*sr))**2)+1e-12) for t in tt]); voc_db=20*np.log10(rms+1e-9)
mixr=np.array([np.sqrt(np.mean(frame_at(y,t,int(0.1*sr))**2)+1e-12) for t in tt])
# pitch
f0,vf,vp_=librosa.pyin(voc,fmin=120,fmax=900,sr=sr,frame_length=2048,hop_length=512)
tf=np.arange(len(f0))*512/sr
f0i=np.interp(tt,tf,np.nan_to_num(f0,nan=0)); vfi=np.interp(tt,tf,vf.astype(float))>0.5
midi=np.where(f0i>0,69+12*np.log2(np.maximum(f0i,1)/440),0)
# formants by LPC
def formants(seg):
    seg=seg*np.hamming(len(seg)); seg=np.append(seg[0],seg[1:]-0.97*seg[:-1])
    try: a=librosa.lpc(seg,order=14)
    except Exception: return 0,0
    r=np.roots(a); r=r[np.imag(r)>0.01]; fr=np.angle(r)*sr/(2*np.pi); bw=-0.5*sr/(2*np.pi)*np.log(np.abs(r))*2
    ok=[(f,b) for f,b in zip(fr,bw) if 200<f<3200 and b<400]; ok.sort()
    f1=[f for f,b in ok if f<1100]; f2=[f for f,b in ok if f>f1[0]+350] if f1 else []
    return (f1[0] if f1 else 0),(f2[0] if f2 else 0)
F1=np.zeros(NF);F2=np.zeros(NF)
for i,t in enumerate(tt):
    if voc_db[i]>-48:
        F1[i],F2[i]=formants(frame_at(voc,t,int(0.04*sr)))
def med(x,k=5): return ss.medfilt(x,k)
F1=med(F1,5);F2=med(F2,5)
np.savez('audio_feat.npz',beats=beats,voc_db=voc_db,F1=F1,F2=F2,midi=midi,voiced=vfi,mixr=mixr,bpm=bpm)
# structure map: per bar
bar=4*per; nb=int(DUR/bar)+1
print('bar len %.3fs'%bar)
act=(voc_db>-46)
for k in range(nb):
    a=beats[0]+k*bar; b=a+bar; ia=int(a*FPS); ib=min(NF,int(b*FPS))
    if ia>=NF: break
    va=act[ia:ib].mean(); me=mixr[ia:ib].mean(); mm=midi[ia:ib][midi[ia:ib]>0]
    print('bar%3d t=%6.1f vocal %-10s mix %-14s pitch %s'%(k,a,'#'*int(va*10),'|'*int(me*140),'%.0f'%np.median(mm) if len(mm) else '-'))
