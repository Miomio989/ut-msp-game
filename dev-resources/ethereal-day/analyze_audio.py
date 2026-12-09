import numpy as np, librosa, json, scipy.signal as ss
FPS=24; DUR=241.0
y,sr=librosa.load('track22.wav',sr=22050,mono=True)
voc,_=librosa.load('sep/htdemucs/track/vocals.wav',sr=22050,mono=True)
hop=512
tempo,bt=librosa.beat.beat_track(y=y,sr=sr,hop_length=hop,start_bpm=120,tightness=120)
beats=librosa.frames_to_time(bt,sr=sr,hop_length=hop); tempo=float(np.atleast_1d(tempo)[0])
print('tempo',tempo,'nbeats',len(beats),'first',beats[:4])
# energy
rms=librosa.feature.rms(y=y,hop_length=hop)[0]; vr=librosa.feature.rms(y=voc,hop_length=hop)[0]
t_fr=np.arange(len(rms))*hop/sr
# structure via beat-sync mfcc+chroma
mf=librosa.feature.mfcc(y=y,sr=sr,hop_length=hop,n_mfcc=13); ch=librosa.feature.chroma_cqt(y=y,sr=sr,hop_length=hop)
feat=np.vstack([librosa.util.normalize(mf[1:],axis=1),ch]); bsf=librosa.util.sync(feat,bt,aggregate=np.median)
K=10; seg=librosa.segment.agglomerative(bsf,K); sb=bt[np.r_[seg,len(bt)-1][:K+1] if False else seg]
segt=sorted(set([0.0]+list(librosa.frames_to_time(sb,sr=sr,hop_length=hop))+[DUR]))
print('sections (s, mean dB, vocal dB):')
db=librosa.amplitude_to_db(rms+1e-6); vdb=librosa.amplitude_to_db(vr+1e-6)
for a,b in zip(segt[:-1],segt[1:]):
    m=(t_fr>=a)&(t_fr<b); print(f'  {a:6.1f}-{b:6.1f}  len {b-a:5.1f}  mix {db[m].mean():6.1f}  voc {vdb[m].mean():6.1f}  vocal_active {(vdb[m]>-38).mean():.2f}')
# per-frame features at FPS
tt=np.arange(int(DUR*FPS))/FPS
def at(arr,times=t_fr): return np.interp(tt,times,arr)
vo=at(vdb); mix=at(db)
# f0 on vocals
f0,vf,vp=librosa.pyin(voc,fmin=130,fmax=1100,sr=sr,frame_length=2048,hop_length=hop,fill_na=np.nan)
f0m=np.where(vf,f0,np.nan); midi=librosa.hz_to_midi(f0m)
midi_i=np.interp(tt,t_fr[:len(midi)],np.nan_to_num(midi,nan=0)); voiced=np.interp(tt,t_fr[:len(vf)],vf.astype(float))>0.5
# formants via LPC on 11025Hz vocals
v11=librosa.resample(voc,orig_sr=22050,target_sr=11025); n=int(0.032*11025); hp=int(11025/48)
F1=np.zeros(len(tt)*2);F2=np.zeros(len(tt)*2)
pre=np.append(v11[0],v11[1:]-0.95*v11[:-1]); win=np.hamming(n)
for i in range(len(F1)):
    c=int(i*hp); seg_=pre[c:c+n]
    if len(seg_)<n or np.abs(seg_).max()<2e-3: F1[i]=F2[i]=0; continue
    try:
        a=librosa.lpc(seg_*win,order=12)
        r=np.roots(a); r=r[np.imag(r)>0.01]; fr=np.angle(r)*11025/(2*np.pi); bw=-np.log(np.abs(r))*11025/np.pi
        ok=(fr>200)&(fr<3500)&(bw<400); fr=np.sort(fr[ok])
        f1=[f for f in fr if 250<f<1000]; F1[i]=f1[0] if f1 else 0
        f2=[f for f in fr if f>(F1[i]+350 if F1[i] else 800) and f<2900]; F2[i]=f2[0] if f2 else 0
    except Exception: F1[i]=F2[i]=0
def smooth_nz(x,k=5):
    m=(x>0).astype(float); num=np.convolve(x,np.ones(k),'same'); den=np.convolve(m,np.ones(k),'same'); return np.where(den>0,num/np.maximum(den,1e-6),0)
F1=smooth_nz(F1,7); F2=smooth_nz(F2,7)
F1=F1.reshape(-1,2).mean(1); F2=F2.reshape(-1,2).mean(1)
beat_pos=np.zeros(len(tt))
np.savez('audio_feat.npz',tt=tt,voc_db=vo,mix_db=mix,midi=midi_i,voiced=voiced,F1=F1,F2=F2,beats=beats,segt=np.array(segt),tempo=tempo)
act=(vo>-38)
# vocal activity segments
runs=[];s=None
for i,a in enumerate(act):
    if a and s is None: s=i
    if (not a) and s is not None:
        if i-s>=6: runs.append((s/FPS,i/FPS))
        s=None
print('vocal phrases (s):',' '.join(f'{a:.0f}-{b:.0f}' for a,b in runs))
print('voc dB range',np.percentile(vo,[5,50,95]),'midi range',np.percentile(midi_i[voiced],[5,50,95]),'F1',np.percentile(F1[F1>0],[10,50,90]),'F2',np.percentile(F2[F2>0],[10,50,90]))
print('beat interval median',np.median(np.diff(beats)),' beats:',len(beats))
