import numpy as np, torch, subprocess, sys, time
from demucs.pretrained import get_model
from demucs.apply import apply_model
subprocess.run(['/tmp/work/ffmpeg','-y','-loglevel','error','-i','/tmp/work/track0/nostalogic.mp4','-ac','2','-ar','44100','-f','f32le','/tmp/work/track_44k.f32'],check=True)
x=np.fromfile('/tmp/work/track_44k.f32',dtype=np.float32).reshape(-1,2).T.copy()
print('audio',x.shape,flush=True)
torch.set_num_threads(2)
model=get_model('htdemucs'); model.eval()
ref=x.mean(0); w=torch.from_numpy((x-ref.mean())/ (ref.std()+1e-8)).float()[None]
t=time.time()
with torch.no_grad(): s=apply_model(model,w,device='cpu',split=True,overlap=0.1,shifts=0,progress=False,num_workers=0)
print('sep done',time.time()-t,flush=True)
src=model.sources; print(src)
v=s[0,src.index('vocals')].numpy()*(ref.std()+1e-8)
np.save('/tmp/work/vocals_44k.npy',v.astype(np.float16))
print('saved',flush=True)
