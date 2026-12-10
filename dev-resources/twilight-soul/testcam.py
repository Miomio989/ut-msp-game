import numpy as np, subprocess, sys, json, struct
from PIL import Image
from hdrlib import make_hdr
import scene_a as A
# usage: testcam.py out.jpg "cx,cy,cz,tx,ty,tz,fov,el,skyblend" ...
specs=[[float(v) for v in a.split(',')] for a in sys.argv[2:]]
nslots=int(json.load(open('/tmp/work/out/nslots.json'))['n']) if False else None
import pickle; S=pickle.load(open('/tmp/work/out/info.pkl','rb')); ns=S['nslots']
ident=np.tile(np.array([1,0,0,0,0,1,0,0,0,0,1,0],np.float32),(ns,1))
W_,H_=640,360; ims=[]
with open('/tmp/work/out/tframes.bin','wb') as f:
    offs=[];pos=0
    for sp in specs:
        cx,cy,cz,tx,ty,tz,fov,el,sb=sp[:9]; hot=sp[9] if len(sp)>9 else 0
        h=make_hdr((cx,cy,cz),(tx,ty,tz),fov,sun_el=np.radians(el),skyb=sb if sb<=1 else 1,skyA=S['sky'][0] if sb<=1 else S['sky'][1],skyB=S['sky'][1] if sb<=1 else S['sky'][2],shc=(cx+(tx-cx)*0.3,cy,cz+(tz-cz)*0.3),shr=60.0,shaft=hot,t=0.0,fog=0.0016)
        d=h.tobytes()+ident.tobytes(); offs.append(pos); f.write(d); pos+=len(d)
np.array(offs,np.uint64).tofile('/tmp/work/out/tidx.bin')
for i in range(len(specs)):
    r=subprocess.run(['./render','out/world.bin','out/tex.bin','out/tframes.bin','out/tidx.bin',str(i),str(i+1),str(W_),str(H_),'1.0'],capture_output=True)
    if r.returncode: print(r.stderr.decode()[-500:])
    else: ims.append(np.frombuffer(r.stdout,np.uint8).reshape(H_,W_,3))
cols=2; rows=(len(ims)+1)//2; sh=np.zeros((rows*H_,cols*W_,3),np.uint8)
for i,im in enumerate(ims): sh[(i//cols)*H_:(i//cols+1)*H_,(i%cols)*W_:(i%cols+1)*W_]=im
Image.fromarray(sh).save(sys.argv[1],quality=88); print('rendered',len(ims))
