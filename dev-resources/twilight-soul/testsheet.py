import numpy as np, subprocess, sys, time
from PIL import Image
n=int(sys.argv[2]); W_,H_=int(sys.argv[3]) if len(sys.argv)>3 else 640,int(sys.argv[4]) if len(sys.argv)>4 else 360
ss_=sys.argv[5] if len(sys.argv)>5 else '1.0'; ims=[]; t0=time.time()
for k in range(n):
    r=subprocess.run(['./render','out/world.bin','out/tex.bin','out/frames_t.bin','out/idx_t.bin',str(k),str(k+1),str(W_),str(H_),ss_],capture_output=True)
    if r.returncode: print(k,r.stderr.decode()[-300:]); ims.append(np.zeros((H_,W_,3),np.uint8))
    else: ims.append(np.frombuffer(r.stdout,np.uint8).reshape(H_,W_,3))
print('render time per frame %.2fs'%((time.time()-t0)/n))
cols=3; rows=(n+cols-1)//cols; sh=np.zeros((rows*H_,cols*W_,3),np.uint8)
for i,im in enumerate(ims): sh[(i//cols)*H_:(i//cols+1)*H_,(i%cols)*W_:(i%cols+1)*W_]=im
Image.fromarray(sh).save(sys.argv[1],quality=86)
