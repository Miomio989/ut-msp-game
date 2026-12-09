import subprocess, numpy as np, sys
from PIL import Image
ts=[float(x) for x in sys.argv[2:]]; ss_=sys.argv[1]; W,H=640,360
ims=[]
for t in ts:
    f=int(round(t*24)); r=subprocess.run(['./render','out/world.bin','out/tex.bin','out/frames.bin','out/idx.bin',str(f),str(f+1),str(W),str(H),ss_],capture_output=True)
    ims.append(np.frombuffer(r.stdout,np.uint8).reshape(H,W,3))
cols=3; rows=(len(ims)+cols-1)//cols
sheet=np.zeros((rows*H,cols*W,3),np.uint8)
for i,im in enumerate(ims): sheet[(i//cols)*H:(i//cols+1)*H,(i%cols)*W:(i%cols+1)*W]=im
Image.fromarray(sheet).save('/app/.scratch/sheet.jpg',quality=88)
