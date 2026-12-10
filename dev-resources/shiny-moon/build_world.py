import numpy as np, pickle, sys, time
from worldlib import *
from char import load_character
import scene2
t0=time.time(); W=World(); S=scene2.build_scene(W); sk,objs=load_character(W)
for o in W.objs:
    if o['skin'] is not None and len(o['V'])>0: pass
st=W.write('/tmp/work/out',S['nslots']); S.pop('T',None); pickle.dump(S,open('/tmp/work/out/info.pkl','wb'))
print(st,'nslots',S['nslots'],'time %.1fs'%(time.time()-t0))
