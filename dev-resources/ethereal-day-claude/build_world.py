import numpy as np, pickle, sys, time
from worldlib import *
from char import load_character
import scene
t0=time.time()
W=World(); info=scene.build_scene(W)
for o in W.objs:   # mirror scene in Z so the palace lies at +Z (character native facing)
    if o['skin'] is None:
        o['V']=o['V'].copy(); o['V'][:,2]*=-1; o['N']=o['N'].copy(); o['N'][:,2]*=-1; o['T']=o['T'][:,[0,2,1]]
info['palace'][2]*=-1; info['trees']=[dict(pos=(t['pos'][0],t['pos'][1],-t['pos'][2]),spread=t['spread']) for t in info['trees']]
info['stages']=[(a,b_,-c_) for a,b_,c_ in info['stages']]
sk,objs=load_character(W)
st=W.write('/tmp/work/out',info['nslots'])
pickle.dump(dict(info=info),open('/tmp/work/out/info.pkl','wb'))
print(st,'nslots',info['nslots'],'towers',info['n_towers'],'time %.1fs'%(time.time()-t0))
