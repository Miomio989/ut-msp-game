"""Build world.bin + meta.pkl (character, props, lights) for the director."""
import pickle, sys, time, numpy as np
from core import *
import world, charprep, props
t0 = time.time(); sc = Scene(); M = world.build(sc); ch = charprep.build_character(sc); P = props.build_props(sc, M)
sc.pack('/tmp/work/build/world.bin')
meta = dict(ch=ch, props=P, nbones=sc.nbones, nobj=len(sc.dyn), lights=np.array(world.LIGHTS, float), flames=np.array(world.FLAMES, float), lamps=np.array(world.LAMPS, float))
pickle.dump(meta, open('/tmp/work/build/meta.pkl', 'wb')); print('built in %.0fs' % (time.time() - t0), 'bones', sc.nbones, 'objs', len(sc.dyn), 'lights', len(world.LIGHTS), 'flames', len(world.FLAMES))
