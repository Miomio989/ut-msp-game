import sys, json, numpy as np, os, re
sys.path.insert(0,'/tmp/work')
from xps_parse import parse
from PIL import Image
bones,meshes=parse('/tmp/work/meiko/meiko.mesh.ascii')
out=[];blob=bytearray();texset=set()
def add(arr):
    global blob
    while len(blob)%4: blob+=b'\0'
    off=len(blob); blob+=arr.tobytes(); return off
hidden=0
for k,m in enumerate(meshes):
    nm=m['name']
    if re.match(r'^\d+_-',nm): hidden+=1; continue
    if len(m['P'])==0 or len(m['F'])==0: continue
    N=m['N'].copy(); l=np.linalg.norm(N,axis=1,keepdims=True); l[l<1e-8]=1; N/=l
    # sanitize bone weights
    BW=m['BW'].copy(); s=BW.sum(1,keepdims=True); s[s<1e-8]=1; BW/=s
    m_=re.match(r'^(\d+)_(.*?)_([\d.]+)_(\d+)_(\d+)',nm)
    group=int(nm.split('_')[0]); 
    spec=float(m_.group(3)) if m_ else 0.5
    for t in m['tex']: texset.add(t)
    out.append(dict(name=nm,group=group,spec=spec,tex=m['tex'],nv=len(m['P']),nf=len(m['F']),
        pos=add(m['P'].astype(np.float32)),nrm=add(N.astype(np.float32)),uv=add(m['UV'].astype(np.float32)),
        bi=add(m['BI'].astype(np.uint16)),bw=add(BW.astype(np.float32)),idx=add(m['F'].astype(np.uint32))))
json.dump(dict(bones=[dict(n=b[0],p=b[1],pos=b[2]) for b in bones],meshes=out),open('render/assets/model.json','w'))
open('render/assets/model.bin','wb').write(blob)
print('visible',len(out),'hidden',hidden,'bin MB',len(blob)/1e6)
mx=0
for t in sorted(texset):
    p='/tmp/work/meiko/'+t
    if not os.path.exists(p): print('MISSING',t); continue
    im=Image.open(p); w,h=im.size; mx=max(mx,w)
    if max(w,h)>2048: im=im.resize((w*2048//max(w,h),h*2048//max(w,h)),Image.LANCZOS)
    im.save('render/assets/tex/'+t,optimize=True)
print(len(texset),'textures; max width',mx)
