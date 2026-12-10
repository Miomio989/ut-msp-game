"""Shiny Moon geometry library: mesh builder, arched walls via slicing, tubes, bent leaf cards, towers."""
import numpy as np
from worldlib import *
ssm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def unit(v): v=np.asarray(v,float); return v/max(np.linalg.norm(v),1e-9)
class MB:
    """mesh accumulator with auto normals + triplanar uv"""
    def __init__(s,uvs=4.0): s.V=[];s.N=[];s.UV=[];s.T=[];s.C=[];s.n=0;s.uvs=uvs
    def _uv(s,P,n,uvs):
        a=np.abs(n)
        if a[1]>=a[0] and a[1]>=a[2]: return np.stack([P[:,0],P[:,2]],1)/uvs
        if a[0]>=a[2]: return np.stack([P[:,2],P[:,1]],1)/uvs
        return np.stack([P[:,0],P[:,1]],1)/uvs
    def quad(s,a,b,c,d,col=None,uvs=None,n=None,uv=None):
        P=np.array([a,b,c,d],float); nn=np.cross(P[1]-P[0],P[2]-P[0])+np.cross(P[2]-P[0],P[3]-P[0]); l=np.linalg.norm(nn)
        if l<1e-10: return
        nn/=l; 
        if n is not None: nn=np.asarray(n,float)
        s.V.append(P); s.N.append(np.tile(nn,(4,1))); s.UV.append(uv if uv is not None else s._uv(P,nn,uvs or s.uvs))
        s.C.append(np.tile(col if col is not None else (1,1,1,1),(4,1)).astype(float) if np.size(col)!=16 else col)
        s.T.append(np.array([[0,1,2],[0,2,3]])+s.n); s.n+=4
    def mesh(s,V,N,UV,T,col=None):
        V=np.asarray(V,float); s.V.append(V); s.N.append(np.asarray(N,float)); s.UV.append(np.asarray(UV,float)); s.T.append(np.asarray(T)+s.n)
        c=np.ones((len(V),4)) if col is None else np.asarray(col,float)
        if c.ndim==1: c=np.tile(c,(len(V),1))
        if c.shape[1]==3: c=np.concatenate([c,np.ones((len(V),1))],1)
        s.C.append(c); s.n+=len(V)
    def get(s):
        if not s.V: return None
        return np.concatenate(s.V),np.concatenate(s.N),np.concatenate(s.UV),np.concatenate(s.T),np.concatenate(s.C)
def emit(W,mb,mat,name=''):
    g=mb.get() if isinstance(mb,MB) else mb
    if g is None or len(g[3])==0: return None
    V,N,UV,T,C=g; return W.add(V,N,UV,T,mat,col=C,name=name)

def place(mesh,origin=(0,0,0),yaw=0.0,scale=1.0):
    V,N,UV,T=mesh[:4]; R=rot_y(yaw); return (V*scale)@R.T+np.array(origin),N@R.T,UV,T

def wall(x0,x1,y0,y1,thick,openings=(),uvs=4.0,step=1.0,col=None,faces=True):
    """wall in local frame: x along, y up, z thickness centred; front face toward -z.  y1 may be callable(x).
    openings: dicts cx,hw,ys (sill),yp (spring),rise,pw (power)."""
    top=y1 if callable(y1) else (lambda x:y1+0*x)
    xs=set(np.arange(x0,x1,step).tolist()+[x1])
    for o in openings:
        for k in range(0,17): xs.add(o['cx']-o['hw']+2*o['hw']*k/16)
    xs=sorted(x for x in xs if x0-1e-9<=x<=x1+1e-9); mb=MB(uvs); h=thick/2
    def otop(o,x):
        u=min(abs(x-o['cx'])/o['hw'],1.0); p=o.get('pw',2.0)
        return o['yp']+o['rise']*(max(0.0,1-u**p))**(1.0/p*1.1 if o.get('pointed',True) else 1.0/p)
    for xa,xb in zip(xs[:-1],xs[1:]):
        xm=(xa+xb)/2; op=None
        for o in openings:
            if abs(xm-o['cx'])<o['hw']: op=o
        ta,tb=top(xa),top(xb)
        if op is None: segs=[(y0,y0,ta,tb)]
        else:
            ca,cb=otop(op,xa),otop(op,xb); ys=op['ys']
            segs=[(y0,y0,ys,ys)] if ys>y0 else []
            segs.append((max(ca,cb) if False else ca,cb,ta,tb))
            # ceiling soffit and sill
            mb.quad((xa,ca,-h),(xb,cb,-h),(xb,cb,h),(xa,ca,h),col=col)
            if ys>y0: mb.quad((xa,ys,-h),(xb,ys,-h),(xb,ys,h),(xa,ys,h),col=col)
        for (la,lb,ua,ub) in segs:
            if ua-la<1e-6 and ub-lb<1e-6: continue
            mb.quad((xa,la,-h),(xb,lb,-h),(xb,ub,-h),(xa,ua,-h),col=col); mb.quad((xa,la,h),(xb,lb,h),(xb,ub,h),(xa,ua,h),col=col)
        if op is None: mb.quad((xa,ta,-h),(xb,tb,-h),(xb,tb,h),(xa,ta,h),col=col)
    for o in openings:  # jambs
        for sg in (-1,1):
            x=o['cx']+sg*o['hw']; mb.quad((x,o['ys'],-h),(x,o['yp'],-h),(x,o['yp'],h),(x,o['ys'],h),col=col)
    mb.quad((x0,y0,-h),(x0,top(x0),-h),(x0,top(x0),h),(x0,y0,h),col=col); mb.quad((x1,y0,-h),(x1,top(x1),-h),(x1,top(x1),h),(x1,y0,h),col=col)
    return mb
def mb_place(mb,origin,yaw,scale=1.0):
    g=mb.get(); V,N,UV,T,C=g; R=rot_y(yaw); out=MB(mb.uvs); 
    # uvs in world metres must be recomputed after placement -> rebuild triplanar
    V2=(V*scale)@R.T+np.array(origin); N2=N@R.T; UV2=np.zeros_like(UV)
    for k in range(0,len(V2),4):
        UV2[k:k+4]=mb._uv(V2[k:k+4],N2[k],mb.uvs)
    out.V=[V2];out.N=[N2];out.UV=[UV2];out.T=[T];out.C=[C];out.n=len(V2); return out

def tube(path,radii,sides=8,uvs=2.0,col=None):
    path=np.asarray(path,float); n=len(path); V=[];N=[];UV=[];T=[]
    tang=np.gradient(path,axis=0); tang/=np.linalg.norm(tang,axis=1,keepdims=True)+1e-12; arc=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))])
    ref=np.array([0,0,1.0]); 
    for i in range(n):
        t=tang[i]; r0=np.cross(t,ref); 
        if np.linalg.norm(r0)<1e-3: r0=np.cross(t,[1,0,0])
        r0/=np.linalg.norm(r0); r1=np.cross(t,r0); ref=r1
        for j in range(sides+1):
            a=2*np.pi*j/sides; d=np.cos(a)*r0+np.sin(a)*r1; V.append(path[i]+d*radii[i]); N.append(d); UV.append((j/sides*2*np.pi*radii[0]/uvs*1.0,arc[i]/uvs))
    for i in range(n-1):
        for j in range(sides):
            a=i*(sides+1)+j; b=a+sides+1; T+=[(a,b,a+1),(b,b+1,a+1)]
    return np.array(V),np.array(N),np.array(UV),np.array(T)

def bez(p0,p1,p2,p3,n=10):
    t=np.linspace(0,1,n)[:,None]; return (1-t)**3*p0+3*(1-t)**2*t*p1+3*(1-t)*t**2*p2+t**3*p3

def leaf_cards(center,radius,n,rng,size=(1.6,2.6),bend=0.35,flat=0.7,tint=None):
    """clusters of bent alpha cards with spherical (crown) normals; returns V,N,UV,T,C"""
    V=[];N=[];UV=[];T=[];C=[]; k0=0; center=np.asarray(center,float)
    for i in range(n):
        d=rng.normal(size=3); d[1]*=flat; d/=np.linalg.norm(d)+1e-9; p=center+d*radius*rng.uniform(0.25,1.0)**0.6
        sz=rng.uniform(*size); nrm=unit(d+rng.normal(size=3)*0.6); u=unit(np.cross(nrm,[0,1,0])+rng.normal(size=3)*0.1); v=np.cross(nrm,u)
        rot=rng.uniform(0,6.28); u2=u*np.cos(rot)+v*np.sin(rot); v2=-u*np.sin(rot)+v*np.cos(rot)
        for iy in range(3):
            for ix in range(3):
                a=(ix/2-0.5)*sz; b=(iy/2-0.5)*sz; bz=bend*sz*(a/sz)**2*2
                P=p+u2*a+v2*b+nrm*bz; V.append(P); nn=unit((P-center)*1.0+nrm*0.35); N.append(nn); UV.append((ix/2,1-iy/2))
                c=1.0-0.35*(1-(P[1]-center[1]+radius)/(2*radius+1e-6)).clip(0,1)*0.8 ; col=rng.uniform(0.85,1.1)*c
                C.append((col*(tint[0] if tint else 1),col*(tint[1] if tint else 1),col*(tint[2] if tint else 1),1))
        for iy in range(2):
            for ix in range(2):
                a=k0+iy*3+ix; T+=[(a,a+1,a+3),(a+1,a+4,a+3)]
        k0+=9
    return np.array(V),np.array(N),np.array(UV),np.array(T),np.array(C)

def revolve_tower(r,h,segs,prof,uvs=6.0):
    """prof: list of (radius_factor,y_frac) -> lathe scaled"""
    P=[(r*a,h*b) for a,b in prof]; return lathe(P,segs,uvs=uvs)
