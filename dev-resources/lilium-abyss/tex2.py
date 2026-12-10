"""Shiny Moon - supplementary painterly texture suite: 3 sunset-progression sky panoramas (dusk/golden/crimson) with moon, grass, water, wood, linen, slate, rock, title card."""
import numpy as np, os
from scipy.ndimage import zoom, gaussian_filter, map_coordinates
from PIL import Image, ImageDraw, ImageFont, ImageFilter
D='/tmp/work/textures/'; os.makedirs(D,exist_ok=True)
def fbm(h,w,cy,cx,octs=6,seed=0,pers=0.52,ax=1.0):
    rng=np.random.default_rng(seed); out=np.zeros((h,w),np.float32); amp=1.0; tot=0
    for o in range(octs):
        gy=max(2,int(cy*2**o)); gx=max(2,int(cx*2**o*ax)); g=rng.random((gy,gx)).astype(np.float32)
        z=zoom(g,(h/gy,w/gx),order=3,mode='grid-wrap',grid_mode=True)[:h,:w]; out+=z*amp; tot+=amp; amp*=pers
    out/=tot; return (out-out.min())/(out.max()-out.min()+1e-9)
def sm(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def mix(a,b,t): return (a*(1-t[...,None])+b*t[...,None]).astype(np.float32)
def save(name,arr): Image.fromarray(np.clip(arr*255+0.5,0,255).astype(np.uint8)).save(D+name)
def nrm(hgt,k=3.0):
    gx=np.roll(hgt,-1,1)-np.roll(hgt,1,1); gy=np.roll(hgt,-1,0)-np.roll(hgt,1,0)
    n=np.stack([-gx*k*8,-gy*k*8,np.ones_like(hgt)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True); return n*0.5+0.5

# ------------------------------------------------------------------ SKIES
H,W=2048,4096
v=(np.arange(H)+0.5)/H; u=(np.arange(W)+0.5)/W; U,V=np.meshgrid(u.astype(np.float32),v.astype(np.float32))
E=(0.5-V)*np.pi; PH=(U-0.25)*2*np.pi     # sun azimuth at u=0.25
dens=0.55*fbm(H,W,3,5,7,seed=5,ax=1.0)+0.45*fbm(H,W,2,4,6,seed=9,ax=1.6)   # horizontally stretched massive cloud banks
cirrus=fbm(H,W,2,14,6,seed=21,ax=1.0)
slope=(dens-np.roll(dens,10,axis=0)).astype(np.float32)
cr=fbm(H,W,40,80,5,seed=33); maria=sm(0.35,0.7,fbm(H,W,6,12,4,seed=8)); surf=(0.93-0.16*maria-0.10*sm(0.6,0.9,cr)+0.05*(cr-0.5)).astype(np.float32); del cr,maria
rs=np.random.default_rng(3); STAR=np.zeros((H,W),np.float32); n=2600; yy_=(np.arccos(rs.uniform(-0.2,1,n))/np.pi*H).astype(int).clip(0,H-1); xx_=rs.integers(0,W,n); STAR[yy_,xx_]=rs.uniform(0.4,1,n); STAR=gaussian_filter(STAR,0.9)*14
def sky(name,el_sun,zen,mid,hor,shadow,lit,cover,glow,stars,moon_k):
    es=np.float32(np.radians(el_sun)); out=np.zeros((H,W,3),np.uint8); CH=128
    zen,mid,hor,shadow,lit=[np.asarray(c,np.float32) for c in (zen,mid,hor,shadow,lit)]
    for r0 in range(0,H,CH):
        sl=slice(r0,r0+CH); h=min(CH,H-r0); E_=E[sl].astype(np.float32); PH_=PH[sl].astype(np.float32); dn_=dens[sl]
        cosd=np.sin(E_)*np.sin(es)+np.cos(E_)*np.cos(es)*np.cos(PH_); d=np.arccos(np.clip(cosd,-1,1))
        t=np.clip(E_/(np.pi/2),0,1)**0.55
        base=mix(np.broadcast_to(hor,(h,W,3)),np.broadcast_to(mid,(h,W,3)),sm(0,0.25,t)); base=mix(base,np.broadcast_to(zen,(h,W,3)),sm(0.2,0.9,t))
        below=np.clip(-E_/(np.pi/2),0,1); base=mix(base,np.broadcast_to(hor*0.35,(h,W,3)),sm(0,0.08,below))
        g1=np.exp(-(d/0.18)**2)*glow; g2=np.exp(-(d/0.55)**2)*glow*0.55; base=base+g1[...,None]*lit*0.9+g2[...,None]*lit*0.45
        band=sm(-0.04,0.05,E_)*(1-sm(0.9,1.45,E_)*0.55)
        dn=sm(cover,cover+0.30,dn_)*band; dn=np.clip(dn+0.22*sm(0.55,0.8,cirrus[sl])*sm(0.3,0.8,E_)*0.6,0,1)
        lightamt=np.clip(0.55+slope[sl]*5.0+np.exp(-(d/0.9)**2)*0.5,0,1)*(0.4+0.6*np.exp(-(d/1.8)**2))+np.exp(-(d/0.35)**2)*0.5
        edge=np.clip(dn*(1-dn)*4,0,1)
        ccol=mix(np.broadcast_to(shadow,(h,W,3)),np.broadcast_to(lit,(h,W,3)),np.clip(lightamt,0,1))
        ccol=ccol+(edge*np.exp(-(d/0.8)**2))[...,None]*lit*0.6
        img=base*(1-dn[...,None]*0.93)+ccol*dn[...,None]*0.93
        if stars>0: img=img+(STAR[sl]*stars*(1-dn)*sm(0.1,0.5,E_))[...,None]*np.array([0.9,0.92,1.0],np.float32)
        me=np.float32(np.radians(46)); mcos=np.sin(E_)*np.sin(me)+np.cos(E_)*np.cos(me)*np.cos(PH_-(np.pi-0.45)); md=np.arccos(np.clip(mcos,-1,1)); R=np.float32(np.radians(3.6))
        disc=1-sm(R*0.985,R*1.01,md); halo=np.exp(-(md/(R*3.2))**2)*0.55+np.exp(-(md/(R*9))**2)*0.25
        limb=1-0.28*(md/R)**3; mooncol=np.array([1.0,0.97,0.88],np.float32)*(surf[sl]*limb)[...,None]
        img=img+halo[...,None]*np.array([0.55,0.62,0.85],np.float32)*moon_k*(1-dn[...,None]*0.7)
        k=disc[...,None]*(1-0.45*dn[...,None]); img=img*(1-k)+mooncol*k
        out[sl]=(np.clip(img,0,1)*255+0.5).astype(np.uint8)
    Image.fromarray(out).save(D+name)
sky('sky_dusk.png',24,[.10,.12,.28],[.30,.30,.50],[.78,.63,.58],[.13,.14,.24],[.95,.78,.66],0.10,0.9,0.2,0.7)
sky('sky_gold.png',11,[.07,.08,.24],[.30,.22,.40],[1.0,.58,.26],[.27,.16,.28],[1.0,.66,.30],0.13,1.2,0.5,0.85)
sky('sky_crimson.png',1.5,[.03,.025,.12],[.25,.09,.26],[1.0,.26,.10],[.16,.05,.16],[1.0,.34,.16],0.15,1.4,1.0,1.0)
print('skies done')
# ------------------------------------------------------------------ SURFACES (tileable 512)
S=512
def vein(seed,c): return 1-np.abs(2*fbm(S,S,c,c,4,seed=seed)-1)
# grass
f1=fbm(S,S,4,4,5,seed=1); f2=fbm(S,S,64,3,3,seed=2,ax=0.08); blades=fbm(S,S,90,90,2,seed=3)
g=np.stack([0.07+0.11*f1+0.06*blades,0.13+0.20*f1+0.10*blades+0.05*f2,0.05+0.07*f1],-1); g=g*(0.8+0.4*f2[...,None]); save('grass_diff.png',g)
# water
hy=fbm(S,S,6,6,5,seed=11); ripple=0.5+0.5*np.sin((hy*14+np.arange(S)[None,:]/S*2*np.pi*3)*1.0); wh=0.6*ripple+0.4*fbm(S,S,16,16,4,seed=12)
wc=np.stack([0.025+0.05*wh,0.075+0.10*wh,0.10+0.12*wh],-1); save('water_diff.png',wc); save('water_norm.png',nrm(wh,1.4))
# wood planks
pl=np.zeros((S,S),np.float32); pid=(np.arange(S)//(S//4))[None,:].repeat(S,0); grain=fbm(S,S,2,40,5,seed=14,ax=0.2)
pr=np.random.default_rng(15).random(4); wcol=np.stack([0.20+0.14*grain,0.11+0.08*grain,0.06+0.04*grain],-1)*(0.75+0.5*pr[pid])[...,None]
seam=((np.arange(S)%(S//4))<3)[None,:].repeat(S,0); wcol[seam]*=0.35; save('wood_diff.png',wcol); save('wood_norm.png',nrm(grain-seam*0.3,2.0))
# linen with crimson runner & gold trim
x=np.arange(S)[None,:].repeat(S,0)/S; weave=0.5+0.5*np.sin(np.arange(S)*1.9)[None,:]*np.sin(np.arange(S)*1.9)[:,None]; ln=fbm(S,S,10,10,3,seed=17)
cream=np.stack([0.84,0.80,0.72],-1)[None,None,:]*(0.88+0.08*weave[...,None]+0.08*ln[...,None]); runner=np.stack([0.38,0.04,0.09],-1)[None,None,:]*(0.85+0.3*ln[...,None])
dam=0.5+0.5*np.sin(x*2*np.pi*14)*np.sin(np.arange(S)[:,None]/S*2*np.pi*14); runner=runner*(0.8+0.35*dam[...,None])
inr=sm(0.32,0.33,x)*(1-sm(0.67,0.68,x)); lin=cream*(1-inr[...,None])+runner*inr[...,None]
trim=(np.abs(x-0.32)<0.006)|(np.abs(x-0.68)<0.006)|(np.abs(x-0.305)<0.0025)|(np.abs(x-0.695)<0.0025); lin=np.where(trim[...,None],np.array([0.82,0.62,0.22]),lin); save('linen_diff.png',lin)
# slate roof scales
yy,xx=np.mgrid[0:S,0:S]; rows=16; ry=yy/(S/rows); rid=np.floor(ry); fy=ry-rid; cx=(xx/(S/rows)+0.5*(rid%2)); fx=cx-np.floor(cx)
shape=np.clip(1-np.maximum(np.abs(fx-0.5)*2,0)**3-(fy**2)*0.0,0,1); edge=np.clip((fy-0.82)*6,0,1)
sh=fbm(S,S,8,8,4,seed=19); sc=np.stack([0.10+0.10*sh,0.12+0.11*sh,0.19+0.14*sh],-1)*(1-0.55*(fy[...,None]**3))*(1+0.9*edge[...,None]*0.4); sc*=np.where((np.abs(fx-0.5)>0.47)[...,None],0.4,1.0); save('slate_diff.png',sc)
# rock
st=fbm(S,S,12,2,5,seed=23,ax=0.1); rk=fbm(S,S,8,8,6,seed=24); rc=np.stack([0.17+0.2*rk,0.15+0.17*rk,0.14+0.13*rk],-1)*(0.7+0.5*st[...,None]); save('rock_diff.png',rc); save('rock_norm.png',nrm(rk*0.7+st*0.3,3))
# ------------------------------------------------------------------ TITLE CARD
TW,TH=1280,720; card=Image.new('RGBA',(TW,TH),(0,0,0,0))
def font(sz):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf','/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf']:
        if os.path.exists(p): return ImageFont.truetype(p,sz)
    return ImageFont.load_default(size=sz)
f=font(112); text='SHINY MOON'; sp=14
ws=[f.getlength(c) for c in text]; tot=sum(ws)+sp*(len(text)-1); x0=(TW-tot)/2; y0=TH/2-95
mask=Image.new('L',(TW,TH),0); md=ImageDraw.Draw(mask); xx_=x0
for c,wc_ in zip(text,ws): md.text((xx_,y0),c,font=f,fill=255); xx_+=wc_+sp
m=np.array(mask).astype(np.float32)/255
grad=np.zeros((TH,TW,3),np.float32); tv=np.clip((np.arange(TH)-y0)/150,0,1)[:,None]
grad[...,0]=1.0*(1-tv)+0.80*tv; grad[...,1]=0.93*(1-tv)+0.55*tv; grad[...,2]=0.72*(1-tv)+0.22*tv
glow=gaussian_filter(m,14)*1.6; glow2=gaussian_filter(m,40)*1.2
rgb=grad*m[...,None]+np.array([1.0,0.62,0.3])*(glow[...,None]*0.5+glow2[...,None]*0.35)
a=np.clip(m+glow*0.5+glow2*0.35,0,1)
# crescent emblem above
em=Image.new('L',(TW,TH),0); ed=ImageDraw.Draw(em); cxm,cym,rm=TW//2,y0-62,34; ed.ellipse([cxm-rm,cym-rm,cxm+rm,cym+rm],fill=255); ed.ellipse([cxm-rm+16,cym-rm-6,cxm+rm+16,cym+rm-6],fill=0)
e=np.array(em).astype(np.float32)/255; eg=gaussian_filter(e,10)
rgb+= e[...,None]*np.array([1.0,0.95,0.8])+eg[...,None]*np.array([1.0,0.75,0.45])*0.6; a=np.clip(a+e+eg*0.5,0,1)
# thin gold rule + subtitle
rl=np.zeros((TH,TW),np.float32); rl[int(y0+175):int(y0+177),int(TW/2-300):int(TW/2+300)]=1; rl=rl*np.clip(1-np.abs(np.linspace(-1,1,TW))[None,:]**2,0,1)[0:1]; rgb+=rl[...,None]*np.array([1,0.8,0.45]); a=np.clip(a+rl,0,1)
fs=font(26); sub='Ultimate Idol : Mega Star Pro   -   MBSE'; sm_=Image.new('L',(TW,TH),0); sd=ImageDraw.Draw(sm_); swd=sum(fs.getlength(c)+5 for c in sub); xs=(TW-swd)/2
for c in sub: sd.text((xs,y0+195),c,font=fs,fill=200); xs+=fs.getlength(c)+5
s_=np.array(sm_).astype(np.float32)/255; rgb+=s_[...,None]*np.array([1.0,0.88,0.7]); a=np.clip(a+s_,0,1)
out=np.concatenate([np.clip(rgb,0,1),a[...,None]],-1); Image.fromarray((out*255).astype(np.uint8),'RGBA').save(D+'title_shiny_moon.png')
print('tex2 done')
