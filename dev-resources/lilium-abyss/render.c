// MBSE "Ethereal Day" offline renderer — tiled visibility-buffer software rasteriser (OpenMP)
// skinned meshes, mip-mapped PBR-ish shading, sun shadow map (PCF), sky panorama, fog, sprites,
// depth of field, bloom, filmic grade.  Usage: render world.bin tex.bin frames.bin idx.bin f0 f1 OW OH SS > raw_rgb24
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>

#define TS 64
#define MAXMIP 14
#define NEAR 0.08f
#define MIN(a,b) ((a)<(b)?(a):(b))
#define MAX(a,b) ((a)>(b)?(a):(b))
static inline float clampf(float x,float a,float b){return x<a?a:(x>b?b:x);}
static inline float lerpf(float a,float b,float t){return a+(b-a)*t;}
static inline float sat(float x){return clampf(x,0,1);}
static inline float smooth(float a,float b,float x){float t=sat((x-a)/(b-a));return t*t*(3-2*t);}

typedef struct{int w,h,nm;uint8_t*m[MAXMIP];int mw[MAXMIP],mh[MAXMIP];}Tex;
static Tex*texs;static int ntex;static float lin_lut[256];

#pragma pack(push,1)
typedef struct{float p[3],n[3],uv[2];uint8_t c[4];uint16_t bi[4];float bw[4];}VIn;
typedef struct{int32_t a,b,c,mat;}TIn;
typedef struct{int32_t tri0,ntri,vert0,nvert;float c[3],r;int32_t flags,pad;}OIn;
#pragma pack(pop)
typedef struct{float p[3],n[3],uv[2],c[4];}VW;
typedef struct{float x,y,z;}VC;
typedef struct{float sx,sy,iw,vz;}SV;
typedef struct{int32_t a,b,c,mat;}Tri;

enum{M_T0=0,M_T1,M_T2,M_T3,M_BR,M_BG,M_BB,M_BA,M_ER,M_EG,M_EB,M_SPEC,M_GLOSS,M_RIM,M_REFL,M_FLAGS,M_WRAP,M_EMTEX,M_AREF,M_SSS,M_FOG,M_NMS,M_T1MODE,M_TOON,M_SU,M_SV,M_DET,M_DETA,M_N=32};
enum{F_ATEST=1,F_BLEND=2,F_DOUBLE=4,F_NOCAST=8,F_NORECV=16,F_ADD=32,F_UNLIT=64};
static float (*mats)[M_N];static int nmats;
static VIn*vin;static VW*vw;static VC*vc;static SV*sv;static int nverts,vcap;
static TIn*tin;static Tri*tris;static uint8_t*tvalid;static int ntris,tcap;
static OIn*objs;static int nobjs,skin_v0,nbones,sky_tex;
static int extra_v,extra_t;static float*gNbuf;static int det_tex=-1;

static void die(const char*m){fprintf(stderr,"%s\n",m);exit(1);}
static void*xmalloc(size_t n){void*p=malloc(n);if(!p){fprintf(stderr,"oom %zu\n",n);exit(1);}return p;}

static void load_tex(const char*path){
  FILE*f=fopen(path,"rb");if(!f)die("tex.bin");int32_t n;if(fread(&n,4,1,f)!=1)die("tex hdr");ntex=n;texs=calloc(n,sizeof(Tex));
  for(int i=0;i<n;i++){int32_t w,h;if(fread(&w,4,1,f)!=1||fread(&h,4,1,f)!=1)die("tex dim");Tex*t=&texs[i];t->w=w;t->h=h;
    t->m[0]=xmalloc((size_t)w*h*4);if(fread(t->m[0],1,(size_t)w*h*4,f)!=(size_t)w*h*4)die("tex data");t->mw[0]=w;t->mh[0]=h;int l=0;
    while((t->mw[l]>1||t->mh[l]>1)&&l<MAXMIP-1){int pw=t->mw[l],ph=t->mh[l],nw=MAX(1,pw/2),nh=MAX(1,ph/2);
      uint8_t*s=t->m[l],*d=xmalloc((size_t)nw*nh*4);
      for(int y=0;y<nh;y++)for(int x=0;x<nw;x++){int x0=MIN(2*x,pw-1),x1=MIN(2*x+1,pw-1),y0=MIN(2*y,ph-1),y1=MIN(2*y+1,ph-1);
        for(int c=0;c<4;c++)d[(y*nw+x)*4+c]=(s[(y0*pw+x0)*4+c]+s[(y0*pw+x1)*4+c]+s[(y1*pw+x0)*4+c]+s[(y1*pw+x1)*4+c]+2)>>2;}
      l++;t->m[l]=d;t->mw[l]=nw;t->mh[l]=nh;}
    t->nm=l+1;}
  fclose(f);
  for(int i=0;i<256;i++){float c=i/255.f;lin_lut[i]=c<=0.04045f?c/12.92f:powf((c+0.055f)/1.055f,2.4f);}
}
static inline void fetch(const Tex*t,int l,float u,float v,int srgb,float*o){
  int w=t->mw[l],h=t->mh[l];float x=u*w-0.5f,y=v*h-0.5f;int x0=(int)floorf(x),y0=(int)floorf(y);float fx=x-x0,fy=y-y0;
  int x1=x0+1,y1=y0+1;x0=((x0%w)+w)%w;x1=((x1%w)+w)%w;y0=((y0%h)+h)%h;y1=((y1%h)+h)%h;
  const uint8_t*a=t->m[l]+(y0*w+x0)*4,*b=t->m[l]+(y0*w+x1)*4,*c=t->m[l]+(y1*w+x0)*4,*d=t->m[l]+(y1*w+x1)*4;
  float w00=(1-fx)*(1-fy),w10=fx*(1-fy),w01=(1-fx)*fy,w11=fx*fy;
  if(srgb){for(int k=0;k<3;k++)o[k]=lin_lut[a[k]]*w00+lin_lut[b[k]]*w10+lin_lut[c[k]]*w01+lin_lut[d[k]]*w11;}
  else{for(int k=0;k<3;k++)o[k]=(a[k]*w00+b[k]*w10+c[k]*w01+d[k]*w11)*(1/255.f);}
  o[3]=(a[3]*w00+b[3]*w10+c[3]*w01+d[3]*w11)*(1/255.f);
}
static inline void sample(int id,float u,float v,float lod,int srgb,float*o){
  const Tex*t=&texs[id];if(lod<0)lod=0;if(lod>t->nm-1)lod=(float)(t->nm-1);int l=(int)lod;float fr=lod-l;
  fetch(t,l,u,v,srgb,o);if(fr>0.02f&&l+1<t->nm){float o2[4];fetch(t,l+1,u,v,srgb,o2);for(int k=0;k<4;k++)o[k]=lerpf(o[k],o2[k],fr);}
}
static inline void sample_nearest_a(int id,float u,float v,float lod,float*a){
  const Tex*t=&texs[id];int l=(int)clampf(lod,0,(float)(t->nm-1));int w=t->mw[l],h=t->mh[l];
  int x=((int)floorf(u*w)%w+w)%w,y=((int)floorf(v*h)%h+h)%h;*a=t->m[l][(y*w+x)*4+3]*(1/255.f);}

typedef struct{int W,H,TW,TH;float*depth;int32_t*tid;int ortho;int*offs;int*list;size_t lcap;}RT;
static void rt_init(RT*r,int W,int H){r->W=W;r->H=H;r->TW=(W+TS-1)/TS;r->TH=(H+TS-1)/TS;r->depth=xmalloc((size_t)W*H*4);r->tid=xmalloc((size_t)W*H*4);
  r->offs=xmalloc((r->TW*r->TH+1)*sizeof(int));r->list=NULL;r->lcap=0;r->ortho=0;}
static void rt_clear(RT*r){size_t n=(size_t)r->W*r->H;
#pragma omp parallel for
  for(size_t i=0;i<n;i++){r->depth[i]=0;r->tid[i]=-1;}}

static int16_t(*tbox)[4];
// mode 1: opaque (valid==1), 2: blend (valid==2)
static void bin_tris(RT*r,int ntot,int mode){
  int nt=r->TW*r->TH,nth=omp_get_max_threads();int*cnt=calloc((size_t)nth*nt,sizeof(int));
  #pragma omp parallel num_threads(nth)
  {int th=omp_get_thread_num();long lo=(long)ntot*th/nth,hi=(long)ntot*(th+1)/nth;int*c=cnt+(size_t)th*nt;
   for(long i=lo;i<hi;i++){if(tvalid[i]!=mode)continue;int16_t*b=tbox[i];for(int y=b[1];y<=b[3];y++)for(int x=b[0];x<=b[2];x++)c[y*r->TW+x]++;}}
  long tot=0;int*st=calloc((size_t)nth*nt,sizeof(int));
  for(int t=0;t<nt;t++){r->offs[t]=(int)tot;for(int th=0;th<nth;th++){st[(size_t)th*nt+t]=(int)tot;tot+=cnt[(size_t)th*nt+t];}}
  r->offs[nt]=(int)tot;if((size_t)tot>r->lcap){r->lcap=(size_t)tot*3/2+1024;free(r->list);r->list=xmalloc(r->lcap*sizeof(int));}
  #pragma omp parallel num_threads(nth)
  {int th=omp_get_thread_num();long lo=(long)ntot*th/nth,hi=(long)ntot*(th+1)/nth;int*s=st+(size_t)th*nt;
   for(long i=lo;i<hi;i++){if(tvalid[i]!=mode)continue;int16_t*b=tbox[i];for(int y=b[1];y<=b[3];y++)for(int x=b[0];x<=b[2];x++)r->list[s[y*r->TW+x]++]=(int)i;}}
  free(cnt);free(st);
}

static void raster_tile(RT*r,int tx,int ty,const SV*S){
  int t=ty*r->TW+tx;int x0=tx*TS,y0=ty*TS,x1=MIN(x0+TS,r->W),y1=MIN(y0+TS,r->H);
  for(int k=r->offs[t];k<r->offs[t+1];k++){int ti=r->list[k];const Tri*T=&tris[ti];const SV*A=&S[T->a],*B=&S[T->b],*C=&S[T->c];
    double ax=A->sx,ay=A->sy,bx=B->sx,by=B->sy,cx=C->sx,cy=C->sy;double area=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay);if(fabs(area)<1e-8)continue;double inv=1.0/area;
    int ix0=MAX(x0,(int)floorf(MIN(ax,MIN(bx,cx)))),ix1=MIN(x1-1,(int)ceilf(MAX(ax,MAX(bx,cx))));
    int iy0=MAX(y0,(int)floorf(MIN(ay,MIN(by,cy)))),iy1=MIN(y1-1,(int)ceilf(MAX(ay,MAX(by,cy))));
    float*m=mats[T->mat];int at=((int)m[M_FLAGS])&F_ATEST;int t0=(int)m[M_T0];
    float lod=0;if(at&&t0>=0){
      const VW*pa=&vw[T->a],*pb=&vw[T->b],*pc=&vw[T->c];float ua=fabsf((pb->uv[0]-pa->uv[0])*(pc->uv[1]-pa->uv[1])-(pc->uv[0]-pa->uv[0])*(pb->uv[1]-pa->uv[1]));
      float tw=(float)texs[t0].w*texs[t0].h;float sa=(float)fabs(area);lod=sa>0?0.5f*log2f(MAX(ua*tw/sa,1e-6f)):0;lod=MAX(0,lod-0.5f);}
    for(int y=iy0;y<=iy1;y++){double py=y+0.5;for(int x=ix0;x<=ix1;x++){double px=x+0.5;
      double w0=((bx-px)*(cy-py)-(cx-px)*(by-py))*inv,w1=((cx-px)*(ay-py)-(ax-px)*(cy-py))*inv,w2=1.0-w0-w1;
      if(!(w0>=0&&w1>=0&&w2>=0))continue;float iw=(float)(w0*A->iw+w1*B->iw+w2*C->iw);size_t idx=(size_t)y*r->W+x;if(iw<=r->depth[idx])continue;
      if(at&&t0>=0){float q0,q1,q2;if(r->ortho){q0=(float)w0;q1=(float)w1;q2=(float)w2;}else{q0=(float)(w0*A->iw);q1=(float)(w1*B->iw);q2=(float)(w2*C->iw);float s=q0+q1+q2;if(s<=0)continue;s=1.f/s;q0*=s;q1*=s;q2*=s;}
        const VW*pa=&vw[T->a],*pb=&vw[T->b],*pc=&vw[T->c];float u=q0*pa->uv[0]+q1*pb->uv[0]+q2*pc->uv[0],v=q0*pa->uv[1]+q1*pb->uv[1]+q2*pc->uv[1];float al;sample_nearest_a(t0,u,v,lod,&al);if(al<m[M_AREF])continue;}
      r->depth[idx]=iw;r->tid[idx]=ti;}}}
}

typedef struct{float cam[3],fwd[3],up[3],fov,focus,dof,sun[3],suncol[3],amb[3],gnd[3],expo,bloom,satur,vig,fade,grain,time,fog,shc[3],shr,rim,contrast,tint[3];int nspr;float ambk[3],skyb,skyexp,shaft;int nl;}Frame;
static int F_frame=0;static int skyA=-1,skyB=-1;static float*lights;static int nlt;static float sky_yaw=0;static int dbg_nospec=0,dbg_norefl=0,dbg_nofog=0,dbg_norim=0,dbg_nosh=0;static int spr_skip=-1;static int spr_rendered=0;static Frame F;static float camr[3],camu[3],tanh_,aspect;static int W2,H2;
static float sun_lx[3],sun_ly[3];static RT rtm,rts;static int SMS=2048;static float*shadow_depth;

static inline float dot3(const float*a,const float*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void norm3(float*a){float l=sqrtf(dot3(a,a));if(l>1e-12f){l=1.f/l;a[0]*=l;a[1]*=l;a[2]*=l;}}
static inline void cross3(const float*a,const float*b,float*o){o[0]=a[1]*b[2]-a[2]*b[1];o[1]=a[2]*b[0]-a[0]*b[2];o[2]=a[0]*b[1]-a[1]*b[0];}
static inline float hash2(int x,int y){uint32_t h=(uint32_t)x*374761393u+(uint32_t)y*668265263u;h=(h^(h>>13))*1274126177u;return ((h^(h>>16))&0xffffff)/16777216.f;}

static inline void sky_fetch(const float*rd,int lv,float*o){
  float u=(atan2f(rd[2],rd[0])-sky_yaw)/(2*3.14159265f)+0.5f,v=acosf(clampf(rd[1],-1,1))/3.14159265f;float c[4];
  const Tex*t=&texs[skyA];int l=MIN(lv,t->nm-1);fetch(t,l,u,v,1,c);o[0]=c[0];o[1]=c[1];o[2]=c[2];
  if(skyB>=0&&F.skyb>0.002f){float d[4];const Tex*t2=&texs[skyB];int l2=MIN(lv,t2->nm-1);fetch(t2,l2,u,v,1,d);for(int k=0;k<3;k++)o[k]=lerpf(o[k],d[k],F.skyb);}
  float ex=F.skyexp>0?F.skyexp:1.f;o[0]*=ex;o[1]*=ex;o[2]*=ex;
}
static void sky_color(const float*rd,float*o){
  if(skyA<0){o[0]=.5f;o[1]=.7f;o[2]=1;return;}
  sky_fetch(rd,0,o);
  float sd=sat(dot3(rd,F.sun));float g=powf(sd,900.f)*2.2f+powf(sd,60.f)*0.16f+powf(sd,6.f)*0.05f;
  o[0]+=g*F.suncol[0]*0.35f;o[1]+=g*F.suncol[1]*0.33f;o[2]+=g*F.suncol[2]*0.28f;
}
static inline void sky_env(const float*rd,float*o){sky_fetch(rd,4,o);}

static float shadow_at(const float*p,const float*n){
  float ndl_=sat(dot3(n,F.sun));float texel=2.f*F.shr/SMS;float tn=sqrtf(MAX(0.f,1.f-ndl_*ndl_))/MAX(ndl_,0.06f);tn=MIN(tn,10.f);float off=0.07f+texel*(2.2f+1.4f*MIN(tn,4.f));
  float q[3]={p[0]+n[0]*off-F.shc[0],p[1]+n[1]*off-F.shc[1],p[2]+n[2]*off-F.shc[2]};
  float x=dot3(q,sun_lx),y=dot3(q,sun_ly),z=dot3(q,F.sun);float R=F.shr;
  float sx=(x/R*0.5f+0.5f)*SMS,sy=(0.5f-y/R*0.5f)*SMS;if(sx<3||sy<3||sx>=SMS-3||sy>=SMS-3)return 1.f;
  float zi=(z+500.f)/1000.f-(texel*(2.0f+3.0f*tn)+0.05f)/1000.f;float acc=0;
  static const float pd[8][2]={{-0.94f,-0.4f},{0.95f,-0.77f},{-0.09f,-0.93f},{0.34f,0.29f},{-0.92f,0.46f},{0.7f,0.69f},{-0.28f,0.9f},{0.2f,-0.4f}};
  float rot=hash2((int)(p[0]*97),(int)(p[2]*89)+(int)(p[1]*53))*6.2831f,cs=cosf(rot),sn=sinf(rot);
  for(int i=0;i<8;i++){float ox=(pd[i][0]*cs-pd[i][1]*sn)*1.6f,oy=(pd[i][0]*sn+pd[i][1]*cs)*1.6f;
    int ix=(int)(sx+ox),iy=(int)(sy+oy);acc+=(shadow_depth[(size_t)iy*SMS+ix]>zi)?0.f:1.f;}
  return acc*(1.f/8.f);
}

#define BARY(PX,PY,q0,q1,q2) {double w0_=(((double)B->sx-(PX))*((double)C->sy-(PY))-((double)C->sx-(PX))*((double)B->sy-(PY)))*inv,w1_=(((double)C->sx-(PX))*((double)A->sy-(PY))-((double)A->sx-(PX))*((double)C->sy-(PY)))*inv,w2_=1.0-w0_-w1_;\
     double a_=w0_*A->iw,b_=w1_*B->iw,c_=w2_*C->iw;double s_=1.0/(a_+b_+c_);q0=(float)(a_*s_);q1=(float)(b_*s_);q2=(float)(c_*s_);}
static void shade_tri(int ti,float px,float py,float*o,float*al,const float*eye){
  const Tri*T=&tris[ti];const SV*A=&sv[T->a],*B=&sv[T->b],*C=&sv[T->c];const VW*pa=&vw[T->a],*pb=&vw[T->b],*pc=&vw[T->c];float*m=mats[T->mat];int fl=(int)m[M_FLAGS];
  double area=((double)B->sx-A->sx)*((double)C->sy-A->sy)-((double)C->sx-A->sx)*((double)B->sy-A->sy);double inv=1.0/area;
  float b0,b1,b2;BARY((double)px,(double)py,b0,b1,b2)
  float P[3],N[3],uv[2],vc4[4];
  for(int k=0;k<3;k++){P[k]=b0*pa->p[k]+b1*pb->p[k]+b2*pc->p[k];N[k]=b0*pa->n[k]+b1*pb->n[k]+b2*pc->n[k];}
  for(int k=0;k<2;k++)uv[k]=b0*pa->uv[k]+b1*pb->uv[k]+b2*pc->uv[k];
  for(int k=0;k<4;k++)vc4[k]=b0*pa->c[k]+b1*pb->c[k]+b2*pc->c[k];
  norm3(N);
  if(gNbuf){int gx=(int)px,gy=(int)py;if(gx>=0&&gx<W2&&gy>=0&&gy<H2){size_t gi=(size_t)gy*W2+gx;gNbuf[gi*3]=N[0];gNbuf[gi*3+1]=N[1];gNbuf[gi*3+2]=N[2];}}
  float V[3]={eye[0]-P[0],eye[1]-P[1],eye[2]-P[2]};float dist=sqrtf(dot3(V,V));V[0]/=dist;V[1]/=dist;V[2]/=dist;
  float e1[3]={pb->p[0]-pa->p[0],pb->p[1]-pa->p[1],pb->p[2]-pa->p[2]},e2[3]={pc->p[0]-pa->p[0],pc->p[1]-pa->p[1],pc->p[2]-pa->p[2]},ng[3];cross3(e1,e2,ng);
  if(dot3(ng,V)<0){N[0]=-N[0];N[1]=-N[1];N[2]=-N[2];}
  float lod=0;int t0=(int)m[M_T0];float texres=1;
  float ux,uy,vx_,vy_;{float q0,q1,q2;BARY((double)px+1.0,(double)py,q0,q1,q2)ux=q0*pa->uv[0]+q1*pb->uv[0]+q2*pc->uv[0];vx_=q0*pa->uv[1]+q1*pb->uv[1]+q2*pc->uv[1];
    BARY((double)px,(double)py+1.0,q0,q1,q2)uy=q0*pa->uv[0]+q1*pb->uv[0]+q2*pc->uv[0];vy_=q0*pa->uv[1]+q1*pb->uv[1]+q2*pc->uv[1];}
  float dux=ux-uv[0],dvx=vx_-uv[1],duy=uy-uv[0],dvy=vy_-uv[1];
  if(t0>=0)texres=(float)MAX(texs[t0].w,texs[t0].h);
  {float l1=sqrtf(dux*dux+dvx*dvx),l2=sqrtf(duy*duy+dvy*dvy);float lm=MAX(l1,l2),ln=MIN(l1,l2);float l=sqrtf(lm*MAX(ln,lm*0.25f))*texres;lod=l>1e-6f?log2f(l)-0.35f:0;}
  if(m[M_SU]!=0||m[M_SV]!=0){uv[0]+=F.time*m[M_SU];uv[1]+=F.time*m[M_SV];}
  float alb[3]={m[M_BR]*vc4[0],m[M_BG]*vc4[1],m[M_BB]*vc4[2]};float alpha=m[M_BA]*vc4[3];float emis[3]={m[M_ER],m[M_EG],m[M_EB]};float tc[4]={1,1,1,1};
  if(t0>=0){sample(t0,uv[0],uv[1],lod,1,tc);alb[0]*=tc[0];alb[1]*=tc[1];alb[2]*=tc[2];alpha*=tc[3];if(m[M_EMTEX]>0){emis[0]*=tc[0];emis[1]*=tc[1];emis[2]*=tc[2];}}
  if(det_tex>=0&&m[M_DET]>0){float dv[4];sample(det_tex,P[0]*m[M_DET],P[2]*m[M_DET],0,0,dv);float dm=1.f+(dv[0]-0.5f)*m[M_DETA];alb[0]*=dm;alb[1]*=dm;alb[2]*=dm;}
  float ao=1;int t1=(int)m[M_T1];if(t1>=0&&m[M_EMTEX]>1.5f){float e4[4];sample(t1,uv[0],uv[1],lod,1,e4);emis[0]*=e4[0];emis[1]*=e4[1];emis[2]*=e4[2];}else if(t1>=0){float lm[4];sample(t1,uv[0],uv[1],lod,0,lm);float v=lm[0];if(m[M_T1MODE]>0.5f){for(int k=0;k<3;k++)alb[k]*=lerpf(1,v,0.75f);}else ao=lerpf(1,v,0.9f);}
  int t2=(int)m[M_T2];
  if(t2>=0&&m[M_NMS]>0){float tg[4];sample(t2,uv[0],uv[1],lod,0,tg);float nx=(tg[0]*2-1)*m[M_NMS],ny=(tg[1]*2-1)*m[M_NMS];
    float du1=pb->uv[0]-pa->uv[0],dv1=pb->uv[1]-pa->uv[1],du2=pc->uv[0]-pa->uv[0],dv2=pc->uv[1]-pa->uv[1];float det=du1*dv2-du2*dv1;
    if(fabsf(det)>1e-12f){float f=1.f/det;float Tt[3]={f*(dv2*e1[0]-dv1*e2[0]),f*(dv2*e1[1]-dv1*e2[1]),f*(dv2*e1[2]-dv1*e2[2])};
      float d=dot3(Tt,N);Tt[0]-=N[0]*d;Tt[1]-=N[1]*d;Tt[2]-=N[2]*d;norm3(Tt);float Bt[3];cross3(N,Tt,Bt);
      float nz=sqrtf(MAX(0.1f,1.f-nx*nx-ny*ny));for(int k=0;k<3;k++)N[k]=Tt[k]*nx-Bt[k]*ny+N[k]*nz;norm3(N);}}
  float specmask=1;int t3=(int)m[M_T3];if(t3>=0){float sm[4];sample(t3,uv[0],uv[1],lod,0,sm);specmask=sm[0];}
  *al=alpha;float col[3];
  if(fl&F_UNLIT){for(int k=0;k<3;k++)col[k]=alb[k]+emis[k];}
  else{
    float sh=1.f;if(!(fl&F_NORECV)&&!dbg_nosh)sh=shadow_at(P,N);
    float ndl=dot3(N,F.sun);float wrap=m[M_WRAP];float dif=sat((ndl+wrap)/(1.f+wrap));
    float toon=m[M_TOON];if(toon>0){float s=smooth(0.0f,0.42f,ndl*0.5f+0.5f-0.18f);dif=lerpf(dif,dif*0.55f+s*0.45f,toon);}
    float lit=dif*sh;float hemi=N[1]*0.5f+0.5f;float ambc[3];for(int k=0;k<3;k++)ambc[k]=lerpf(F.gnd[k],F.amb[k],hemi)*ao*F.ambk[k];
    for(int k=0;k<3;k++)col[k]=alb[k]*(F.suncol[k]*lit+ambc[k]);
    for(int li=0;li<nlt;li++){const float*L=lights+li*8;float lv[3]={L[0]-P[0],L[1]-P[1],L[2]-P[2]};float d2=dot3(lv,lv),R=L[6];if(d2>=R*R)continue;float d=sqrtf(d2)+1e-5f;lv[0]/=d;lv[1]/=d;lv[2]/=d;
      float q=1.f-d2/(R*R);float att=q*q/(1.f+0.35f*d2);float nl_=dot3(N,lv);float dl=sat((nl_+wrap)/(1.f+wrap))*att;
      col[0]+=alb[0]*L[3]*dl;col[1]+=alb[1]*L[4]*dl;col[2]+=alb[2]*L[5]*dl;
      if(m[M_SPEC]>0&&!dbg_nospec&&nl_>0){float Hh[3]={lv[0]+V[0],lv[1]+V[1],lv[2]+V[2]};norm3(Hh);float gl=m[M_GLOSS];float sp=powf(sat(dot3(N,Hh)),gl)*(gl+8.f)*(1.f/25.f)*m[M_SPEC]*specmask*att*sat(nl_*3);col[0]+=sp*L[3];col[1]+=sp*L[4];col[2]+=sp*L[5];}}
    if(m[M_SSS]>0){float t=powf(sat(1.f-fabsf(ndl)*1.6f),2.f)*m[M_SSS]*sh*sat(ndl*2+0.5f);col[0]+=alb[0]*t*0.55f*F.suncol[0];col[1]+=alb[1]*t*0.22f*F.suncol[1];col[2]+=alb[2]*t*0.17f*F.suncol[2];}
    float ndv=sat(dot3(N,V));float fres=powf(1.f-ndv,4.f);
    float H[3]={F.sun[0]+V[0],F.sun[1]+V[1],F.sun[2]+V[2]};norm3(H);
    if(m[M_SPEC]>0&&!dbg_nospec){float gl=m[M_GLOSS];float sp=powf(sat(dot3(N,H)),gl)*(gl+8.f)*(1.f/25.f)*m[M_SPEC]*specmask*sat(ndl*3)*sh;for(int k=0;k<3;k++)col[k]+=sp*F.suncol[k];}
    if(m[M_REFL]>0&&!dbg_norefl){float R[3];float d=2.f*dot3(N,V);for(int k=0;k<3;k++)R[k]=N[k]*d-V[k];float ev[3];sky_env(R,ev);
      float rf=m[M_REFL]*(0.15f+0.85f*fres)*specmask;if(R[1]<0)rf*=0.5f;rf=sat(rf);for(int k=0;k<3;k++)col[k]=lerpf(col[k],ev[k]*1.15f,rf);}
    if(m[M_RIM]>0&&!dbg_norim){float rm=(m[M_RIM]+F.rim)*powf(1.f-ndv,2.6f)*sat(0.35f+N[1]*0.4f-ndl*0.35f);
      col[0]+=rm*F.amb[0]*0.98f;col[1]+=rm*F.amb[1]*1.26f;col[2]+=rm*F.amb[2]*1.68f;}
    for(int k=0;k<3;k++)col[k]+=emis[k];
  }
  float fs=m[M_FOG];if(fs>0&&F.fog>0&&!dbg_nofog){float dens=F.fog*expf(-MAX(P[1],0.f)*0.0035f)*fs;float tr=expf(-dist*dens);
    float rd[3]={-V[0],-V[1],-V[2]};float hz[3]={rd[0],MAX(rd[1]*0.25f,0.02f),rd[2]};norm3(hz);float fc[3];sky_color(hz,fc);
    float sd=powf(sat(dot3(rd,F.sun)),5.f);fc[0]+=sd*0.12f*F.suncol[0];fc[1]+=sd*0.10f*F.suncol[1];fc[2]+=sd*0.07f*F.suncol[2];
    for(int k=0;k<3;k++)col[k]=lerpf(fc[k],col[k],tr);}
  o[0]=col[0];o[1]=col[1];o[2]=col[2];
}

// ================= part 2: frame pipeline =================
#define EXTRA_V 400000
#define EXTRA_T 400000
static uint8_t*tvalid_m,*tvalid_s;static int16_t(*tbox_m)[4],(*tbox_s)[4];static SV*svs;
static float*bones;static float*hdr,*hdr_o,*dofb,*bloomb;static float*sprs;static int nsp;
static float fx_,fy_;

static void finalize_tri(int ti,const SV*S,RT*r,uint8_t*valid,int16_t(*box)[4],int blendable){
  const Tri*T=&tris[ti];const SV*A=&S[T->a],*B=&S[T->b],*C=&S[T->c];
  float mnx=MIN(A->sx,MIN(B->sx,C->sx)),mxx=MAX(A->sx,MAX(B->sx,C->sx)),mny=MIN(A->sy,MIN(B->sy,C->sy)),mxy=MAX(A->sy,MAX(B->sy,C->sy));
  if(mxx<0||mnx>=r->W||mxy<0||mny>=r->H){valid[ti]=0;return;}
  float area=(B->sx-A->sx)*(C->sy-A->sy)-(C->sx-A->sx)*(B->sy-A->sy);if(fabsf(area)<1e-5f){valid[ti]=0;return;}
  int tx0=MAX(0,(int)floorf(mnx)/TS),tx1=MIN(r->TW-1,(int)floorf(mxx)/TS),ty0=MAX(0,(int)floorf(mny)/TS),ty1=MIN(r->TH-1,(int)floorf(mxy)/TS);
  if(mnx<0)tx0=0;if(mny<0)ty0=0;
  box[ti][0]=tx0;box[ti][1]=ty0;box[ti][2]=tx1;box[ti][3]=ty1;
  valid[ti]=(blendable&&(((int)mats[T->mat][M_FLAGS])&F_BLEND))?2:1;
}
static inline void make_sv(SV*s,const VC*c){s->vz=c->z;if(c->z>NEAR){s->iw=1.f/c->z;s->sx=W2*0.5f+c->x*s->iw*fx_;s->sy=H2*0.5f-c->y*s->iw*fy_;}else{s->iw=0;s->sx=0;s->sy=0;}}
static int new_vert(int i,int j,float t){
  int k=__atomic_fetch_add(&extra_v,1,__ATOMIC_RELAXED);if(k>=EXTRA_V)return -1;int n=nverts+k;
  const VW*a=&vw[i],*b=&vw[j];VW*o=&vw[n];for(int q=0;q<3;q++){o->p[q]=lerpf(a->p[q],b->p[q],t);o->n[q]=lerpf(a->n[q],b->n[q],t);}
  for(int q=0;q<2;q++)o->uv[q]=lerpf(a->uv[q],b->uv[q],t);for(int q=0;q<4;q++)o->c[q]=lerpf(a->c[q],b->c[q],t);
  vc[n].x=lerpf(vc[i].x,vc[j].x,t);vc[n].y=lerpf(vc[i].y,vc[j].y,t);vc[n].z=lerpf(vc[i].z,vc[j].z,t);if(vc[n].z<=NEAR*1.002f)vc[n].z=NEAR*1.002f;make_sv(&sv[n],&vc[n]);return n;}
static void setup_tri_main(int ti,const float*eye){
  Tri T=tris[ti];float*m=mats[T.mat];int fl=(int)m[M_FLAGS];
  SV*A=&sv[T.a],*B=&sv[T.b],*C=&sv[T.c];int nb=(A->vz<=NEAR)+(B->vz<=NEAR)+(C->vz<=NEAR);
  tvalid_m[ti]=0;if(nb==3)return;
  if(!(fl&F_DOUBLE)){const float*pa=vw[T.a].p,*pb=vw[T.b].p,*pc=vw[T.c].p;float e1[3]={pb[0]-pa[0],pb[1]-pa[1],pb[2]-pa[2]},e2[3]={pc[0]-pa[0],pc[1]-pa[1],pc[2]-pa[2]},ng[3];cross3(e1,e2,ng);
    float v[3]={eye[0]-pa[0],eye[1]-pa[1],eye[2]-pa[2]};if(dot3(ng,v)<=0)return;}
  if(nb==0){finalize_tri(ti,sv,&rtm,tvalid_m,tbox_m,1);return;}
  int id[3]={T.a,T.b,T.c};int poly[4],np=0;
  for(int e=0;e<3;e++){int i=id[e],j=id[(e+1)%3];int ii=vc[i].z>NEAR,jj=vc[j].z>NEAR;if(ii)poly[np++]=i;
    if(ii!=jj){float t=(NEAR-vc[i].z)/(vc[j].z-vc[i].z);int n=new_vert(i,j,t);if(n<0)return;poly[np++]=n;}}
  for(int k=1;k+1<np;k++){int q=__atomic_fetch_add(&extra_t,1,__ATOMIC_RELAXED);if(q>=EXTRA_T)return;int ni=ntris+q;tris[ni].a=poly[0];tris[ni].b=poly[k];tris[ni].c=poly[k+1];tris[ni].mat=T.mat;
    tvalid_m[ni]=0;finalize_tri(ni,sv,&rtm,tvalid_m,tbox_m,1);}
}

static void load_world(const char*path){
  FILE*f=fopen(path,"rb");if(!f)die("world.bin");int32_t h[8];if(fread(h,4,8,f)!=8)die("hdr");
  nverts=h[1];ntris=h[2];nmats=h[3];nobjs=h[4];nbones=h[5];skin_v0=h[6];sky_tex=h[7];
  mats=xmalloc((size_t)nmats*M_N*4);if(fread(mats,4*M_N,nmats,f)!=(size_t)nmats)die("mats");
  objs=xmalloc((size_t)nobjs*sizeof(OIn));if(fread(objs,sizeof(OIn),nobjs,f)!=(size_t)nobjs)die("objs");
  vin=xmalloc((size_t)nverts*sizeof(VIn));if(fread(vin,sizeof(VIn),nverts,f)!=(size_t)nverts)die("verts");
  tin=xmalloc((size_t)ntris*sizeof(TIn));if(fread(tin,sizeof(TIn),ntris,f)!=(size_t)ntris)die("tris");fclose(f);
  vcap=nverts+EXTRA_V;tcap=ntris+EXTRA_T;vw=xmalloc((size_t)vcap*sizeof(VW));vc=xmalloc((size_t)vcap*sizeof(VC));sv=xmalloc((size_t)vcap*sizeof(SV));svs=xmalloc((size_t)nverts*sizeof(SV));
  tris=xmalloc((size_t)tcap*sizeof(Tri));tvalid_m=xmalloc(tcap);tvalid_s=xmalloc(ntris);tbox_m=xmalloc((size_t)tcap*8);tbox_s=xmalloc((size_t)ntris*8);
  for(int i=0;i<ntris;i++){tris[i].a=tin[i].a;tris[i].b=tin[i].b;tris[i].c=tin[i].c;tris[i].mat=tin[i].mat;}
  for(int i=0;i<nverts;i++){VW*o=&vw[i];for(int k=0;k<3;k++){o->p[k]=vin[i].p[k];o->n[k]=vin[i].n[k];}o->uv[0]=vin[i].uv[0];o->uv[1]=vin[i].uv[1];for(int k=0;k<4;k++)o->c[k]=vin[i].c[k]/255.f;}
  bones=xmalloc((size_t)MAX(nbones,1)*12*4);
}
static void skin_all(void){
  #pragma omp parallel for schedule(static)
  for(int i=skin_v0;i<nverts;i++){const VIn*s=&vin[i];VW*o=&vw[i];float p[3]={0,0,0},n[3]={0,0,0};float ws=0;
    for(int k=0;k<4;k++){float w=s->bw[k];if(w<=0)continue;const float*M=bones+(size_t)s->bi[k]*12;ws+=w;
      for(int a=0;a<3;a++){p[a]+=w*(M[a*4]*s->p[0]+M[a*4+1]*s->p[1]+M[a*4+2]*s->p[2]+M[a*4+3]);n[a]+=w*(M[a*4]*s->n[0]+M[a*4+1]*s->n[1]+M[a*4+2]*s->n[2]);}}
    if(ws<=0){for(int a=0;a<3;a++){p[a]=s->p[a];n[a]=s->n[a];}}norm3(n);for(int a=0;a<3;a++){o->p[a]=p[a];o->n[a]=n[a];}}
}

static void shadow_pass(void){
  rts.ortho=1;rt_clear(&rts);float ref[3]={0,1,0};if(fabsf(F.sun[1])>0.95f){ref[0]=1;ref[1]=0;}
  cross3(ref,F.sun,sun_lx);norm3(sun_lx);cross3(F.sun,sun_lx,sun_ly);norm3(sun_ly);float R=F.shr;float S=(float)SMS;
  memset(tvalid_s,0,ntris);
  #pragma omp parallel for schedule(dynamic,1)
  for(int o=0;o<nobjs;o++){const OIn*ob=&objs[o];float d[3]={ob->c[0]-F.shc[0],ob->c[1]-F.shc[1],ob->c[2]-F.shc[2]};float dz=dot3(d,F.sun);
    float l[3]={d[0]-F.sun[0]*dz,d[1]-F.sun[1]*dz,d[2]-F.sun[2]*dz};if(!(ob->flags&1)&&sqrtf(dot3(l,l))>R*0.75f+ob->r)continue;
    for(int i=ob->vert0;i<ob->vert0+ob->nvert;i++){float q[3]={vw[i].p[0]-F.shc[0],vw[i].p[1]-F.shc[1],vw[i].p[2]-F.shc[2]};
      svs[i].sx=(dot3(q,sun_lx)/R*0.5f+0.5f)*S;svs[i].sy=(0.5f-dot3(q,sun_ly)/R*0.5f)*S;svs[i].iw=(dot3(q,F.sun)+500.f)/1000.f;svs[i].vz=1;}
    for(int t=ob->tri0;t<ob->tri0+ob->ntri;t++){int fl=(int)mats[tris[t].mat][M_FLAGS];if(fl&(F_NOCAST|F_BLEND|F_ADD))continue;finalize_tri(t,svs,&rts,tvalid_s,tbox_s,0);}}
  uint8_t*sv_m=tvalid;int16_t(*sb)[4]=tbox;tvalid=tvalid_s;tbox=tbox_s;bin_tris(&rts,ntris,1);tvalid=sv_m;tbox=sb;
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<rts.TW*rts.TH;t++)raster_tile(&rts,t%rts.TW,t/rts.TW,svs);
  shadow_depth=rts.depth;
}

typedef struct{float sx,sy,iw,rad,col[4];int type;float rot,a1,a2;}SpS;
static SpS*spsc;

static void shafts_pass(int frame);
static void ssao_pass(void);
static void render_scene(void){
  W2=rtm.W;H2=rtm.H;aspect=(float)W2/H2;tanh_=tanf(F.fov*0.5f);fx_=W2*0.5f/(tanh_*aspect);fy_=H2*0.5f/tanh_;
  norm3(F.fwd);cross3(F.fwd,F.up,camr);norm3(camr);cross3(camr,F.fwd,camu);norm3(F.sun);
  skin_all();extra_v=0;extra_t=0;
  shadow_pass();
  tvalid=tvalid_m;tbox=tbox_m;memset(tvalid_m,0,ntris);
  #pragma omp parallel for schedule(dynamic,1)
  for(int o=0;o<nobjs;o++){const OIn*ob=&objs[o];
    if(!(ob->flags&1)){float d[3]={ob->c[0]-F.cam[0],ob->c[1]-F.cam[1],ob->c[2]-F.cam[2]};float z=dot3(d,F.fwd),x=dot3(d,camr),y=dot3(d,camu);float r=ob->r;
      if(z+r<NEAR)continue;float lx=z*tanh_*aspect+r*sqrtf(1+tanh_*tanh_*aspect*aspect),ly=z*tanh_+r*sqrtf(1+tanh_*tanh_);if(fabsf(x)>lx||fabsf(y)>ly)continue;}
    for(int i=ob->vert0;i<ob->vert0+ob->nvert;i++){float d[3]={vw[i].p[0]-F.cam[0],vw[i].p[1]-F.cam[1],vw[i].p[2]-F.cam[2]};vc[i].x=dot3(d,camr);vc[i].y=dot3(d,camu);vc[i].z=dot3(d,F.fwd);make_sv(&sv[i],&vc[i]);}
    for(int t=ob->tri0;t<ob->tri0+ob->ntri;t++)setup_tri_main(t,F.cam);}
  int ntot=ntris+MIN(extra_t,EXTRA_T);
  rtm.ortho=0;rt_clear(&rtm);bin_tris(&rtm,ntot,1);
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<rtm.TW*rtm.TH;t++)raster_tile(&rtm,t%rtm.TW,t/rtm.TW,sv);
  // shading
  memset(gNbuf,0,(size_t)W2*H2*12);
  #pragma omp parallel for schedule(dynamic,4)
  for(int y=0;y<H2;y++)for(int x=0;x<W2;x++){size_t i=(size_t)y*W2+x;float*o=hdr+i*3;int ti=rtm.tid[i];
    if(ti<0){float nx=((x+0.5f)/W2*2-1)*tanh_*aspect,ny=(1-(y+0.5f)/H2*2)*tanh_;float rd[3]={F.fwd[0]+camr[0]*nx+camu[0]*ny,F.fwd[1]+camr[1]*nx+camu[1]*ny,F.fwd[2]+camr[2]*nx+camu[2]*ny};norm3(rd);sky_color(rd,o);if(getenv("DBGNAN")&&o[0]!=o[0]){static int sh=0;if(sh++<3)fprintf(stderr,"SKYNAN x=%d y=%d rd=%g,%g,%g fwd=%g,%g,%g r=%g,%g,%g u=%g,%g,%g tanh=%g asp=%g sun=%g,%g,%g yaw=%g tex=%d\n",x,y,rd[0],rd[1],rd[2],F.fwd[0],F.fwd[1],F.fwd[2],camr[0],camr[1],camr[2],camu[0],camu[1],camu[2],tanh_,aspect,F.sun[0],F.sun[1],F.sun[2],sky_yaw,sky_tex);}}
    else{float a;shade_tri(ti,x+0.5f,y+0.5f,o,&a,F.cam);if(!(o[0]==o[0]&&o[1]==o[1]&&o[2]==o[2])){o[0]=o[1]=o[2]=0.3f;}}}
  // blended triangles
  bin_tris(&rtm,ntot,2);
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<rtm.TW*rtm.TH;t++){int tx=t%rtm.TW,ty=t/rtm.TW;int x0=tx*TS,y0=ty*TS,x1=MIN(x0+TS,W2),y1=MIN(y0+TS,H2);
    for(int k=rtm.offs[t];k<rtm.offs[t+1];k++){int ti=rtm.list[k];const Tri*T=&tris[ti];const SV*A=&sv[T->a],*B=&sv[T->b],*C=&sv[T->c];
      double area=((double)B->sx-A->sx)*((double)C->sy-A->sy)-((double)C->sx-A->sx)*((double)B->sy-A->sy);if(!(fabs(area)>1e-6))continue;double inv=1.0/area;int fl=(int)mats[T->mat][M_FLAGS];
      int ix0=MAX(x0,(int)floorf(MIN(A->sx,MIN(B->sx,C->sx)))),ix1=MIN(x1-1,(int)ceilf(MAX(A->sx,MAX(B->sx,C->sx))));
      int iy0=MAX(y0,(int)floorf(MIN(A->sy,MIN(B->sy,C->sy)))),iy1=MIN(y1-1,(int)ceilf(MAX(A->sy,MAX(B->sy,C->sy))));
      for(int y=iy0;y<=iy1;y++)for(int x=ix0;x<=ix1;x++){double px=x+0.5,py=y+0.5;
        double w0=(((double)B->sx-px)*((double)C->sy-py)-((double)C->sx-px)*((double)B->sy-py))*inv,w1=(((double)C->sx-px)*((double)A->sy-py)-((double)A->sx-px)*((double)C->sy-py))*inv,w2=1.0-w0-w1;if(!(w0>=0&&w1>=0&&w2>=0))continue;
        float iw=(float)(w0*A->iw+w1*B->iw+w2*C->iw);size_t idx=(size_t)y*W2+x;if(iw<=rtm.depth[idx])continue;
        float c[3],al;shade_tri(ti,(float)px,(float)py,c,&al,F.cam);if(!(c[0]==c[0]&&c[1]==c[1]&&c[2]==c[2]&&al==al))continue;al=sat(al);float*o=hdr+idx*3;
        if(fl&F_ADD){for(int q=0;q<3;q++)o[q]+=c[q]*al;}else{for(int q=0;q<3;q++)o[q]=lerpf(o[q],c[q],al);}}}}
  if(getenv("DBGSPR")){int nn=0,ii=0;for(size_t q=0;q<(size_t)W2*H2;q++){float*a=hdr+q*3;for(int k=0;k<3;k++){if(isnan(a[k]))nn++;if(isinf(a[k]))ii++;}}fprintf(stderr,"after sprites NaN=%d Inf=%d nsp=%d rendered=%d skip=%d\n",nn,ii,nsp,spr_rendered,spr_skip);}
  ssao_pass();
  if(!getenv("NOSHAFT")) shafts_pass(F_frame);
  // sprites
  if(nsp>0){
    for(int s=0;s<nsp;s++){const float*d=sprs+s*12;float v[3]={d[0]-F.cam[0],d[1]-F.cam[1],d[2]-F.cam[2]};float z=dot3(v,F.fwd);SpS*q=&spsc[s];q->iw=0;if(z<=NEAR*2)continue;
      float x=dot3(v,camr),y=dot3(v,camu);q->iw=1.f/z;q->sx=W2*0.5f+x/z*fx_;q->sy=H2*0.5f-y/z*fy_;q->rad=d[3]*fy_/z;for(int k=0;k<4;k++)q->col[k]=d[4+k];q->type=(int)d[8];q->rot=d[9];q->a1=d[10];q->a2=d[11];}
    #pragma omp parallel for schedule(dynamic,1)
    for(int t=0;t<rtm.TW*rtm.TH;t++){int tx=t%rtm.TW,ty=t/rtm.TW;int x0=tx*TS,y0=ty*TS,x1=MIN(x0+TS,W2),y1=MIN(y0+TS,H2);
      for(int s=0;s<nsp;s++){const SpS*q=&spsc[s];if(q->iw<=0||q->rad<0.4f)continue;if(q->type==spr_skip)continue;spr_rendered++;float ext=q->rad*(q->type==1?3.2f:(q->type==0?2.6f:(q->type==5?2.2f:(q->type==6?(1.4f+q->a1):1.5f))));
        if(q->sx+ext<x0||q->sx-ext>=x1||q->sy+ext<y0||q->sy-ext>=y1)continue;
        int ix0=MAX(x0,(int)(q->sx-ext)),ix1=MIN(x1-1,(int)(q->sx+ext)+1),iy0=MAX(y0,(int)(q->sy-ext)),iy1=MIN(y1-1,(int)(q->sy+ext)+1);float cs=cosf(q->rot),sn=sinf(q->rot);
        for(int y=iy0;y<=iy1;y++)for(int x=ix0;x<=ix1;x++){size_t idx=(size_t)y*W2+x;if(q->iw<rtm.depth[idx]*0.985f)continue;
          float dx=(x+0.5f-q->sx)/q->rad,dy=(y+0.5f-q->sy)/q->rad;float rx=dx*cs+dy*sn,ry=-dx*sn+dy*cs;float f=0;int add=1;
          switch(q->type){
            case 0:f=expf(-(dx*dx+dy*dy)*3.6f);break;
            case 1:{float core=expf(-(dx*dx+dy*dy)*18.f);float ax=fabsf(rx),ay=fabsf(ry);float a1=expf(-ay*38.f)*powf(MAX(0.f,1.f-ax/3.f),2.f),a2=expf(-ax*38.f)*powf(MAX(0.f,1.f-ay/3.f),2.f);
                 float dd=(rx+ry)*0.7071f,ee=(rx-ry)*0.7071f;float a3=expf(-fabsf(ee)*55.f)*powf(MAX(0.f,1.f-fabsf(dd)/1.4f),2.f)*0.5f,a4=expf(-fabsf(dd)*55.f)*powf(MAX(0.f,1.f-fabsf(ee)/1.4f),2.f)*0.5f;
                 f=core*1.2f+a1+a2+a3+a4;break;}
            case 2:{add=0;float ex=rx/1.0f,ey=ry/(0.5f+0.15f*q->a1);float d2=ex*ex+ey*ey;f=sat((1.f-d2)*3.f);float shade=0.82f+0.18f*(ry*0.5f+0.5f);
                 if(f>0){float*o=hdr+idx*3;for(int k=0;k<3;k++)o[k]=lerpf(o[k],q->col[k]*shade*q->a2,f*q->col[3]);}f=0;break;}
            case 5:{float yy=-dy;float fl=0.5f+0.5f*sinf(q->a1*6.2831f+q->rot);float w=0.30f*(1.f-sat((yy+0.4f)/1.9f))+0.02f;float body=expf(-(rx*rx*0+dx*dx)/(w*w)*1.3f)*smooth(-0.9f,-0.3f,yy)*smooth(1.6f,0.7f,yy);
                 float core=expf(-(dx*dx*9.f+(yy+0.1f)*(yy+0.1f)*2.2f));f=(body*0.9f+core*0.9f)*(0.85f+0.15f*fl);
                 float*o=hdr+idx*3;float k=f*q->col[3];o[0]+=q->col[0]*k+core*k*0.4f;o[1]+=q->col[1]*k+core*k*0.5f;o[2]+=q->col[2]*k+core*k*0.5f;f=0;break;}
            case 6:{float L=q->a1;float ax=fabsf(rx);f=expf(-ry*ry*70.f)*powf(MAX(0.f,1.f-ax/L),1.5f)*1.2f+expf(-(dx*dx+dy*dy)*5.f)*0.35f;break;}
            case 3:{float d=sqrtf(dx*dx+dy*dy);f=expf(-(d-1.f)*(d-1.f)*40.f)*0.8f;break;}
            case 4:{add=0;float d=sqrtf(dx*dx+dy*dy);f=smooth(1.f,0.7f,d);if(f>0){float*o=hdr+idx*3;for(int k=0;k<3;k++)o[k]=lerpf(o[k],q->col[k],f*q->col[3]);}f=0;break;}
          }
          if(add&&f>0.001f){float*o=hdr+idx*3;f*=q->col[3];for(int k=0;k<3;k++)o[k]+=q->col[k]*f;}}}}
  }
}


static void ssao_pass(void){
  if(getenv("NOSSAO"))return;
  float*ao=xmalloc((size_t)W2*H2*4);
  #pragma omp parallel for schedule(static)
  for(int y=0;y<H2;y++)for(int x=0;x<W2;x++){
    size_t i=(size_t)y*W2+x;float iw=rtm.depth[i];
    if(iw<=0){ao[i]=1;continue;}
    float nx=((x+0.5f)/W2*2-1)*tanh_*aspect,ny=(1-(y+0.5f)/H2*2)*tanh_;
    float rd[3]={F.fwd[0]+camr[0]*nx+camu[0]*ny,F.fwd[1]+camr[1]*nx+camu[1]*ny,F.fwd[2]+camr[2]*nx+camu[2]*ny};
    float rl=sqrtf(dot3(rd,rd));rd[0]/=rl;rd[1]/=rl;rd[2]/=rl;
    float z=1.f/iw;float t=z/dot3(rd,F.fwd);
    float P[3]={F.cam[0]+rd[0]*t,F.cam[1]+rd[1]*t,F.cam[2]+rd[2]*t};
    float N[3]={gNbuf[i*3],gNbuf[i*3+1],gNbuf[i*3+2]};float nl=sqrtf(dot3(N,N));
    if(nl<0.5f){ao[i]=1;continue;}N[0]/=nl;N[1]/=nl;N[2]/=nl;
    float R=0.65f+0.35f*sat(1.f/z*0.15f);float occ=0,tot=0;
    for(int k=0;k<12;k++){
      float a=k*2.39996323f+hash2(x*7+y*13,(int)(P[0]*31+P[2]*17))*6.283f;
      float r=R*sqrtf((k+0.5f)/12.f);
      float T[3]={N[1],-N[0],0};float tl=sqrtf(dot3(T,T));if(tl<0.01f){T[0]=1;T[1]=0;T[2]=0;}else{T[0]/=tl;T[1]/=tl;}
      float B[3];cross3(N,T,B);
      float dir[3]={T[0]*cosf(a)*r+B[0]*sinf(a)*r+N[0]*0.18f,T[1]*cosf(a)*r+B[1]*sinf(a)*r+N[1]*0.18f,T[2]*cosf(a)*r+B[2]*sinf(a)*r+N[2]*0.18f};
      float Q[3]={P[0]+dir[0],P[1]+dir[1],P[2]+dir[2]};
      float q[3]={Q[0]-F.cam[0],Q[1]-F.cam[1],Q[2]-F.cam[2]};
      float qz=dot3(q,F.fwd);if(qz<=NEAR)continue;
      float qx=W2*0.5f+dot3(q,camr)/qz*fx_,qy=H2*0.5f-dot3(q,camu)/qz*fy_;
      int qi=(int)qy,qj=(int)qx;if(qi<0||qj<0||qi>=H2||qj>=W2)continue;
      float iw2=rtm.depth[(size_t)qi*W2+qj];if(iw2<=0)continue;
      float z2=1.f/iw2;float dz=z-qz;
      tot+=1.f;if(dz>0.025f+z*0.006f)occ+=sat(dz/(0.10f+z*0.012f));
    }
    ao[i]=1.f-0.72f*(tot>0?occ/tot:0.f);
  }
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<(size_t)W2*H2;i++){float a=ao[i];hdr[i*3]*=a;hdr[i*3+1]*=a;hdr[i*3+2]*=a;}
  free(ao);
}
static void shafts_pass(int frame){
  if(F.shaft<=0)return;
  #pragma omp parallel for schedule(dynamic,4)
  for(int y=0;y<H2;y++)for(int x=0;x<W2;x++){size_t i=(size_t)y*W2+x;
    float nx=((x+0.5f)/W2*2-1)*tanh_*aspect,ny=(1-(y+0.5f)/H2*2)*tanh_;
    float rd[3]={F.fwd[0]+camr[0]*nx+camu[0]*ny,F.fwd[1]+camr[1]*nx+camu[1]*ny,F.fwd[2]+camr[2]*nx+camu[2]*ny};
    float rl=sqrtf(dot3(rd,rd));float iw=rtm.depth[i];float zmax=iw>0?1.f/iw:60.f;float zl=MIN(zmax,60.f/rl);
    const int NS=16;float jit=hash2(x+frame*17,y*3+1);float acc=0;float R=F.shr;
    for(int s=0;s<NS;s++){float z=zl*((s+jit)/NS);float P[3]={F.cam[0]+rd[0]*z,F.cam[1]+rd[1]*z,F.cam[2]+rd[2]*z};
      float q[3]={P[0]-F.shc[0],P[1]-F.shc[1],P[2]-F.shc[2]};float lx=dot3(q,sun_lx),ly=dot3(q,sun_ly),lz=dot3(q,F.sun);
      float sx=(lx/R*0.5f+0.5f)*SMS,sy=(0.5f-ly/R*0.5f)*SMS;if(sx<3||sy<3||sx>=SMS-3||sy>=SMS-3)continue;
      float ed=MAX(fabsf(lx),fabsf(ly))/(R*0.5f);float wgt=1.f-smooth(0.75f,1.0f,ed);
      float zi=(lz+500.f)/1000.f-0.00009f;float lit=(shadow_depth[(size_t)((int)sy)*SMS+(int)sx]>zi)?0.f:1.f;
      acc+=lit*wgt*expf(-MAX(P[1],0.f)*0.04f);}
    acc*=zl*rl/NS;float cs=dot3(rd,F.sun)/rl;float g=0.62f;float ph=(1.f-g*g)/powf(1.f+g*g-2*g*cs,1.5f);
    float k=acc*ph*F.shaft*0.012f;float*o=hdr+i*3;o[0]+=F.suncol[0]*k;o[1]+=F.suncol[1]*k*0.95f;o[2]+=F.suncol[2]*k*0.85f;}
}

// ---------- post ----------
static void downsample(int OW,int OH,float*iwo){
  float sx=(float)W2/OW,sy=(float)H2/OH;
  #pragma omp parallel for schedule(static)
  for(int y=0;y<OH;y++)for(int x=0;x<OW;x++){float x0=x*sx,x1=(x+1)*sx,y0=y*sy,y1=(y+1)*sy;float acc[3]={0,0,0},ws=0;
    for(int yy=(int)floorf(y0);yy<MIN(H2,(int)ceilf(y1));yy++){float wy=MIN(y1,yy+1.f)-MAX(y0,(float)yy);for(int xx=(int)floorf(x0);xx<MIN(W2,(int)ceilf(x1));xx++){float wx=MIN(x1,xx+1.f)-MAX(x0,(float)xx);float w=wx*wy;const float*c=hdr+((size_t)yy*W2+xx)*3;
        float cl[3];for(int k=0;k<3;k++)cl[k]=(c[k]==c[k])?MIN(c[k],64.f):0.f;for(int k=0;k<3;k++)acc[k]+=cl[k]*w;ws+=w;}}
    float*o=hdr_o+((size_t)y*OW+x)*3;for(int k=0;k<3;k++)o[k]=acc[k]/ws;
    int cx=MIN(W2-1,(int)((x+0.5f)*sx)),cy=MIN(H2-1,(int)((y+0.5f)*sy));iwo[(size_t)y*OW+x]=rtm.depth[(size_t)cy*W2+cx];}
}
static void dof_pass(int W,int H,const float*iwo){
  size_t n=(size_t)W*H;if(F.dof<=0.01f){memcpy(dofb,hdr_o,n*12);return;}
  float*coc=xmalloc(n*4);float zf=F.focus,k=F.dof;
  #pragma omp parallel for
  for(size_t i=0;i<n;i++){float z=iwo[i]>0?1.f/iwo[i]:3000.f;float c=k*fabsf(1.f-zf/z);coc[i]=MIN(c,18.f);}
  #pragma omp parallel for schedule(dynamic,8)
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){size_t i=(size_t)y*W+x;float rc=coc[i];const float*c0=hdr_o+i*3;float*o=dofb+i*3;
    if(rc<0.6f){o[0]=c0[0];o[1]=c0[1];o[2]=c0[2];continue;}
    float acc[3]={c0[0],c0[1],c0[2]};float ws=1.f;const int NS=32;float rot=hash2(x,y)*6.28f;
    for(int s=0;s<NS;s++){float a=s*2.39996323f+rot,r=sqrtf((s+0.5f)/NS)*rc;int xx=x+(int)lroundf(cosf(a)*r),yy=y+(int)lroundf(sinf(a)*r);if(xx<0||yy<0||xx>=W||yy>=H)continue;
      size_t j=(size_t)yy*W+xx;float w=sat(coc[j]-r+1.0f);if(iwo[j]>iwo[i]*1.0f&&coc[j]<r*0.8f)w*=0.0f;const float*cj=hdr_o+j*3;float lum=cj[0]*0.3f+cj[1]*0.6f+cj[2]*0.1f;w*=1.f+1.5f*MAX(0.f,lum-1.2f);
      acc[0]+=cj[0]*w;acc[1]+=cj[1]*w;acc[2]+=cj[2]*w;ws+=w;}
    o[0]=acc[0]/ws;o[1]=acc[1]/ws;o[2]=acc[2]/ws;}
  free(coc);
}
static void blur_h(const float*s,float*d,int w,int h,float sg){int R=(int)ceilf(sg*2.5f);float*k=alloca((2*R+1)*4);float sum=0;for(int i=-R;i<=R;i++){k[i+R]=expf(-i*i/(2*sg*sg));sum+=k[i+R];}for(int i=0;i<=2*R;i++)k[i]/=sum;
  #pragma omp parallel for
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){float a[3]={0,0,0};for(int i=-R;i<=R;i++){int xx=MIN(w-1,MAX(0,x+i));const float*p=s+((size_t)y*w+xx)*3;a[0]+=p[0]*k[i+R];a[1]+=p[1]*k[i+R];a[2]+=p[2]*k[i+R];}float*o=d+((size_t)y*w+x)*3;o[0]=a[0];o[1]=a[1];o[2]=a[2];}}
static void blur_v(const float*s,float*d,int w,int h,float sg){int R=(int)ceilf(sg*2.5f);float*k=alloca((2*R+1)*4);float sum=0;for(int i=-R;i<=R;i++){k[i+R]=expf(-i*i/(2*sg*sg));sum+=k[i+R];}for(int i=0;i<=2*R;i++)k[i]/=sum;
  #pragma omp parallel for
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){float a[3]={0,0,0};for(int i=-R;i<=R;i++){int yy=MIN(h-1,MAX(0,y+i));const float*p=s+((size_t)yy*w+x)*3;a[0]+=p[0]*k[i+R];a[1]+=p[1]*k[i+R];a[2]+=p[2]*k[i+R];}float*o=d+((size_t)y*w+x)*3;o[0]=a[0];o[1]=a[1];o[2]=a[2];}}
static void bloom_pass(int W,int H){
  size_t n=(size_t)W*H;memset(bloomb,0,n*12);int lw[4],lh[4];float*lv[4];float*tmp=xmalloc(n*12);
  float*prev=dofb;int pw=W,ph=H;
  for(int l=0;l<4;l++){int w=MAX(1,pw/2),h=MAX(1,ph/2);lw[l]=w;lh[l]=h;lv[l]=xmalloc((size_t)w*h*12);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){float a[3]={0,0,0};for(int q=0;q<4;q++){int xx=MIN(pw-1,2*x+(q&1)),yy=MIN(ph-1,2*y+(q>>1));const float*p=prev+((size_t)yy*pw+xx)*3;
        if(l==0){for(int k=0;k<3;k++){float v=p[k];float lum=p[0]*0.3f+p[1]*0.6f+p[2]*0.1f;float br=MAX(0.f,lum-1.5f)/MAX(lum,1e-3f);a[k]+=MIN(v,12.f)*br;}}else{for(int k=0;k<3;k++)a[k]+=p[k];}}
      float*o=lv[l]+((size_t)y*w+x)*3;for(int k=0;k<3;k++)o[k]=a[k]*0.25f;}
    blur_h(lv[l],tmp,w,h,1.8f);blur_v(tmp,lv[l],w,h,1.8f);prev=lv[l];pw=w;ph=h;}
  float wt[4]={0.30f,0.32f,0.28f,0.22f};
  #pragma omp parallel for
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){float a[3]={0,0,0};for(int l=0;l<4;l++){float fx=(x+0.5f)*lw[l]/W-0.5f,fy=(y+0.5f)*lh[l]/H-0.5f;int x0=(int)floorf(fx),y0=(int)floorf(fy);float tx=fx-x0,ty=fy-y0;
      for(int q=0;q<4;q++){int xx=MIN(lw[l]-1,MAX(0,x0+(q&1))),yy=MIN(lh[l]-1,MAX(0,y0+(q>>1)));float w=((q&1)?tx:1-tx)*((q>>1)?ty:1-ty);const float*p=lv[l]+((size_t)yy*lw[l]+xx)*3;for(int k=0;k<3;k++)a[k]+=p[k]*w*wt[l];}}
    float*o=bloomb+((size_t)y*W+x)*3;o[0]=a[0];o[1]=a[1];o[2]=a[2];}
  for(int l=0;l<4;l++)free(lv[l]);free(tmp);
}
static void finish(int W,int H,uint8_t*out,int frame){
  #pragma omp parallel for schedule(static)
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){size_t i=(size_t)y*W+x;float c[3];for(int k=0;k<3;k++)c[k]=(dofb[i*3+k]+bloomb[i*3+k]*F.bloom)*F.expo;
    for(int k=0;k<3;k++){float v=c[k]*F.tint[k];v=(v*(2.51f*v+0.03f))/(v*(2.43f*v+0.59f)+0.14f);c[k]=sat(v);}
    float l=c[0]*0.2126f+c[1]*0.7152f+c[2]*0.0722f;for(int k=0;k<3;k++)c[k]=MAX(0.f,l+(c[k]-l)*F.satur);
    float nx=(x+0.5f)/W*2-1,ny=(y+0.5f)/H*2-1;float vg=1.f-F.vig*powf(MIN(1.f,(nx*nx*0.55f+ny*ny*0.9f)),1.5f);
    for(int k=0;k<3;k++){float v=powf(c[k],1.f/2.2f);v=(v-0.5f)*F.contrast+0.5f;v*=vg;
      float g=(hash2(x+frame*131,y*7+k)-0.5f)*F.grain;v=(v+g)*F.fade;out[i*3+k]=(uint8_t)clampf(v*255.f+0.5f,0,255);}}
}

int main(int argc,char**argv){
  if(argc<10){fprintf(stderr,"usage: render world tex frames idx f0 f1 OW OH SS\n");return 1;}
  int f0=atoi(argv[5]),f1=atoi(argv[6]),OW=atoi(argv[7]),OH=atoi(argv[8]);float SS=(float)atof(argv[9]);
  load_tex(argv[2]);load_world(argv[1]);dbg_nospec=getenv("NOSPEC")!=NULL;dbg_norefl=getenv("NOREFL")!=NULL;dbg_nofog=getenv("NOFOG")!=NULL;dbg_norim=getenv("NORIM")!=NULL;dbg_nosh=getenv("NOSH")!=NULL;spr_skip=getenv("SPRSKIP")?atoi(getenv("SPRSKIP")):-1;
  W2=(int)(OW*SS+0.5f);H2=(int)(OH*SS+0.5f);rt_init(&rtm,W2,H2);rt_init(&rts,SMS,SMS);
  hdr=xmalloc((size_t)W2*H2*12);gNbuf=xmalloc((size_t)W2*H2*12);hdr_o=xmalloc((size_t)OW*OH*12);dofb=xmalloc((size_t)OW*OH*12);bloomb=xmalloc((size_t)OW*OH*12);float*iwo=xmalloc((size_t)OW*OH*4);
  uint8_t*out=xmalloc((size_t)OW*OH*3);sprs=NULL;spsc=xmalloc(sizeof(SpS)*4096);
  FILE*ff=fopen(argv[3],"rb"),*fi=fopen(argv[4],"rb");if(!ff||!fi)die("frames");
  fprintf(stderr,"world: %d verts %d tris %d objs %d mats %d tex; %d threads; internal %dx%d\n",nverts,ntris,nobjs,nmats,ntex,omp_get_max_threads(),W2,H2);
  for(int fr=f0;fr<f1;fr++){double t0=omp_get_wtime();
    uint64_t off;fseek(fi,(long)fr*8,SEEK_SET);if(fread(&off,8,1,fi)!=1)die("idx");fseek(ff,(long)off,SEEK_SET);float h[64];if(fread(h,4,64,ff)!=64)die("fhdr");
    memcpy(F.cam,h+0,12);memcpy(F.fwd,h+3,12);memcpy(F.up,h+6,12);F.fov=h[9];F.focus=h[10];F.dof=h[11];memcpy(F.sun,h+12,12);memcpy(F.suncol,h+15,12);memcpy(F.amb,h+18,12);memcpy(F.gnd,h+21,12);
    F.expo=h[24];F.bloom=h[25];F.satur=h[26];F.vig=h[27];F.fade=h[28];F.grain=h[29];F.time=h[30];F.fog=h[31];memcpy(F.shc,h+32,12);F.shr=h[35];F.rim=h[36];F.contrast=h[37];memcpy(F.tint,h+38,12);F.nspr=(int)h[41];sky_yaw=h[42];F.nl=(int)h[43];F.skyb=h[44];for(int k=0;k<3;k++)F.ambk[k]=h[45+k]>0?h[45+k]:1.f;skyA=(!getenv("NOSKY")&&h[48]>=0&&h[48]<ntex)?(int)h[48]:(getenv("NOSKY")?-1:sky_tex);skyB=(h[49]>=0&&h[49]<ntex)?(int)h[49]:-1;F.skyexp=h[50];F.shaft=h[51];det_tex=(h[52]>=0&&h[52]<ntex)?(int)h[52]:-1;F_frame=fr;
    if(fread(bones,4,(size_t)nbones*12,ff)!=(size_t)nbones*12)die("bones");
    nsp=MIN(F.nspr,4096);free(sprs);sprs=xmalloc(MAX(nsp,1)*12*4);if(nsp>0&&fread(sprs,4,(size_t)nsp*12,ff)!=(size_t)nsp*12)die("sprites");
    nlt=MIN(F.nl,24);free(lights);lights=xmalloc(MAX(nlt,1)*8*4);if(nlt>0&&fread(lights,4,(size_t)nlt*8,ff)!=(size_t)nlt*8)die("lights");
    if(getenv("NOSPR"))nsp=0; render_scene();
    if(getenv("DBGNAN")){int nn=0,big=0,shown=0;for(size_t i=0;i<(size_t)W2*H2;i++){float*c=hdr+i*3;int bad=(c[0]!=c[0])||(c[1]!=c[1])||(c[2]!=c[2]);float l=c[0]+c[1]+c[2];if(bad)nn++;else if(l>18.f)big++;
        if((bad||l>18.f)&&shown<6&&(i%97==0)){int ti=rtm.tid[i];fprintf(stderr,"  px %zu,%zu tid=%d mat=%d val=%g,%g,%g\n",i%W2,i/W2,ti,ti>=0?tris[ti].mat:-1,c[0],c[1],c[2]);shown++;}}
      fprintf(stderr,"frame %d NaN px=%d  big(finite>6 lum) px=%d\n",fr,nn,big);}
    if(getenv("DBGHIST")){int cnt[256]={0};int sky=0,tot=0;for(size_t i=0;i<(size_t)W2*H2;i++){float l=hdr[i*3]*0.3f+hdr[i*3+1]*0.6f+hdr[i*3+2]*0.1f;if(!(l<6.f)){tot++;int ti=rtm.tid[i];if(ti<0)sky++;else cnt[MIN(255,tris[ti].mat)]++;}}
      fprintf(stderr,"frame %d bright(>6) px=%d sky=%d\n",fr,tot,sky);for(int m=0;m<256;m++)if(cnt[m]>50)fprintf(stderr,"  mat %d: %d px  flags=%d emis=%.1f,%.1f,%.1f base=%.2f t0=%d\n",m,cnt[m],(int)mats[m][M_FLAGS],mats[m][M_ER],mats[m][M_EG],mats[m][M_EB],mats[m][M_BR],(int)mats[m][M_T0]);}
    downsample(OW,OH,iwo);dof_pass(OW,OH,iwo);bloom_pass(OW,OH);if(getenv("NOBLOOM"))memset(bloomb,0,(size_t)OW*OH*12);if(getenv("NODOF")){}finish(OW,OH,out,fr);fwrite(out,1,(size_t)OW*OH*3,stdout);
    fprintf(stderr,"frame %d  %.2fs  extra v%d t%d\n",fr,omp_get_wtime()-t0,extra_v,extra_t);}
  fflush(stdout);return 0;
}
