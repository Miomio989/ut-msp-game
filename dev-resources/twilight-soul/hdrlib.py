import numpy as np, scene_a as sa
def make_hdr(cam,tgt,fov=0.6,dof=0.0,focus=10.0,up=(0,1,0),roll=0.0,expo=0.8,bloom=0.45,satur=1.1,vig=0.22,fade=1.0,grain=0.012,t=0.0,fog=0.0016,shc=(0,1,0),shr=22.0,rim=0.45,contrast=1.05,tint=(1,1,1),sun_el=0.3,sun_col=(1.6,1.4,1.2),amb=(0.28,0.36,0.6),gnd=(0.3,0.26,0.26),nl=0,skyb=0.0,skyA=0,skyB=1,skyexp=1.0,ambk=(1,1,1),shaft=0.0):
    h=np.zeros(64,np.float32); cam=np.array(cam,float); f=np.array(tgt,float)-cam; f/=np.linalg.norm(f); u=np.array(up,float)
    if roll:
        r=np.cross(f,u); r/=np.linalg.norm(r); u=u*np.cos(roll)+r*np.sin(roll)
    h[0:3]=cam;h[3:6]=f;h[6:9]=u;h[9]=fov;h[10]=focus;h[11]=dof
    h[12:15]=sa.sun_dir_el(sun_el);h[15:18]=sun_col;h[18:21]=amb;h[21:24]=gnd
    h[24]=expo;h[25]=bloom;h[26]=satur;h[27]=vig;h[28]=fade;h[29]=grain;h[30]=t;h[31]=fog;h[32:35]=shc;h[35]=shr;h[36]=rim;h[37]=contrast;h[38:41]=tint;h[42]=sa.sky_yaw()
    h[43]=nl;h[44]=skyb;h[45:48]=ambk;h[48]=skyA;h[49]=skyB;h[50]=skyexp;h[51]=shaft
    return h
