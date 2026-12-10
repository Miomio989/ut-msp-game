import numpy as np, pickle, sys
def parse(path):
    f=open(path,'r',encoding='utf-8',errors='replace')
    L=f.read().split('\n'); p=0
    def nxt():
        nonlocal p
        s=L[p]; p+=1; return s
    nb=int(nxt().split('#')[0])
    bones=[]
    for i in range(nb):
        name=nxt().strip(); par=int(nxt()); pos=[float(x) for x in nxt().split()]
        bones.append((name,par,pos))
    nm=int(nxt().split('#')[0]); meshes=[]
    for m in range(nm):
        name=nxt().strip(); nuv=int(nxt().split()[0]); ntex=int(nxt().split()[0])
        texs=[]
        for t in range(ntex):
            fn=nxt().strip(); uvl=int(nxt().split()[0]); texs.append((fn,uvl))
        nv=int(nxt().split()[0])
        V=np.zeros((nv,3),np.float32);N=np.zeros((nv,3),np.float32);C=np.zeros((nv,4),np.uint8)
        UV=np.zeros((nv,2),np.float32);BI=np.zeros((nv,4),np.int32);BW=np.zeros((nv,4),np.float32)
        for v in range(nv):
            V[v]=[float(x) for x in nxt().split()[:3]]
            N[v]=[float(x) for x in nxt().split()[:3]]
            C[v]=[int(float(x)) for x in nxt().split()[:4]]
            for u in range(nuv):
                s=[float(x) for x in nxt().split()[:2]]
                if u==0: UV[v]=s
            # tangents? only for some formats; peek: next line count of tokens
            ln=L[p].split()
            if len(ln)==4 and nuv>=0 and all('.' in x or 'E' in x or x.lstrip('-').isdigit() for x in ln) and False: pass
            bi=nxt().split(); bw=nxt().split()
            k=min(4,len(bi)); BI[v,:k]=[int(x) for x in bi[:k]]; BW[v,:k]=[float(x) for x in bw[:k]]
        nf=int(nxt().split()[0])
        F=np.zeros((nf,3),np.int32)
        for i in range(nf): F[i]=[int(x) for x in nxt().split()[:3]]
        meshes.append(dict(name=name,tex=texs,V=V,N=N,C=C,UV=UV,BI=BI,BW=BW,F=F))
    return bones,meshes
if __name__=='__main__':
    b,m=parse('meiko/meiko.mesh.ascii')
    pickle.dump((b,m),open('meiko.pkl','wb'))
    print(len(b),len(m))
    for i,x in enumerate(b): print(i,x[0],x[1],end=' | ')
    print()
    for i,x in enumerate(m): print(i,x['name'],len(x['V']),len(x['F']),[t[0].replace('meiko_','') for t in x['tex']][:3])
