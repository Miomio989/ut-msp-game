import numpy as np, json, sys
def parse(path):
    L=open(path,encoding='utf8',errors='replace').read().split('\n'); L=[l.rstrip('\r') for l in L]
    nb=int(L[0].split()[0]); bones=[]
    for i in range(nb):
        nm=L[1+i*3].strip(); par=int(L[2+i*3].split()[0]); p=[float(x) for x in L[3+i*3].split()[:3]]
        bones.append((nm,par,p))
    i=1+nb*3; nm=int(L[i].split()[0]); i+=1; meshes=[]
    for m in range(nm):
        name=L[i].strip(); uvl=int(L[i+1].split()[0]); nt=int(L[i+2].split()[0]); i+=3
        tex=[]
        for t in range(nt): tex.append(L[i].strip()); i+=2
        nv=int(L[i].split()[0]); i+=1
        P=np.zeros((nv,3),np.float32);N=np.zeros((nv,3),np.float32);UV=np.zeros((nv,2),np.float32)
        C=np.zeros((nv,4),np.float32); BI=np.zeros((nv,4),np.uint16); BW=np.zeros((nv,4),np.float32)
        for v in range(nv):
            P[v]=[float(x) for x in L[i].split()[:3]]; N[v]=[float(x) for x in L[i+1].split()[:3]]
            C[v]=[float(x) for x in L[i+2].split()[:4]]; UV[v]=[float(x) for x in L[i+3].split()[:2]]
            k=i+3+uvl
            idx=[int(float(x)) for x in L[k].split()]; w=[float(x) for x in L[k+1].split()]
            BI[v,:len(idx[:4])]=idx[:4]; BW[v,:len(w[:4])]=w[:4]
            i=k+2
        nf=int(L[i].split()[0]); i+=1
        F=np.array([[int(x) for x in L[i+f].split()[:3]] for f in range(nf)],np.uint32).reshape(-1,3); i+=nf
        meshes.append(dict(name=name,tex=tex,P=P,N=N,UV=UV,C=C,BI=BI,BW=BW,F=F))
    return bones,meshes
if __name__=='__main__':
    b,m=parse(sys.argv[1])
    for k,x in enumerate(m): print(k,x['name'],x['tex'],len(x['P']),len(x['F']), 'y[%.2f,%.2f]'%(x['P'][:,1].min(),x['P'][:,1].max()) if len(x['P']) else '')
