"""SGTT Walsh transfer / inverse-entry Cauchy control. Python 3.10+, NumPy.
Self-contained. Exact integer Walsh tests and rational AP router; complex128
for Cauchy roots of unity. No large matrix-multiplication conjecture used.
"""
from itertools import combinations, product
from math import comb, lcm
from fractions import Fraction as F
from collections import defaultdict
import numpy as np

def verify(ok,*data):
    if not ok:
        raise AssertionError(data)

def graph(n,m):
    words=[sum(1<<i for i in a) for a in combinations(range(n),m)]
    M=np.array([[int(x&y==0) for y in words] for x in words])
    return words,M

def inverse(n,m):
    X,M=graph(n,m)
    h=n-2*m
    d=comb(n-m,m)
    vals=[F(1,d)]+[F((-1)**j*comb(h+j-1,j),d*comb(m,j)) for j in range(1,m+1)]
    verify(max(map(abs,vals))<=1)
    B=np.array([[vals[(x&y).bit_count()] for y in X] for x in X],dtype=object)
    verify(np.array_equal(M@B,np.eye(len(X),dtype=int)))
    return M,B

def progression_free(size):
    S=[]
    for x in range(size):
        if not any(2*b-x in S for b in S):
            S.append(x)
    verify(all(a==b or a+b!=2*c for a,b,c in product(S,repeat=3)))
    return S


def ae(n,m,L):
    M,B=inverse(n,m)
    N=len(M)
    nbr=[list(np.flatnonzero(row)) for row in M]
    S=progression_free(L-N+1)
    w=len(S)
    seen=set()
    center={}
    for z,s in product(range(N),S):
        key=(z+s,z+max(S)-s)
        verify(key not in center and max(key)<L)
        center[key]=z
    for off in range(0,L,w):
        sub=S[:L-off]
        # Explicit A_{p,u} = sum_x B[p,x] A'_{x,u}, contracted with all p~z.
        # Every coefficient in A has absolute value <=1.
        A=defaultdict(list)
        for p,x in product(range(N),repeat=2):
            for r,s in enumerate(sub):
                A[p,x+s].append((x,off+r,B[p,x]))
        for z in range(N):
            core=defaultdict(F)
            for p in nbr[z]:
                for r,s in enumerate(sub):
                    v=z+max(S)-s
                    for u in range(L):
                        if (u,v) not in center:
                            continue
                        ell=center[u,v]
                        for x,i,coef in A[p,u]:
                            core[x,i,ell,off+r]+=coef
            core={key:a for key,a in core.items() if a}
            verify(core=={(z,off+r,z,off+r):1 for r in range(len(sub))})
            for x,i,ell,e in core:
                verify((x,i) not in seen)
                seen.add((x,i))
    verify(len(seen)==N*L)
    return N,len(nbr[0]),(L+w-1)//w

def sign(x,r):
    return (-1)**((x&r).bit_count()&1)



def chi(p,j):
    return (-1)**((p&j).bit_count()&1)

def features(n,ell):
    # H is split into U (up to floor(ell/2) elements) and V with a degree tag.
    idx={}
    for h in range(ell+1):
        for subset in combinations(range(n),h):
            a=sum(1<<i for i in subset[:ell//2])
            b=sum(1<<i for i in subset[ell//2:])
            idx[a,b,h]=a|b
    U=sorted({a for a,b,h in idx})
    V=sorted({(b,h) for a,b,h in idx})
    return idx,U,V

def coefficient(ell,b,h,alpha):
    if h>b:
        return 0
    return (-1)**h*sum((-2*alpha)**a*comb(b-h,a-h) for a in range(h,min(b,ell)+1))

def block7(r,d,s):
    # Bilinear forms in vec(X), vec(Y), vec(F), row-major, for <F,XY>.
    forms=[
        ([1,0,0,1],[1,0,0,1],[1,0,0,1]),
        ([0,0,1,1],[1,0,0,0],[0,0,1,-1]),
        ([1,0,0,0],[0,1,0,-1],[0,1,0,1]),
        ([0,0,0,1],[-1,0,1,0],[1,0,1,0]),
        ([1,1,0,0],[0,0,0,1],[-1,1,0,0]),
        ([-1,0,1,0],[1,1,0,0],[0,0,0,1]),
        ([0,1,0,-1],[0,0,1,1],[1,0,0,0])]
    def insert(m,n,i,j,vals):
        a=np.zeros((m+1,n+1),dtype=np.int64)
        a[i:i+2,j:j+2]=np.array(vals).reshape(2,2)
        return a[:m,:n]
    out=[]
    for i,k,j in product(range(0,r,2),range(0,d,2),range(0,s,2)):
        for x,y,f in forms:
            u,v,w=insert(r,d,i,k,x),insert(d,s,k,j,y),insert(r,s,i,j,f)
            if u.any() and v.any() and w.any():
                out.append((u,v,w))
    return (np.stack(q) for q in zip(*out))

def walsh(n,m):
    X,M=graph(n,m)
    N=len(X)
    d=int(M[0].sum())
    ell=n-2*m
    L=2**(n+1)
    idx,U,V=features(n,ell)
    left,right,W=block7(len(U),d,len(V))
    feature=np.array([[[int((a,b,h) in idx and (a|b)&p==a|b)
                        for b,h in V] for a in U] for p in X])
    A=np.einsum('guv,puv->gp',W,feature)
    live=A.any(axis=1)
    A,left,right=A[live],left[live],right[live]
    ident=np.eye(d,dtype=np.int64)
    M0,Minv=inverse(n,m)
    verify(np.array_equal(M,M0))
    chars=np.array([[chi(p,j) for j in range(L)] for p in X])
    verify(np.array_equal(chars@chars.T,L*np.eye(N,dtype=int)))
    den=lcm(*(x.denominator for x in Minv.flat))
    numer=np.array(Minv*den,dtype=np.int64)
    if 0<m<n-m:
        U0=chars[M[:,0]==1,:]
        verify(len({tuple(u*u[0]) for u in U0.T})==2**(n-m-1))
    # Form the local B and C vectors. Before A's inverse the (p,z)
    # coefficient must be the identity for every one of the d edges of z.
    tested=0
    for j in range(L):
        C=np.einsum('guh,u->gh',left,[int((a&j)==a) for a in U])
        restored=np.zeros((N,N,d,d),dtype=np.int64)
        for z,word in enumerate(X):
            base=((1<<n)-1)^word
            b=(base&j).bit_count()
            vec=[chi(base,j)*int(q&j==q)*coefficient(ell,b,h,1) for q,h in V]
            B=np.einsum('ghv,v->gh',right,vec)
            for p in np.flatnonzero(M[:,z]):
                Z=(C.T*(A[:,p]*int(chars[p,j])))@B
                verify(np.array_equal(Z,ident),n,m,j,p,z,Z)
                restored[p,z]=Z
                tested+=1
        # Every output coefficient x,z, near-neighbor pair including off-diagonals
        R=(numer@restored.reshape(N,-1)).reshape(N,N,d,d)
        verify(np.array_equal(R,den*np.eye(N,dtype=int)[:,:,None,None]*ident))
    # At alpha=0 leave D fixed, remove all positive correction degrees.
    if ell:
        j=next(1<<a for a in range(n) if not X[0]&(1<<a))
        left0=np.einsum('guh,u->gh',left,[int((a&j)==a) for a in U])
        y0=[-int(h==0) for _,h in V]
        right0=np.einsum('ghv,v->gh',right,y0)
        W0=(left0.T*(A@(M[:,0]*chars[:,j])))@right0
        verify(np.array_equal(W0.astype(object)*F(1,d),ident.astype(object)*(1-F(2*ell,n-m))))
    ae(n,m,L)
    print("Walsh", n,m,"r,s,d",len(U),len(V),d,"nonzero A forms",len(A),"edge tests",tested)
    return tested

def cauchy(n,m):
    X,M=graph(n,m)
    _,inv=inverse(n,m)
    N=len(X)
    d=int(M[0].sum())
    L=2**(n+1)
    lam=np.exp(2j*np.pi*np.arange(N)/L)
    mu=np.exp(2j*np.pi*(np.arange(L)+.5)/L)
    D=2/L/(lam[:,None]-mu[None,:])
    verify(np.max(abs(D@D.conj().T-np.eye(N)))<1e-10)
    a=lam[:,None]*(L/2)*D
    b=-mu[None,:]*(L/2)*D
    verify(np.max(abs(a+b-1))<1e-10)
    # The Cauchy filter is used in front of a standard diagonal copy, or
    # the same j-dependent gate family in both summands.
    core=np.einsum("xp,pj,pz->xzj",inv.astype(float),a+b,M)
    verify(np.max(abs(core-np.eye(N)[:,:,None]))<1e-9)
    first=M.T@a/d
    second=M.T@b/d
    verify(np.max(abs(first.real-.5))<1e-9)
    energy=np.mean(abs(first)**2+abs(second)**2)
    verify(abs(energy-L/(2*d))<1e-8)
    # In both groups use gate g -> (g+j) mod d at B and C.
    # At equal AE indices, x=z, all d C labels must survive in each gate.
    for term in [first,second]:
        for z in range(N):
            for g in range(d):
                verify(len({(g+j)%d for j in range(L) if abs(term[z,j])>1e-9})==d)
    _,_,k0=ae(n,m,L)
    print("Cauchy",n,m,"k",2*d*k0,"target coordinate energy bound",round(energy,6))
    return N*d*L**2

def full_check():
    # Independent tiny direct contraction incl. spurious cross-label AP
    # terms. No early substitution of x=z. B and C gate labels differ
    # when the router's decoded word w is not the actual input word z.
    n,m,L=3,1,16
    X,M=graph(n,m)
    _,Minv=inverse(n,m)
    N=len(M)
    nbr=[list(np.flatnonzero(row)) for row in M]
    d=len(nbr[0])
    S=progression_free(L-N+1)
    center={(x+s,x+max(S)-s):x for x in range(N) for s in S}
    for mode in ("Walsh","Cauchy"):
        for alpha in (0,1):
            out=defaultdict(complex)
            for off in range(0,L,len(S)):
                sub=S[:L-off]
                for z in range(N):
                    for p in nbr[z]:
                        for j in range(L):
                            if mode=="Walsh":
                                # Direct two-term Walsh interpolation on the
                                # m=1, ell=1 test. Incorporate D phase.
                                v=chi(X[p],j)*chi(7^X[z],j)
                                factors=(v,-2*alpha*v*((7^X[z]^X[p])&j).bit_count())
                            else:
                                lam=np.exp(2j*np.pi*p/L)
                                mu=np.exp(2j*np.pi*(j+.5)/L)
                                factors=(lam/(lam-mu),-alpha*mu/(lam-mu))
                            for g in range(d):
                                r=(g+j)%d
                                for x in range(N):
                                    for i,s in enumerate(sub):
                                        for e,h in enumerate(sub):
                                            w=center.get((x+s,z+max(S)-h))
                                            if w is not None:
                                                key=(x,off+i,nbr[z][r],j,w,nbr[w][r],j,off+e)
                                                for factor in factors:
                                                    out[key]+=factor*float(Minv[x,p])
            bad=0
            for x in range(N):
                for y in nbr[x]:
                    for i,j in product(range(L),repeat=2):
                        key=(x,i,y,j,x,y,j,i)
                        bad+=int(abs(out.pop(key,0)-1)>1e-10)
            bad+=sum(abs(x)>1e-10 for x in out.values())
            verify((bad==0)==bool(alpha))
            print("full",mode,"alpha",alpha,"incorrect coefficients",bad)

def coloring(M):
    N=len(M)
    edges=M.copy()
    result=[[] for _ in range(N)]
    for _ in range(int(M[0].sum())):
        owner={}
        def dfs(x,seen):
            for y in np.flatnonzero(edges[x]):
                if y in seen:
                    continue
                seen.add(y)
                if y not in owner or dfs(owner[y],seen):
                    owner[y]=x
                    return True
            return False
        for x in range(N):
            verify(dfs(x,set()))
        for y,x in owner.items():
            edges[x,y]=0
            result[x].append(y)
    verify(not np.any(edges))
    return result

def conditional():
    n,m,L=4,1,32
    words,M=graph(n,m)
    _,inv=inverse(n,m)
    N=len(M)
    d=int(M[0].sum())
    colors=coloring(M)
    # Cauchy matrix contracts each input p at D. Explicit rank checks
    # on one complete AE block and one gate in this small example.
    S=progression_free(L//4)
    lab=[0,1,3,5]
    center={(lab[x]+s,lab[x]+max(S)-s):x for x in range(N) for s in S}
    lam=np.exp(2j*np.pi*np.arange(N)/L)
    mu=np.exp(2j*np.pi*(np.arange(L)+.5)/L)
    phase=lam[:,None]/(lam[:,None]-mu[None,:])
    ranks=[]
    for z in range(N):
        pset=np.flatnonzero(M[:,z])
        W=inv[:,pset].astype(float)@phase[pset,:]
        # Keep only columns w=z and s'=a in the A flattening.
        low=0
        for a in S:
            rows=[x for x in range(N) if lab[z]+a-lab[x] in S]
            low+=np.linalg.matrix_rank(inv[rows,:][:,pset].astype(float))
        R=np.zeros((N*len(S),len(S)*N*L),complex)
        for x,i,e in product(range(N),range(len(S)),range(len(S))):
            w=center.get((lab[x]+S[i],lab[z]+max(S)-S[e]))
            if w is not None:
                R[x*len(S)+i,(e*N+w)*L:(e*N+w+1)*L]=W[x]
        rank=np.linalg.matrix_rank(R)
        verify(low<=rank<=min(N*len(S),d*L),low,rank)
        ranks.append((low,rank))
    for p,j in product(range(N),range(L)):
        verify(len({colors[z][j%d] for z in np.flatnonzero(M[p])})==d)
    print("conditional A minors/full ranks",ranks,"B isolated pivots per p",d*L)
    
if __name__=="__main__":
    conditional()
    full_check()
    print("Walsh edges total",sum(walsh(*t) for t in [(2,1),(3,1),(4,1),(5,1),(5,2),(6,2)]))
    print("Cauchy target entries via factorization",sum(cauchy(*t) for t in
        [(2,1),(3,1),(4,1),(5,1),(5,2),(6,2),(7,3)]))
    print("PASS")

