"""Independent SGTT audit. Run with Python >=3.10 and numpy, optionally -O.
All gate contractions/inverses use exact arithmetic. Projection tests use complex128.
No price, free recovery exponent or priority claim is inferred from these tests.
"""
from itertools import combinations, product
from collections import defaultdict
from fractions import Fraction as F
from math import comb, log2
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

def gate(d,scheme):
    if scheme=="basis":
        return [(np.eye(d,dtype=int)[j],np.eye(d,dtype=int)[j]) for j in range(d)]
    if scheme=="mobius":
        return [(np.array([int(x&j==j) for x in range(d)]),
                 np.array([int(y&j==y)*(-1)**((y^j).bit_count()) for y in range(d)]))
                for j in range(d)]
    # The actual 17-wire example from miosync-masa/walsh-duality.
    verify(scheme=="paper" and d==4)
    X,Y=[0,4,2,1],[0,5,3,6]
    H=np.array([[(-1)**((x&y).bit_count()) for y in Y] for x in X])
    verify(np.array_equal(H@H.T,4*np.eye(4)))
    gates=[]
    for j in range(8):
        b=np.array([int(x&j==j) for x in X])
        v=np.array([int(y&j==j) for y in Y])
        c=(H@v).astype(object)*F((-2)**j.bit_count(),4)
        if b.any() and c.any():
            gates.append((b,c))
    return gates

def progression_free(size):
    S=[]
    for x in range(size):
        if not any(2*b-x in S for b in S):
            S.append(x)
    verify(all(a==b or a+b!=2*c for a,b,c in product(S,repeat=3)))
    return S

def routing(n,m,L,scheme):
    M,B=inverse(n,m)
    N=len(M)
    d=int(M[0].sum())
    nbr=[list(np.flatnonzero(row)) for row in M]
    gates=gate(d,scheme)
    verify(np.array_equal(sum(np.outer(b,c) for b,c in gates),np.eye(d,dtype=int)))
    S=progression_free(L-N+1)
    w=len(S)
    blocks=(L+w-1)//w
    # AC index u=z+s. CE index v=z+(max S)-s'. C knows u,v only.
    # D forwards the CD index. B forwards the BC index with gate b.
    # C checks these indices are equal, so the full BD identity factors out.
    # Output here is keyed by (A label,A index,B label,C edge,E index).
    center={}
    for z,s in product(range(N),S):
        key=(z+s,z+max(S)-s)
        verify(key not in center and max(key)<L)
        center[key]=z
    total=defaultdict(F)
    energy=F(0)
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
            for b,c in gates:
                for (x,i,ell,e),coef in core.items():
                    for k,l in product(range(d),repeat=2):
                        val=coef*int(b[k])*F(c[l])
                        if val:
                            total[x,i,nbr[z][k],(ell,nbr[ell][l]),e]+=val
                            energy+=val*val
    out={key:a for key,a in total.items() if a}
    verify(out=={(x,i,y,(x,y),i):1 for x in range(N) for y in nbr[x] for i in range(L)})
    E=energy/(N*d*L)
    ref={"basis":F(1),"mobius":F(sum(3**i.bit_count() for i in range(d)),d),"paper":F(5,2)}
    verify(E==ref[scheme],E)
    print("exact",n,m,L,scheme,"d",d,"gates",len(gates),"k",blocks*len(gates),"energy",E)
    return len(out)*L

def H(t):
    return -t*log2(t)-(1-t)*log2(1-t) if 0<t<1 else 0.

def tests(n,m,L,rng):
    X,M=graph(n,m)
    N=len(X)
    d=int(M[0].sum())
    t=(n-2*m)/n
    gamma=t+(1-t)*H(t/(2*(1-t))) if 0<t<=.5 else None
    f=sum(int(i)**2 for i in (M@M)[0])/d**2
    bound=(d**3*f)**.25
    # Independently form the A,D,B vs C,E matrix and project it.
    T=np.zeros((N*L,L,N*L,N*d,L))
    for edge,(x,y) in enumerate(zip(*np.nonzero(M))):
        for i,j in product(range(L),repeat=2):
            T[x*L+i,j,y*L+j,edge,i]=1
    def frame(a,b):
        return np.linalg.qr(rng.standard_normal((a,b))+1j*rng.standard_normal((a,b)))[0]
    for rep in range(6):
        A=frame(N*L,d*L)
        V=np.kron(A,np.eye(L))@frame(d*L**2,L**2)
        B=frame(N*L,L)
        P=(V@V.conj().T).reshape(N,L,L,N,L,L)
        Q=(B@B.conj().T).reshape(N,L,N,L)
        Px=np.einsum("xijxik->xjk",P)/L
        Hy=np.einsum("ykyj->yjk",Q)
        s=(abs(A.reshape(N,L,-1))**2).sum(axis=(1,2))/L
        a=np.trace(Px,axis1=1,axis2=2).real/L
        b=np.trace(Hy,axis1=1,axis2=2).real/L
        verify(abs(s.sum()-d)<1e-9 and abs(a.sum()-1)<1e-9 and abs(b.sum()-1)<1e-9)
        direct=V.conj().T@T.reshape(N*L**2,-1)
        direct=np.einsum("bq,rbw->rqw",B.conj(),direct.reshape(L**2,N*L,-1))
        obs=np.linalg.norm(direct)**2/L**2
        terms=np.einsum("xjk,ykj->xy",Px,Hy).real/L
        verify(abs(obs-(terms*M).sum())<1e-9)
        cap=np.minimum(a[:,None],np.outer(s,b))
        verify(np.max(terms-cap)<1e-9)
        W=float((M*cap).sum())
        chain=[obs,W,np.linalg.norm(np.sqrt(s)*(M@np.sqrt(b))),bound]
        verify(all(x<=y+1e-9 for x,y in zip(chain,chain[1:])))
        if gamma is not None:
            verify(W<=2**(gamma*n)+1e-9)
        thresholds=sorted([0.,*(a/s),*b])
        area=sum((hi-lo)*((s*(a/s>=hi))@M@(b>=hi)) for lo,hi in zip(thresholds,thresholds[1:]))
        verify(abs(area-W)<1e-9)
    return 6

if __name__=="__main__":
    for n in range(1,9):
        for m in range(n//2+1):
            inverse(n,m)
    print("rational inverse matrices",sum(n//2+1 for n in range(1,9)))
    rng=np.random.default_rng(282930)
    print("complex projections",sum(tests(n,m,L,rng) for n,m in [(3,1),(4,1),(4,2),(5,2),(6,2)] for L in [2,3]))
    cnt=sum(routing(n,m,L,scheme) for n,m,L in [(3,1,16),(4,2,32),(5,1,64),(5,2,16),(6,2,22)] for scheme in ["basis","mobius"])
    cnt+=routing(5,1,64,"paper")
    print("recovered entries incl. BD",cnt)
    for t in [0.01,0.001,1e-4,1e-6]:
        c=(1+t)/2*H(2*t/(1+t))
        gamma=t+(1-t)*H(t/(2*(1-t)))
        print("t,old coarse,new,c",t,(c-2*t)/4,c-gamma,c)
    print("PASS")

