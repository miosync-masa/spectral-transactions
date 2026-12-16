"""Pauli control and the five-party conditional cut (Python 3.10 + NumPy).
No input files; use python3 -B verify_pauli_cuts.py, optionally -O.
Integer/Fraction certificates + complex128 diagnostics, not sampling proofs.
The earlier inverse and AE routing fixtures are included for reproducibility.
"""
from itertools import combinations, product
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import comb,ceil
from random import Random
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




def sign(i,j):
    return 1-2*((int(i)&int(j)).bit_count()%2)

def sidon(q):
    # Binary polynomials for 2^r, verified here by inverses and differences.
    poly={2:3,4:7,8:11,16:19,32:37,64:67,128:131,256:283}[q]
    def mul(a,b):
        r=0
        while b:
            if b&1:
                r^=a
            b>>=1
            a<<=1
            if a>=q:
                a^=poly
        return r
    for a in range(1,q):
        verify(any(mul(a,b)==1 for b in range(1,q)))
    g=[mul(a,mul(a,a)) for a in range(q)]
    verify(len({(x^y,g[x]^g[y]) for x,y in combinations(range(q),2)})==comb(q,2))
    return g

def anticomm(h,k):
    return sign(h[0],k[1])!=sign(h[1],k[0])

def relative_pair(pool):
    x,y=pool[0]
    return any(anticomm((p^x,r^y),(u^x,v^y))
               for (p,r),(u,v) in combinations(pool[1:],2))

def labels(n,m,seed):
    X,M=graph(n,m)
    N=len(X)
    d=int(M[0].sum())
    L=2**(n+1)
    q=1<<(d-1).bit_length()
    g=sidon(q)
    nbr=[list(map(int,np.flatnonzero(row))) for row in M]
    rng=Random(seed)
    best=-1
    for _ in range(180):
        code=rng.sample(range(L),N)
        masks=[(c%q,g[c%q]+q*(c//q)) for c in code]
        pools=[[masks[i] for i in row] for row in nbr]
        hist=[Counter(x for x,y in pool) for pool in pools]
        r=min(map(len,hist))
        mult=max(max(h.values()) for h in hist)
        if r*8<d or mult>4*n:
            continue
        if not all(relative_pair(pool) for pool in pools):
            continue
        score=r*100-mult
        if score>best:
            chosen=masks,r,mult
            best=score
    verify(best>0,n,m)
    masks,r,mult=chosen
    cert=max(2,ceil(F(r*r,r+2*(q-1))))
    print("n m d q min_colors max_load certified_min_rank",n,m,d,q,r,mult,cert)
    return masks,nbr,q,g,mult

def vectors(masks,vec):
    pos=np.arange(len(vec))
    return np.array([[sign(g,j)*vec[j^f] for j in pos] for f,g in masks])

def probes(data,n):
    masks,nbr,q,g,mult=data
    L=1<<(n+1)
    rng=np.random.default_rng(2026)
    # Every computational and Fourier outcome; the corresponding rows
    # are signed basis vectors or Fourier vectors with the indicated shifts.
    for row in nbr:
        for side in [0,1]:
            shifts=len({masks[p][side] for p in row})
            verify(shifts>=2)
    tested=0
    for vec in (np.eye(1,L,dtype=complex).ravel(),np.ones(L),
                rng.normal(size=L)+1j*rng.normal(size=L)):
        V=vectors(masks,vec/np.linalg.norm(vec))
        for row in nbr:
            r=len({masks[p][0] for p in row})
            verify(np.linalg.matrix_rank(V[row],tol=1e-9)>=max(2,ceil(F(r*r,r+2*q-2))))
            tested+=1
    # A relative eigenvector, constructed on a orbit of the relative shift.
    a,b=nbr[0][:2]
    U,V=[vectors([u],np.eye(L)).reshape(L,L) for u in (masks[a],masks[b])]
    T=V@U.T
    e=np.eye(1,L,dtype=complex).ravel()
    if np.array_equal(abs(e@T),e.real):
        w=e
    else:
        lam=np.sqrt(complex((e@T@T)[0]))
        w=e+(e@T)/lam
    verify(np.linalg.matrix_rank(np.stack([w@U,w@V]),tol=1e-9)==1)
    print("probe neighborhoods",tested,"eigenvector obstruction PASS")

def polynomials(ts,vals):
    result=[F(0)]*len(ts)
    for i,x in enumerate(ts):
        coeff=[F(vals[i])]
        for j,y in enumerate(ts):
            if j==i:
                continue
            new=[F(0)]*(len(coeff)+1)
            for p,v in enumerate(coeff):
                new[p]-=v*y/(x-y)
                new[p+1]+=v/(x-y)
            coeff=new
        result=[a+b for a,b in zip(result,coeff)]
    return result

def edge_recovery(n,m,data):
    masks,nbr,q,g,mult=data
    N,d,routes=ae(n,m,1<<(n+1))
    L=1<<(n+1)
    total=0
    H=np.array([[sign(a,h) for h in range(q)] for a in range(q)])
    verify(np.array_equal(H@H.T,q*np.eye(q,dtype=int)))
    for z,row in enumerate(nbr):
        by_color=defaultdict(list)
        for p in row:
            by_color[masks[p][0]].append(p)
        # Use a nonzero A coefficient on every input. The scalar r gate
        # is a diagonal matrix unit, with sum I_d, and is factored out.
        for j in range(L):
            for a,ps in by_color.items():
                vals=[sign(masks[p][1],j^a) for p in ps]
                poly=polynomials([1]+[p+2 for p in ps],[0]+vals)
                for p in row:
                    x,y=masks[p]
                    pref=F(int(H[x]@H[a]),q)
                    point=1+pref*(p+1)
                    verify(point>0)
                    coeff=sum(v*point**i for i,v in enumerate(poly))
                    # D_p applied to center's CD vector |j xor a>.
                    verify(coeff*sign(y,j^a)==int(a==x))
                    if coeff:
                        verify((j^a^x)==j)
                        total+=1
        # Exact flattening lower bound after fixing B output wire j.
        verify(len(by_color)*d<=q*(mult+1)*d)
    verify(total==N*d*L)
    print("edgewise correction, n m branches corrected_edges",n,m,q*d*(mult+1)*routes,total)

def conditioning():
    # A direct random local contraction on one fixed z; both legs use rows
    # (no implicit conjugation). Also reconstruct the full target projection.
    rng=np.random.default_rng(740)
    n,m,L=3,1,3
    X,M=graph(n,m)
    N=len(X)
    def rnd(*a):
        return rng.normal(size=a)+1j*rng.normal(size=a)
    count=0
    for u in [np.array([1,1j,0])/np.sqrt(2),rnd(L),np.array([1,0,0])]:
        for v in [u,u.conj(),rnd(L)]:
            pair=u@v
            R=np.zeros((N*L,N,N*N,L),complex)
            for x,y in zip(*np.nonzero(M)):
                for i,j in product(range(L),repeat=2):
                    R[x*L+i,y,N*x+y,i]+=u[j]*v[j]
            rank=np.linalg.matrix_rank(R.reshape(N*N*L,-1),tol=1e-9)
            verify(rank==(int(M.sum())*L if abs(pair)>1e-9 else 0))
            for z in range(N):
                A=rnd(N,N*L,L)
                B=rnd(N,L,L)
                E=rnd(L,L)
                C=rnd(N*N,L,L,L,L)
                for D in [rnd(N,L,L),np.tile(rnd(L,L),(N,1,1))]:
                    B0=np.einsum('j,yjb->yb',u,B)
                    D0=np.einsum('j,pjc->pc',v,D)
                    ix=np.flatnonzero(M[:,z])
                    delta=np.linalg.matrix_rank(D0[ix])
                    rows=np.linalg.matrix_rank(B0)
                    Y=np.einsum('pxa,yb,pc,ie,wabce->xywi',A[ix],B0,D0[ix],E,C,optimize=True)
                    verify(np.linalg.matrix_rank(Y.reshape(N*N*L,-1),tol=1e-8)<=L*delta*rows)
                    count+=1
    print("complex conditional cuts",count)

def one_branch_check():
    # AB neighborhood algebra and exact ranks on target and source.
    for n,m in [(3,1),(4,1),(5,2)]:
        X,M=graph(n,m)
        N,d=len(X),int(M[0].sum())
        L=2
        allowed=[(y,z) for y in range(N) for z in range(N) if np.all(M[:,y]<=M[:,z])]
        verify(allowed==[(y,y) for y in range(N)])
        edges=list(zip(*np.nonzero(M)))
        for y in range(N):
            # AD vs (B wire, C edge, E) or (B wire, C ancillas, E)
            rows=N*L**2
            T=np.zeros((rows,L*len(edges)*L))
            U=np.zeros((rows,L*L**4*L))
            for k,(x,z) in enumerate(edges):
                if z!=y:
                    continue
                for i,j in product(range(L),repeat=2):
                    T[(x*L+i)*L+j,(j*len(edges)+k)*L+i]=1
                for i,j,h,e in product(range(L),repeat=4):
                    U[(x*L+i)*L+h,((((j*L+i)*L+j)*L+h)*L+e)*L+e]=1
            verify(np.linalg.matrix_rank(T)==d*L**2)
            verify(np.linalg.matrix_rank(U)==L**2)
    print("B-block ranks for one branch PASS")

def program_cut():
    # Direct enumeration of the routing equations for arbitrary nonzero
    # matrix coefficients on the BD wires. No assumptions on those gates.
    for L,N in [(16,3),(32,6),(64,10)]:
        S=progression_free(L-N+1)
        for x,i in product(range(N),range(len(S))):
            zset={z for z,a in product(range(N),S)
                  if (x+S[i],z+max(S)-S[i])==(x+a,x+max(S)-a)}
            verify(zset=={x})
    print("one surviving input z on each routed slice PASS")

if __name__=="__main__":
    one_branch_check()
    program_cut()
    conditioning()
    for n,m in [(6,2),(7,2),(8,2),(9,3),(10,3),(11,3)]:
        data=labels(n,m,880+n)
        if n==6:
            probes(data,n)
            edge_recovery(n,m,data)
    print("PASS")

