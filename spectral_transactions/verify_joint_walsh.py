"""SGTT: controlled signed permutations on the recovered BD wire.
Python 3.10+, NumPy. All equalities/inequalities below use integers or fractions.
The AC,CE router and gate fixtures are adapted from verify_crossed_gates.py.
This script is self-contained. No claims about the unrestricted optimal k.
"""
from itertools import combinations, product
from collections import defaultdict
from fractions import Fraction as F
from math import comb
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

def controlled(gates,L,rotate):
    # B and C use the same signed cyclic shift. j is the common value
    # of BC and CD selected at C. D forwards the CD label.
    d=len(gates[0][0])
    P=1<<(d-1).bit_length()
    cycle=d*P
    verify(cycle<=L and L&(L-1)==0)
    eye=np.eye(d,dtype=object)
    total=np.zeros((L,d,d),dtype=object)
    post=np.zeros((L,d,d),dtype=object)
    energy=diag=off=F(0)
    for b,c in gates:
        block=[]
        for j in range(L):
            shift=(j//P)%d
            f=np.array([sign(i,j%P) for i in range(d)],dtype=object)
            block.append(np.outer(np.roll(b*f,shift),np.roll(c*f,shift)))
        block=np.array(block,dtype=object)
        total+=block
        # C density obtained by summing all B rows and orthogonal j.
        R=sum(Z.T@Z for Z in block)
        verify(np.array_equal(R,np.diag(np.diag(R))))
        trace=F(np.trace(R))
        verify(trace>0)
        energy+=trace
        for val in np.diag(R):
            verify(trace<=2*d*val and d*val<=2*trace)
            if L%cycle==0:
                verify(d*val==trace)
        if rotate:
            # After the same normalized Walsh on both BD endpoints,
            # the (s,t) block is the Walsh coefficient at s XOR t.
            # Evaluate each distinct coefficient once. Multiplicity L.
            for q in range(L):
                Z=sum(sign(q,j)*block[j] for j in range(L))*F(1,L)
                post[q]+=Z
                e=L*sum(F(x)**2 for x in Z.flat)
                if q==0:
                    verify(np.array_equal(Z,eye*F(1,d)))
                    diag+=e
                else:
                    off+=e
    verify(all(np.array_equal(A,eye) for A in total))
    expected=sum(F(b@b)*F(c@c) for b,c in gates)/d
    verify(energy==expected*d*L)
    if rotate:
        verify(np.array_equal(post[0],eye) and not np.any(post[1:]))
        verify(diag+off==energy and diag==L)
    return expected

def trial(n,m,scheme):
    L=2**(n+1)
    N,d,k0=ae(n,m,L)
    gates=gate(d,scheme)
    rotate=d&(d-1)==0
    e=controlled(gates,L,rotate)
    if scheme=="mobius":
        verify(e==F(sum(3**j.bit_count() for j in range(d)),d))
    if scheme=="paper":
        verify(e==F(5,2))
    if rotate:
        print("matched/off",F(1,d),e-F(1,d))
    print((n,m,scheme),"N,d,L",N,d,L,"k",len(gates)*k0,"E",e,"all C ranks",d)
    return N*d*L**2

def tilted(d,L,alpha):
    # P coordinates before truncation. Rotation J maps e0 to e1, e1 to -e0.
    P=1<<(d-1).bit_length()
    verify(P<=L and L%P==0 and d>=2)
    eye=np.eye(d,dtype=object)
    bank=np.eye(P,dtype=object)[:,:d]
    total=np.zeros((L,d,d),dtype=object)
    orig=remain=F(0)
    D=d-d%2
    for s in range(P//2):
        K=np.zeros((d,d),dtype=object)
        for p in range(d//2):
            K[2*p,2*p+1]=sign(s,p)
            K[2*p+1,2*p]=-sign(s,p)
        for sigma in (1,-1):
            blocks=[]
            for j in range(L):
                p=(s+(j//2))%(P//2)
                u,v=bank[2*p],bank[2*p+1]
                if j%2:
                    u,v=v,-u
                a=alpha*sign(s,p)
                Z=np.outer(u,u+a*v) if sigma==1 else np.outer(v-a*u,v)
                blocks.append(Z)
                total[j]+=Z
            # Projection onto the normalized BD pair gives sqrt(L) * R.
            R=sum(blocks)*F(1,L)
            verify(np.array_equal(R,(eye+sigma*alpha*K)*F(1,P)))
            gram=R.T@R
            target=np.diag([F(1+alpha**2,P**2)]*D+[F(1,P**2)]*(d-D))
            verify(np.array_equal(gram,target))
            raw=sum(sum(x*x for x in Z.flat) for Z in blocks)
            keep=L*np.trace(gram)
            verify(raw==P*keep)
            orig+=raw
            remain+=keep
    verify(all(np.array_equal(Z,eye) for Z in total))
    E=orig/(L*d)
    EB=remain/(L*d)
    verify(E==1+F(D,d)*alpha**2 and EB*P==E)
    return E,EB

def full_projection(n,m,a):
    L=2**(n+1)
    N,d,k0=ae(n,m,L)
    P=1<<(d-1).bit_length()
    E,EB=tilted(d,L,a)
    size=len(progression_free(L-N+1))
    parts=[min(size,L-i) for i in range(0,L,size)]
    beta=F(sum(b*b for b in parts),L*L)
    # Independent entry calculation of the AE contraction on each block.
    coeff=sum(F(sum(int(i in b) for i in range(L)),L)**2
              for b in [range(j,min(L,j+size)) for j in range(0,L,size)])
    verify(beta==coeff and len(parts)==k0 and beta*k0>=1)
    print("tilt",n,m,"d",d,"a",a,"branches",k0*P,"E",E,"BD",EB,
          "both",beta*EB,"C rank after both",d,"AE blocks",parts)

if __name__=="__main__":
    for n,m in [(3,1),(4,1),(5,1),(5,2),(6,2),(7,2),(7,3)]:
        full_projection(n,m,4)
    size=sum(trial(n,m,"mobius") for n,m in [(3,1),(4,1),(4,2),(5,1),(5,2),(6,2)])
    size+=trial(5,1,"paper")+trial(5,1,"basis")
    print("total nonzero target entries certified via AE and BD factors",size)
    print("PASS")

