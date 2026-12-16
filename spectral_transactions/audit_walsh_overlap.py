"""SGTT: crossed recovery, one-block overlap and common frame audit.
Run python3 -B audit_walsh_overlap.py (NumPy). No spectral value estimated.
Exact integer / rational combinatorics; deterministic floating checks on tiny
auxiliary dimensions L (the inequalities hold for every L)."""
from itertools import combinations
from fractions import Fraction
from math import comb, log2
import numpy as np

def check(p, *msg):
    if not p:
        raise AssertionError(msg)

def common(n,m):
    z=n-2*m
    return sum(Fraction(comb(z,j)**2*comb(m,j),comb(n-m,j))
               for j in range(min(z,m)+1))

def graph(n,m):
    X=[sum(1<<i for i in S) for S in combinations(range(n),m)]
    return np.array([[int(x&y==0) for y in X] for x in X],dtype=np.int64)

def integer_checks():
    cnt=0
    for n in range(1,101):
        for m in range(n//2+1):
            z=n-2*m
            d=comb(n-m,m)
            f=common(n,m)
            check(f<=min(comb(2*z,z),d))
            exact=sum(comb(m,j)*comb(n-m,j)*comb(n-m-j,m)**2
                      for j in range(m+1))
            check(f*d*d==exact)
            if n<=9:
                M=graph(n,m)
                check(np.all(((M@M)**2).sum(axis=1)==exact))
            cnt+=1
    print("integer codegrees",cnt)
    for n in [200,1000,10000,100000]:
        m=(n-n//100)//2
        f=common(n,m)
        ld=log2(comb(n-m,m))
        lf=log2(f.numerator)-log2(f.denominator)
        print("t=0.01",n,"log2(d)/n, log2(d/F)/4n",
              "%.8f"%(ld/n),"%.8f"%((ld-lf)/(4*n)))

def adj(a):
    return a.conj().T

def frame(rows,cols,rng):
    return np.linalg.qr(rng.normal(size=(rows,cols))+1j*rng.normal(size=(rows,cols)), mode="reduced")[0]

def numerical(n,m,L,rng):
    M=graph(n,m)
    N=len(M)
    d=int(M[0].sum())
    f=float(common(n,m))
    edges=list(zip(*np.nonzero(M)))
    # row AD=(x,i,j), column B,CE=(y,j',edge,i')
    T=np.zeros((N*L,L,N*L,len(edges)*L))
    for edge,(x,y) in enumerate(edges):
        for i in range(L):
            for j in range(L):
                T[x*L+i,j,y*L+j,edge*L+i]=1
    check(np.sum(T*T)==N*d*L**2)
    # Conditioning on any common label covector must leave rank >=d L^2.
    for u in (np.eye(N)[0],np.ones(N),rng.normal(size=N)):
        C=np.einsum("y,ajyke->ajke",u,T.reshape(N*L,L,N,L,-1))
        actual=np.linalg.matrix_rank(C.reshape(N*L**2,-1))
        check(actual==np.count_nonzero(M@(u!=0).astype(int))*L**2>=d*L**2)
    for mode in ("dense","flat","fixed","swap","walsh"):
        if mode=="walsh":
            Q=np.vstack([(-1)**(y.bit_count()%2)*np.eye(L) for y in range(N)])/np.sqrt(N)
        S=frame(N*L,d*L,rng)
        if mode=="dense":
            Q=frame(N*L,L,rng)
        if mode=="flat":
            Q=np.vstack([frame(L,L,rng) for _ in range(N)])/np.sqrt(N)
        if mode=="fixed":
            Q=np.eye(N*L,L)
            S=np.eye(N*L)[:,np.repeat(M[:,0]>0,L)]
        if mode=="swap":
            Q=np.eye(N*L)[:,np.arange(L)*L]
        # Direct projection vs analytical reduced operator.
        B=np.einsum("bk,ajbe->ajke",Q.conj(),T)
        F=np.einsum("au,ajke->ujke",S.conj(),B).reshape(d*L**2,-1)
        R=np.zeros((N*L**2,N*L**2),complex)
        blocks=Q.reshape(N,L,L)
        H=[(b@adj(b)).T for b in blocks]  # B is paired with D
        for x in range(N):
            rx=sum(M[x,y]*H[y] for y in range(N))
            sl=slice(x*L**2,(x+1)*L**2)
            R[sl,sl]=np.kron(np.eye(L),rx)
        V=np.kron(S,np.eye(L))
        P=V@adj(V)
        red=adj(V)@R@V
        check(np.max(abs(F@adj(F)-red))<1e-10,mode)
        s=(np.diag(S@adj(S)).real.reshape(N,L).sum(axis=1)/L)
        w=M@np.diag(s)@M
        u=np.sqrt([np.trace(b).real/L for b in H])
        top=np.linalg.eigvalsh(red)[-L**2:].sum()
        chain=[(top/L)**2,np.trace(red@red).real,np.trace(P@R@R).real,
               L**2*(u@w@u),L**2*np.linalg.norm(w),L**2*np.sqrt(d**3*f)]
        check(all(a<=b+1e-8 for a,b in zip(chain,chain[1:])),mode,chain)
        check(top/(d*L**2)<=(f/d)**0.25+1e-10)
        if mode in ("flat","walsh"):
            check(abs(top/(d*L**2)-1/N)<1e-10)
    return 5

def gate_energy():
    # Data from miosync-masa/walsh-duality verify_walsh_duality.py main().
    # The total over pairs is independent of the ordering of cosets.
    def leaders(M,A,B):
        shifts={0}
        for a in A:
            shifts |= {a^b for b in shifts}
        return sorted({min((v^s for s in shifts),key=lambda x:(x.bit_count(),x))
                       for v in range(1<<M) if all((v&b).bit_count()%2==0 for b in B)})
    def verify(X,Y,M,wires):
        N=len(X)
        check(len(Y)==N)
        left=[sum(x&j==j for x in X) for j in range(1<<M)]
        right=[sum(y&j==j for y in Y) for j in range(1<<M)]
        check(sum(a+b for a,b in zip(left,right) if a*b)==wires)
        H=np.array([[(-1)**((x&y).bit_count()) for y in Y] for x in X])
        check(np.array_equal(H@H.T,N*np.eye(N,dtype=int)))
        G=sum(a*b*4**j.bit_count() for j,(a,b) in enumerate(zip(left,right)))
        check(G==sum(5**((x&y).bit_count()) for x in X for y in Y))
        print("Walsh N, wires, gate energy, ordinary encoding",N,wires,Fraction(G,N*N),N)
    verify([0,4,2,1],[0,5,3,6],3,17)
    for M,A,B,w in [(8,[85,51],[60,170],184),(10,[31,224],[99,780],1324)]:
        verify(leaders(M,A,B),leaders(M,B,A),M,w)


if __name__=="__main__":
    gate_energy()
    integer_checks()
    rng=np.random.default_rng(22028)
    print("projected blocks",sum(numerical(n,m,L,rng)
        for n,m in [(3,1),(4,1),(4,2),(5,2),(6,2)] for L in (2,3)))
    print("PASS")

