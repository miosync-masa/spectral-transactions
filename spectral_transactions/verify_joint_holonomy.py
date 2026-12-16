"""Joint contractions in the five-site recovery problem. Python 3.10+, NumPy.
Run python3 -B spectral_transactions/verify_joint_holonomy.py (also with -O).
The certificate is rational. The other checks use F_786433. Finite samples
are not a substitute for the dimension proof over C. No floating-point rank.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, isqrt
import numpy as np

F = 786433
rng = np.random.default_rng(391767)

def check(ok, *data):
    if not ok:
        raise AssertionError(data)


def mat(r, c):
    return rng.integers(0, F, size=(r,c), dtype=np.int64)


def pivots(matrix):
    a = np.array(matrix, dtype=np.int64, copy=True) % F
    r = 0
    out = []
    for j in range(a.shape[1]):
        inds = np.flatnonzero(a[r:,j])
        if not len(inds):
            continue
        h = inds[0]+r
        a[[h,r]] = a[[r,h]]
        a[r] = a[r]*pow(int(a[r,j]), -1, F) % F
        a[r+1:] = (a[r+1:]-a[r+1:,j,None]*a[r]) % F
        out.append(j)
        r += 1
    return out


def rank(a):
    return len(pivots(a))


def gl(d):
    a = mat(d,d)
    while rank(a) < d:
        a = mat(d,d)
    return a


def inverse(A):
    # Batched elimination; None means at least one matrix is singular.
    d = A.shape[-1]
    a = np.array(A, copy=True).reshape(-1,d,d) % F
    w = np.concatenate([a,np.broadcast_to(np.eye(d,dtype=np.int64),a.shape)],2)
    for j in range(d):
        bad = np.flatnonzero(w[:,j,j] == 0)
        if len(bad):
            ok = w[bad,j:,j] != 0
            if not ok.any(axis=1).all():
                return None
            i = j+np.argmax(ok,axis=1)
            w[bad,i], w[bad,j] = w[bad,j].copy(), w[bad,i].copy()
        f = w[:,j,j].copy()
        z = np.ones_like(f)
        e = F-2
        while e:
            if e & 1:
                z = z*f % F
            f = f*f % F
            e //= 2
        w[:,j] = w[:,j]*z[:,None] % F
        coeff = w[:,:,j].copy()
        coeff[:,j] = 0
        w = (w-coeff[:,:,None]*w[:,j:j+1,:]) % F
    return w[:,:,d:].reshape(A.shape)


def edges(n,m):
    W = list(map(set,combinations(range(n),m)))
    return [(i,j) for i,x in enumerate(W) for j,y in enumerate(W) if not x & y]


def margins(n, m, k, total, j=None):
    """Exclude sum <= total if both endpoint gaps are positive (T=total/k)."""
    N, d, L = comb(n,m), comb(n-m,m), 2**(n+1)
    if j is None:
        j = N*d
    T = Q(total,k)
    if T >= L:
        return (-1,-1)
    return tuple(k*(L-T)*(Q(d-1,2*d)*s + Q(j,d) - T)
                 - (s*(L+d-1)-2*j) for s in (Q(2*j,d), 2*j))


def lower(n,m,k):
    N,d = comb(n,m),comb(n-m,m)
    lo,hi = -1,k*N*d
    while hi-lo>1:
        mid = (lo+hi)//2
        if min(margins(n,m,k,mid))>0:
            lo = mid
        else:
            hi = mid
    return hi


def certificates():
    for n,m in [(5,1),(6,2),(7,2),(8,2),(8,3),(10,3),(12,4)]:
        N,d,L = comb(n,m),comb(n-m,m),2**(n+1)
        k = d-1
        a,b = lower(n,m,3),lower(n,m,k)
        print(f"n={n} m={m} N={N} d={d} L={L} R={N*d}: "
              f"three sum>={a}, max>={(a+2)//3}, k={k} sum>={b}")
    check(margins(6,2,3,48)==(54,1104))
    check(margins(6,2,5,102)==(Q(49,5),Q(68424,5)))
    check((lower(6,2,3),lower(6,2,5))==(49,103))
    for k,z in [(3,48),(5,102)]:
        for j in range(1,91):
            T = Q(z*j,90*k)
            check(min(margins(6,2,k,T*k,j))>0)
            for s in range(max(2,(2*j+5)//6),2*j+1):
                check(k*(128-T)*(Q(5*s,12)+Q(j,6)-T)>s*133-2*j)
    print("endpoint and all integer s checks at 90 subset sizes, k=3,5: PASS")


def leading_cover(G,X,Y,d):
    # Columns are edge vectors. Choose a separate basis of each global span
    # from actual columns, recover all coordinates in that basis.
    def data(W,side):
        I = pivots(W)
        J = pivots(W[:,I].T)
        Z = inverse(W[np.ix_(J,I)])@W[J] % F
        check(np.array_equal(W[:,I]@Z%F,W))
        lead = [int(np.flatnonzero(v)[0]) for v in Z.T]
        check(set(lead)==set(range(len(I))))
        s = 0
        for v in {h[side] for h in G}:
            H = [i for i,h in enumerate(G) if h[side]==v]
            r = rank(W[:,H])
            check(len({lead[i] for i in H})<=r)
            s += r
        return len(I),lead,s
    rx,X0,sx = data(X,0)
    ry,Y0,sy = data(Y,1)
    t = rank(np.array([np.outer(a,b).ravel()%F for a,b in zip(X.T,Y.T)]).T)
    pairs = set(zip(X0,Y0))
    check(len(pairs)<=t and max(rx,ry)<=t)
    parts = [{i} for i in range(rx+ry)]
    for p,q in pairs:
        left = next(S for S in parts if p in S)
        right = next(S for S in parts if q+rx in S)
        if left is not right:
            left.update(right)
            parts.remove(right)
    s = sx+sy
    delta = s-rx-ry
    check(len(parts)>=rx+ry-t)
    size = 0
    seen = set()
    for part in parts:
        A = {x for (x,y),p in zip(G,X0) if p in part}
        B = {y for (x,y),q in zip(G,Y0) if q+rx in part}
        covered = {(x,y) for x,y in G if x in A and y in B}
        seen.update(covered)
        q = len(A)+len(B)
        check(q>=2 and 2*len(covered)<=(d+1)*q-2*d)
        size += q
    check(size<=s and len(seen)==len(G))
    check(2*d*delta>=2*len(G)-2*d*t+(d-1)*s)
    return t


def cover_tests():
    for d in range(1,71):
        for q in range(2,200):
            check(min(q*q,2*d*q)<=2*(d+1)*q-4*d)
    # Exhaust all 2x2 edge sets, and all endpoint choices from three lines.
    lines = np.array([[1,0],[0,1],[1,1]],dtype=np.int64)
    cnt = 0
    for e in range(1,5):
        for G in combinations(list(product(range(2),repeat=2)),e):
            d = max(sum(h[j]==u for h in G) for j,u in product(range(2),repeat=2))
            for I in product(range(3),repeat=2*e):
                leading_cover(G,lines[list(I[:e])].T,lines[list(I[e:])].T,d)
                cnt += 1
    check(cnt==9999)
    H = edges(6,2)
    for trial in range(60):
        G = [h for h in H if rng.random()<0.4]
        def vec(side):
            base = mat(7,15)
            if trial%3==side:
                return np.array([base[:,h[side]] for h in G]).T
            return base[:,rng.integers(0,1+trial%15,len(G))]
        leading_cover(G,vec(0),vec(1),6)
    print("leading covers: 9999 exhaustive line assignments, 60 larger samples")


def joint_and_separate():
    # Actual 128-dimensional factors with 16-dimensional active subspaces.
    # D,B are repeated blocks, E=A=identity. u,v have fixed first factor.
    n,m,k,r = 6,2,5,16
    N,L,G = comb(n,m),2**(n+1),edges(n,m)
    check(L%r==0)
    D,B = (np.array([[gl(r) for x in range(N)] for b in range(k)])
           for _ in range(2))  # store transposes
    check(np.any((B[0,0]@B[1,0]-B[1,0]@B[0,0])%F))
    star = [i for i,h in enumerate(G) if h[0]==0]
    Y = [G[i][1] for i in star]
    check(len(Y)==k+1)
    def outputs(a,b):
        check(all(int(x@y)%F for x,y in zip(a,b)))
        X = np.array([[D[c,x]@a[i]%F for i,(x,y) in enumerate(G)] for c in range(k)])
        Z = np.array([[B[c,y]@b[i]%F for i,(x,y) in enumerate(G)] for c in range(k)])
        W = (X[:,:,:,None]*Z[:,:,None,:]%F).reshape(k,len(G),r*r)
        return X,Z,W
    c = mat(1,r)[0]
    a = np.tile(c,(len(G),1))
    b = a.copy()
    X,Z,W = outputs(a,b)
    check(all(rank(T.T)==N for T in [*X,*Z]))
    check(all(rank(T.T)==len(G) for T in W))
    # Collapse both contractions in two branches with a single common choice.
    a = np.array([inverse(D[0,x])@c%F for x,y in G])
    b = np.array([inverse(B[1,y])@c%F for x,y in G])
    W = outputs(a,b)[2]
    check([rank(T.T) for T in W[:2]]==[N,N])
    # Force one common kernel vector supported on a six-edge star.
    M = B[:,Y].transpose(0,2,1,3).reshape(k*r,(k+1)*r)
    a,b = mat(len(G),r), mat(len(G),r)
    a[star] = c
    b[star[:-1]] = (inverse(M[:,:k*r])@(-M[:,k*r:]@b[star[-1]]%F)%F).reshape(k,r)
    check(np.all(b[star]) and not (M@b[star].ravel()%F).any())
    W = outputs(a,b)[2]
    check(not (W[:,star].sum(axis=1)%F).any())
    ranks = [rank(T.T) for T in W]
    total = rank(np.hstack(W).T)
    check(ranks==[89]*5 and total==89)
    print("same readout: each side 15, joint 90. two aligned branches 15,15")
    print("different readout on same operations: star ranks",ranks,
          "sum",sum(ranks),"stack",total)


def exact_recovery():
    # n=6, m=2. E=A=I_L and D,B^T are I_(L/2) tensor 2x2.
    # Identity on the remaining w/2 dimensions reduces each equation to 2x2.
    G = edges(6,2)
    N,R,L = 15,len(G),128
    D,Bt = (np.array([[gl(2) for x in range(N)] for b in range(R)])
            for _ in range(2))
    # row-major vec(D Q Bt) = (D tensor Bt^T) vec(Q).
    M = np.array([[(D[b,x,:,None,:,None]*Bt[b,y].T[None,:,None,:]%F).reshape(4,4)
                   for b in range(R)] for x,y in G])
    M = M.transpose(0,2,1,3).reshape(R*4,R*4)
    I = np.eye(2,dtype=np.int64)
    rhs = np.kron(np.eye(R,dtype=np.int64),I.reshape(4,1))
    C = (inverse(M)@rhs%F).reshape(R,2,2,R).transpose(0,3,1,2)
    check(np.all(C.any(axis=(1,2,3))))
    for h,(x,y) in enumerate(G):
        out = ((D[:,x,None]@C%F)@Bt[:,y,None]%F).sum(axis=0)%F
        check(np.array_equal(out[h],I))
        out[h] = 0
        check(not out.any())
    check(L*L%2==0)
    print("exact recovery k=R=90, reduced system",M.shape,
          "verified blocks",R*R,"passive identity dimension",L*L//2)



def group_dimensions(L,nslots,q):
    # max dimension among tuples of matrices with sum of ranks q
    a,s = divmod(q,nslots)
    D = 2*L*q - nslots*a*a - s*(2*a+1)
    # codimension of X Y^T = 0, X and Y have L rows and q columns
    cost = L*q-q*q//4 if q<=2*L else L*L
    return D,cost


def grid_certificates():
    n,m,L,k = 7,2,256,9
    G = edges(n,m)
    N,d = comb(n,m),comb(n-m,m)
    check((N,d,len(G),2**(n+1))==(21,10,210,L) and k<d)
    for slots,first in [(21,365),(10,394)]:
        for q in range(1,first+1):
            D,cost = group_dimensions(L,slots,q)
            check((3*cost>=D)==(q<first))
            check(cost==min(L*q-u*(q-u) for u in range(min(L,q)+1)))
        print("slots",slots,"first q not excluded by codimension", first,
              "last successful (D,cost)",group_dimensions(L,slots,first-1))
    check(group_dimensions(L,10,418)[0]==196542<3*L**2)
    check(group_dimensions(L,10,419)[0]==196971>3*L**2)
    check(9*42+41==419 and 9*42*(512-42)+41*(512-41)==196971)
    print("grid: total ranks <=364 excluded, one-star <=393 excluded, "
          "projective upper 419 (arithmetic only)")
    for n,m in [(7,2),(8,3),(9,2),(10,2),(11,3),(12,4),(24,11)]:
        L,N,d = 2**(n+1),comb(n,m),comb(n-m,m)
        R = N*d
        groups = 3 if 3*R<=4*L else max(4,(2*R+L-1)//L)
        if R<=2*L:
            check(groups*(4*L-R)>=8*L)
        else:
            check(groups*L>=2*R)
        check(3*d<=4*L)
        print("sufficient grid",n,m,"k",3*groups,"d",d,"k<d",3*groups<d)


def grid_wiring():
    # Four 4-dimensional active factors; extend by I_64 on each site.
    # X has rows A,B and columns E,D. This is only a wiring check.
    G = edges(7,2)
    N,d,r = 21,10,4
    controls = [np.array([[gl(r) for _ in range(N)] for _ in range(3)])
                for __ in range(4)]
    AT,D,BT,E = controls
    u,v = mat(len(G),r*r),mat(len(G),r*r)
    check(all(a@b%F for a,b in zip(u,v)))
    X = (v[:,:,None]*u[:,None,:]%F).reshape(len(G),r,r,r,r)
    def left_pair(T,A,H):
        # multiply on A,D, retaining B,E as spectator coordinates
        return ((A@T.transpose(1,2,0,3)%F)@H%F).transpose(2,0,1,3)
    def right_pair(T,B,H):
        return ((B@T.transpose(0,3,1,2)%F)@H%F).transpose(0,2,3,1)
    stacked = []
    for i in range(3):
        W = np.zeros((N,r,r,r,r),dtype=np.int64)
        for h,(x,y) in enumerate(G):
            W[y] += left_pair(X[h],AT[i,x],D[i,x])
        W %= F
        for j in range(3):
            S = sum(right_pair(W[y],BT[j,y],E[j,y]) for y in range(N))%F
            Z = np.array([(np.kron(AT[i,x],BT[j,y])%F@X[h].reshape(r*r,r*r)%F
                           @ (np.kron(E[j,y],D[i,x])%F))%F
                          for h,(x,y) in enumerate(G)])
            check(np.array_equal(S.reshape(r*r,r*r),Z.sum(axis=0)%F))
            stacked.append(Z.reshape(len(G),-1))
    check(rank(np.hstack(stacked).T)==210)
    print("3x3 grid: direct products = two successive pair actions, sample stack rank 210")


def star_specialization():
    # Independent elementary upper witness at total rank <= 10 in a
    # NON-generic specialization. Its role is to test the adjoint wiring
    # and a full-row-rank pivot. It does not realize the generic bound 419.
    L,d,r = 256,10,77
    t = np.arange(1,d*r+1,dtype=np.int64)
    V = np.ones((3*L,d*r),dtype=np.int64)
    for i in range(1,3*L):
        V[i] = V[i-1]*t%F
    c = np.array([(-1)**i*comb(d*r-1,i)%F for i in range(d*r)],dtype=np.int64)
    check(not (V@c%F).any() and np.all(c.reshape(d,r)[:,0]))
    # The first r columns of each A^T_{ix} are the indicated Vandermonde
    # blocks. Extend each with the next L-r nodes. D=I. Z_x=c_x e_0^T.
    check(len(set(t))==770 and int(t[-1])+L<F and d*r>3*L)
    print("nongeneric finite-difference witness: 768 equations, 770 coefficients")


if __name__=="__main__":
    check(not any(F%i==0 for i in range(2,isqrt(F)+1)))
    grid_certificates()
    grid_wiring()
    star_specialization()
    certificates()
    joint_and_separate()
    exact_recovery()
    cover_tests()
    print("PASS")
