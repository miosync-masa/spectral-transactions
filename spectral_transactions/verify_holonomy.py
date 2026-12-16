"""Checks for common-gauge lower bounds and the three-branch obstruction.
Use python3 -B verify_holonomy.py or add -O. Python 3.10+ / NumPy only.
Dimension inequalities, finite field tests, and explicit complex proofs
are distinguished: field sampling is not a universal complex gauge test.
"""
from itertools import combinations, product
from math import comb, isqrt
import numpy as np

F = 786433
rng = np.random.default_rng(617113)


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


def pi(A):
    # Normalize a nonzero matrix for equality in PGL, not in GL.
    i = A.flat[np.flatnonzero(A)[0]]
    return A*pow(int(i),-1,F) % F


def blocks(Y):
    # axes g,h,row,column -> g,row,h,column
    r, _, w, _ = Y.shape
    return Y.transpose(0,2,1,3).reshape(r*w,r*w) % F


def local_bounds():
    # Arbitrary (not necessarily Kronecker) blocks also test a stronger
    # version of each per-branch inequality. Include zero and singular maps.
    w, r, ne = 4, 7, 5
    for trial in range(30):
        Q = [mat(w,w) for _ in range(r)]
        P = [mat(w,w) for _ in range(ne)]
        P[-1] *= 0
        P[-2][-1] *= 0
        S = [[mat(w,w) if (i+j)%3 else np.zeros((w,w),dtype=np.int64)
              for i in range(ne)] for j in range(r)]
        U = [gl(w) for _ in range(r)]
        V = [gl(w) for _ in range(r)]
        # Force one side to have a small, nontrivial span in alternating tests.
        if trial % 2 == 0:
            U = [np.eye(w,dtype=np.int64) for _ in range(r)]
            P[2] = (P[0]+P[1]) % F
        else:
            basis = [mat(w,w),mat(w,w)]
            S = [[basis[(h+e)%2]@inverse(V[h]) % F for e in range(ne)]
                 for h in range(r)]
        X = np.zeros((r,r,w,w),dtype=np.int64)
        for g,h,e in product(range(r),range(r),range(ne)):
            X[g,h] += (P[e]@Q[g] % F)@S[h][e] % F
        X %= F
        lp = np.array([(U[h]@P[e]%F).ravel() for h,e in
                       product(range(r),range(ne)) if S[h][e].any()])
        rp = np.array([(S[h][e]@V[h]%F).ravel() for h,e in
                       product(range(r),range(ne)) if P[e].any()])
        Y = (np.array(U)[None]@X) % F
        Z = (X@np.array(V)[None] % F).swapaxes(2,3)
        check(rank(blocks(Y)) <= w*rank(lp))
        check(rank(blocks(Z)) <= w*rank(rp))
        # Direct contraction with row u_h and column v_h.
        rows = [a[0] for a in U]
        cols = [b[:,0] for b in V]
        tensors = [sum(S[h][e]@np.outer(cols[h],rows[h])%F@P[e]%F
                       for e in range(ne)) % F for h in range(r)]
        for g,h in product(range(r),repeat=2):
            check(int((rows[h]@X[g,h]%F)@cols[h]) % F ==
                  int(np.trace(Q[g]@tensors[h])) % F)
    # Matrix-unit blocks give a sharp warning about partial transpose.
    J = np.eye(2,dtype=np.int64)
    Z = np.einsum("ga,hb->ghab",J,J)
    check(rank(blocks(Z)) == 1 and rank(blocks(Z.swapaxes(2,3))) == 4)
    print("noncommuting tests=30 (both bounds + contractions), partial transpose 1 -> 4")


def loops():
    # Branch b -> slot h carries P[b,h]. Base vertex is b.
    def hol(P,b,c,h,j):
        return ((inverse(P[b,j])@P[c,j] % F)@inverse(P[c,h]) % F)@P[b,h] % F
    q,r,w = 3,5,3
    A = [gl(w) for _ in range(r)]
    B = [gl(w) for _ in range(q)]
    scalar = rng.integers(1,F,(q,r))
    T = np.array([[(A[h]@B[b]%F)*scalar[b,h]%F for h in range(r)]
                  for b in range(q)])
    I = np.eye(w,dtype=np.int64)
    check(all(np.array_equal(pi(hol(T,0,c,0,j)),I)
              for c,j in product(range(1,q),range(1,r))))
    T[1,2] = (T[1,2]@np.diag([1,2,3])) % F
    check(not np.array_equal(pi(hol(T,0,1,0,2)),I))
    U,V = [gl(w) for _ in range(r)], [gl(w) for _ in range(q)]
    new = np.array([[U[h]@T[b,h]%F@inverse(V[b])%F
                     for h in range(r)] for b in range(q)])
    for b,c,h,j in product(range(q), range(q), range(r), range(r)):
        expected = V[b]@hol(T,b,c,h,j)%F@inverse(V[b])%F
        check(np.array_equal(hol(new,b,c,h,j),expected))
    # A single branch with two parallel edges can already have a loop.
    print("closed walks checked",q*q*r*r,"including projective vs scalar discrepancy")


def diagonal_minimum():
    # Exhaustive sanity check for diagonal gauges vs arbitrary GL_2(F_3).
    # The complex proof uses a generic linear functional over an infinite
    # field. Here a separate functional is available for each of 2 rows
    # because only three projective points can be forbidden per row.
    field = 3
    GL = [np.array([[a,b],[c,d]]) for a,b,c,d in product(range(field),repeat=4)
          if (a*d-b*c)%field]
    diag = [g for g in GL if g[0,1]==g[1,0]==0]
    def tiny_rank(A):
        A = A.copy()%field
        r = 0
        for c in range(A.shape[1]):
            k = np.flatnonzero(A[r:,c])
            if not k.size:
                continue
            i = r+k[0]
            A[[r,i]] = A[[i,r]]
            A[r] = (A[r]*A[r,c])%field
            A[r+1:] = (A[r+1:]-A[r+1:,c,None]*A[r])%field
            r += 1
        return r
    def value(choices):
        # Common left multiplication can set U_0=I.
        return min(max(tiny_rank((np.array([np.eye(2,dtype=int),u,v])@M).reshape(3,4)) for M in C)
                   for u,v in product(choices,repeat=2))
    X,Y = np.eye(2,dtype=int), np.diag([1,2])
    C = np.array([[X,X,X],[X,Y,X],[X,X,Y]])
    check(value(GL)==value(diag)==2)
    print("toy diagonal reduction: GL_2(F_3) normalized choices",len(GL)**2)


def edges(n,m):
    W = list(map(set,combinations(range(n),m)))
    return [(i,j) for i,x in enumerate(W) for j,y in enumerate(W) if not x & y]


def tree(n,m):
    N = comb(n,m)
    # Rank of the unsigned edge-node incidence matrix equals the
    # number of independent torus monomials on a spanning tree.
    ids = edges(n,m)
    H = np.zeros((2*N,len(ids)), dtype=np.int64)
    for i,(x,y) in enumerate(ids):
        H[x,i] = H[N+y,i] = 1
    check(len(pivots(H))==2*N-1)
    return len(ids)


def dimensions():
    for n,m in [(3,1),(4,1),(5,1),(5,2),(6,2),(7,2),(8,2),(8,3),(14,1)]:
        N,L = comb(n,m), 2**(n+1)
        s,R = 2*N-1,tree(n,m)
        def param(t):
            return (t-1)*(L+s-1-t)
        ambient = (L-1)*(s-1)
        gap = 2*ambient-3*param(N)
        check(gap == (N-1)*(L-3*N+2) > 0)
        low = next(t for t in range(1,s+1) if 3*param(t)>=2*ambient)
        check(low>N)
        print(f"n={n} m={m} N={N} R={R} tree={s} gap={gap} "
              f"3-branch lower={low} full-span sufficient={L>(R-1)**2}")
    check(2**15-(182-1)**2 == 7)


def minimal_supports():
    # For q<=4 exhaust all square support masks whose rows form a
    # minimal family with #neighbours <= #rows. Test matched monomials.
    from itertools import permutations
    count = 0
    for q in (2,3,4):
        slots = [(0,0),(0,1),(1,0),(1,1)][:q]
        masks = [a for a in range(1,2**q) if a.bit_count()>=2]
        for A in product(masks, repeat=q):
            def union(B):
                u = 0
                for j in B:
                    u |= A[j]
                return u.bit_count()
            if any(union(B)<=k for k in range(1,q)
                   for B in combinations(range(q),k)):
                continue
            check(union(range(q))==q)
            mons = [tuple((b,*slots[p[b]]) for b in range(q))
                    for p in permutations(range(q))
                    if all(A[b]&(1<<p[b]) for b in range(q))]
            check(mons and len(set(mons))==len(mons))
            count += 1
    print("minimal determinant supports",count)


def small_recovery():
    # Finite-field wiring test. This specialization checks the exact
    # recovery equations; it does not certify algebraic independence.
    n,m = 3,1
    G = edges(n,m)
    N,L,R = comb(n,m),2**(n+1),len(G)
    w = L*L
    def controls(pairs):
        a,b = [rng.integers(1,F,(R,N,L),dtype=np.int64) for _ in range(2)]
        return np.array([a[:,x,:,None]*b[:,y,None,:]%F for x,y in pairs]).reshape(R,R,w)
    root = next(z for i in range(2,100) if
                pow((z:=pow(i,(F-1)//L,F)),L//2,F)==F-1)
    W = np.array([[pow(root,i*j,F) for j in range(L)] for i in range(L)],dtype=np.int64)
    J = np.kron(W,W)%F
    Id = np.eye(w,dtype=np.int64)
    B = np.array([np.roll(J.reshape(w,L,L),(x,y),axis=(1,2)).reshape(w,w)
                  for x,y in G])
    Bi = B.transpose(0,2,1)
    z = np.arange(w)
    rev = ((-(z//L))%L)*L+((-z)%L)
    Bi = (Bi[:,:,rev]*pow(w,-1,F))%F
    check(np.all(Bi) and np.all(B@Bi%F==Id))
    # DE is reordered to E_y,D_x. AB stays A_x,B_y.
    P,S = controls([(y,x) for x,y in G]),controls(G)
    M = (P[:,:,:,None]*S[:,:,None,:]%F).transpose(2,3,0,1)
    inv = inverse(M)
    check(inv is not None)
    Q = inv*Bi.transpose(1,2,0)[:,:,None,:]%F
    final = ((M@Q)%F).transpose(2,3,0,1)
    # Each h, g receives a w x w matrix and is postmultiplied by B_h.
    for h,g in product(range(R),repeat=2):
        check(np.array_equal(final[h,g]@B[h]%F,Id*int(h==g)))
    print(f"exact finite-field recovery n={n} R=k={R} systems={w*w} "
          f"coefficients={R**2*w**2}")


if __name__=="__main__":
    check(not any(F%a==0 for a in range(2,isqrt(F)+1)))
    local_bounds()
    loops()
    diagonal_minimum()
    dimensions()
    minimal_supports()
    small_recovery()
    print("PASS")
