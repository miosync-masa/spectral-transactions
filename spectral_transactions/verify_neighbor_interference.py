"""Exact, independent checks for R55 and the two-stage neighbor construction.
Run with python3 -B verify_neighbor_interference.py. No third-party modules.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod, lcm, log2, log1p, log
from collections import Counter


def check(test):
    if not test:
        raise ArithmeticError("failed check")


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def subsets(S, k):
    return [frozenset(c) for c in combinations(sorted(S), k)]


def lag(nodes, x):
    return [Q(prod(x-y for y in nodes if y != t), prod(t-y for y in nodes if y != t))
            for t in nodes]


def interpolate():
    cases = removals = 0
    for K in (2, 3, 4, 5, 6, 8, 10, 12):
        H = 4*K-4
        nodes = list(range(20*K+1, 20*K+1+H))
        for i, j in product(range(2), repeat=2):
            a, b = 3*i, 1+j
            c = 2*(K-1)*(a+b)
            u = [(x, -x, 2-x, 4+x)[2*i+j] for x in range(10, 10*K+1, 10)]
            X = [(x-a)**2 for x in u]
            Y = [(x-b)**2 for x in u]
            check(X == [((x if i == 0 else 4+x)-a)**2 for x in range(10, 10*K+1, 10)])
            check(Y == [((x if j == 0 else 4+x)-b)**2 for x in range(10, 10*K+1, 10)])
            # Integer product columns. Constant, two per internal degree, one top.
            pairs = [(0, 0)]
            for s in range(1, 2*K-2):
                p = max(0, s-K+1)
                pairs += [(p, s-p), (p+1, s-p-1)]
            pairs += [(K-1, K-1)]
            mat = [[(t-a)**(2*p)*(t-b)**(2*r) for p, r in pairs] for t in nodes]
            expected = prod(v-w for w, v in combinations(nodes, 2))*(sum(nodes)-c)
            check(abs(det(mat)) == expected*abs(2*(a-b))**(2*K-3))
            A = [lag(X, (t-a)**2) for t in nodes]
            B = [lag(Y, (t-b)**2) for t in nodes]
            check(all(all(r) for r in A+B))
            for q, x in enumerate(u):
                weights = [l * Q(sum(nodes)-c+x-t, sum(nodes)-c)
                           for l, t in zip(lag(nodes, x), nodes)]
                check(all(weights))
                for h in range(H):
                    check(sum(nodes)-nodes[h]+x > c)
                    removals += 1
                for s, r in product(range(K), repeat=2):
                    check(sum(w*av[s]*bv[r] for w, av, bv in zip(weights,A,B)) == (s==r==q))
                cases += 1
    print("R55 exact interpolation cases, nonzero cofactors", cases, removals)


def det(M):
    A = [r[:] for r in M]
    d = sign = 1
    for i in range(len(A)-1):
        if A[i][i] == 0:
            k = next(k for k in range(i+1, len(A)) if A[k][i])
            A[i], A[k] = A[k], A[i]
            sign = -sign
        for j in range(i+1, len(A)):
            for k in range(i+1, len(A)):
                A[j][k] = (A[j][k]*A[i][i]-A[j][i]*A[i][k])//d
        d = A[i][i]
    return sign*A[-1][-1]


def grouped():
    count = 0
    for n in range(3, 13):
        for m in range(1, (n-1)//2+1):
            ell, N, d = n-2*m, comb(n, m), comb(n-m, m)
            S = frozenset(range(n))
            for g in range(n+1):
                G = frozenset(range(g))
                nr = outside = maxmult = 0
                # x's of one intersection size are equivalent by permutation.
                for a in range(max(0,m+g-n), min(m,g)+1):
                    x = frozenset(range(a)) | frozenset(range(g, g+m-a))
                    w = comb(g,a)*comb(n-g,m-a)
                    cnt = Counter(y-G for y in subsets(S-x,m))
                    check(sum(cnt.values()) == d)
                    exact = sum(choose(n-g-m+a,m-b) for b in range(min(g-a,m)+1))
                    check(exact == len(cnt))
                    nr += w*len(cnt)
                    maxmult = max(maxmult, max(cnt.values()))
                    outside += w*choose(n-g-m+a,ell)
                check(outside == choose(n-g,ell)*comb(2*m,m))
                check(outside <= nr <= N*sum(choose(n-g,j) for j in range(ell+1)))
                check(maxmult <= comb(g,min(g//2,ell)) and maxmult*nr >= N*d)
                count += 1
    print("grouped partitions, exact rank counts", count)


def inverse(M):
    n = len(M)
    aug = [[Q(x) for x in row]+[Q(int(i==j)) for j in range(n)] for i,row in enumerate(M)]
    for j in range(n):
        r = next(r for r in range(j,n) if aug[r][j])
        aug[r], aug[j] = aug[j], aug[r]
        scale = aug[j][j]
        aug[j] = [x/scale for x in aug[j]]
        for i in range(n):
            if i != j and aug[i][j]:
                factor = aug[i][j]
                aug[i] = [x-factor*y for x,y in zip(aug[i],aug[j])]
    den = lcm(*(x.denominator for row in aug for x in row[n:]))
    adj = [[int(x*den) for x in row[n:]] for row in aug]
    check(all(all(row) for row in adj))
    check(multiply(M, adj) == [[den*(i==j) for j in range(n)] for i in range(n)])
    return den, adj


def multiply(M,N):
    return [[sum(a*b for a,b in zip(r,c)) for c in zip(*N)] for r in M]


A0 = [[30,48],[49,17],[25,91],[6,11],[18,32],[65,27]]
A1 = [[60,79],[48,35],[18,24],[87,1],[44,65],[60,78]]
B0 = [[42,20,51],[84,7,10],[69,13,47],[75,8,65],[28,5,12],[56,54,9]]
B1 = [[30,48,49],[17,25,91],[6,11,18],[32,65,27],[52,83,4],[59,63,59]]


def local(U, coeff):
    rows = subsets(U,5)
    cols = [(z,b) for z in subsets(U,6) for b in range(len(coeff[0]))]
    check(len(rows)==len(cols))
    mat = [[coeff[sorted(z).index(next(iter(z-y)))][b] if y <= z else 0
            for z,b in cols] for y in rows]
    return mat


def evaluate_bases():
    inverses = {}
    for q, pair in [(7,(B0,B1)),(8,(A0,A1))]:
        mats = [local(range(q), c) for c in pair]
        for bit, M in enumerate(mats):
            den, inv = inverse(M)
            inverses[q,bit] = den,inv
            wrong = multiply(mats[1-bit],inv)
            check(all(any(wrong[i][j] != den*(i==j) for i in range(len(M))) for j in range(len(M))))
            print("ground, bit, order, nonzero inverse entries", q,bit,len(M),len(M)**2)
    return inverses


def wires():
    J = frozenset(range(13))
    S = (0,1,3,4)
    def enc(x):
        return sum(1 << i for i in x if i < 7)
    def enc2(x):
        return sum(1 << (i-7) for i in x if i >= 7)
    def decode(u,e):
        twice = u+max(S)-e
        if twice % 2 or twice//2 not in S or (u-twice//2)%2:
            return None
        return (u-twice//2)//2,twice//2
    for tag,s,t in product(range(128),S,S):
        check(decode(2*tag+s,2*tag+4-t)==((tag,s) if s==t else None))
    check(13*260 <= 2**16)
    edges = 0
    for p in subsets(J,6):
        for z in subsets(J-p,6):
            choices = (J-p) & (J-z)
            check(len(choices)==1)
            hole, = choices
            # D and E form predictions solely from their own input and the common guess.
            check(enc(J-z-{hole})==enc(p) and enc2(J-p-{hole})==enc2(z))
            first = frozenset(i for i in range(7) if (enc(p)>>i)&1)
            last = frozenset(i for i in range(7,13) if (enc2(z)>>(i-7))&1)
            P = first | (frozenset(range(7,13))-{hole}-last)
            Z = J-P-{hole}
            check((P,Z)==(p,z))
            edges += 1
    check(edges*2*3 == comb(13,5)*comb(8,5)==72072)
    print("all edges, full cell slots, y per x", edges, edges*6, comb(8,5))
    return J


def contract(J, inverses):
    # One fixed x, all adjacent y. Direct signed sum before grouping:
    # actual local output coordinates x',y' from p,z need not match x,y.
    x = frozenset(range(5))
    for i,j in product(range(2), repeat=2):
        denA, IA = inverses[8,i]
        denB, IB = inverses[7,j]
        ca, cb = (A0,A1)[i], (B0,B1)[j]
        nz = paths = 0
        for y in subsets(J-x,5):
            s = subsets(J-y,5).index(x)
            out = Counter()
            for h,p in enumerate(subsets(J-y,6)):
                t = subsets(J-p,5).index(y)
                for k,z in enumerate(subsets(J-p,6)):
                    values = [[IA[2*h+a][s]*IB[3*k+b][t] for b in range(3)] for a in range(2)]
                    nz += sum(v!=0 for r in values for v in r)
                    # Sum slot indices of the same edge first for speed.
                    coef = multiply(multiply(ca,values),list(zip(*cb)))
                    for u,px in enumerate(sorted(p)):
                        for v,zy in enumerate(sorted(z)):
                            out[p-{px}, z-{zy}] += coef[u][v]
                    paths += 36*6
            check({k:v for k,v in out.items() if v} == {(x,y):denA*denB})
        check(nz==56*1176)
        print("controls", i,j,"flags 56, nonzero C terms, signed paths", nz,paths)


def repeated_heads():
    # m=5, ell=3, r=1. Neither 5/2 nor 5/3 is integral.
    # Exact rational check via fraction-free elimination on [M|I].
    from random import Random
    rng = Random(20261217)
    abc = {}
    for q, heads in [(6,2),(7,3)]:
        U = frozenset(range(q))
        sets4, sets5 = subsets(U,4), subsets(U,5)
        n = len(sets4)*heads
        check(n==len(sets5)*5)
        for bit in [0,1]:
            # Identical table at each containing set, indexed by deletion
            # position, output head and input slot. No remote word used.
            table = [[[rng.randrange(1,101) for _ in range(5)]
                      for _ in range(heads)] for _ in range(5)]
            M = [[table[sorted(p).index(next(iter(p-x)))][i][a] if x <= p else 0
                  for p in sets5 for a in range(5)] for x in sets4 for i in range(heads)]
            R = [r+[int(i==j) for j in range(n)] for i,r in enumerate(M)]
            den = 1
            for i in range(n):
                k = next(k for k in range(i,n) if R[k][i])
                R[i],R[k] = R[k],R[i]
                pivot = R[i][i]
                for j in range(n):
                    if i==j:
                        continue
                    t = R[j][i]
                    R[j] = [(pivot*x-t*y)//den for x,y in zip(R[j],R[i])]
                den = pivot
            inv = [r[n:] for r in R]
            check(den and all(all(row) for row in inv))
            check(multiply(M, inv)==[[den*(i==j) for j in range(n)] for i in range(n)])
            abc[q,bit] = (table, den, inv)
            print("replicated heads, bit, order, nonzero inverse entries", heads,bit,n,n*n)
    J = frozenset(range(11))
    x,y = frozenset(range(4)),frozenset(range(4,8))
    check(comb(11,5)*6*25==comb(11,4)*comb(7,4)*6)
    checks = 0
    for i,j in product(range(2),repeat=2):
        U,f,P = abc[7,i]
        V,g,Z = abc[6,j]
        # Direct contraction at one flag, every head combination.
        for l,h in product(range(3),range(2)):
            out = Counter()
            s = 3*subsets(J-y,4).index(x)+l
            for a,p in enumerate(subsets(J-y,5)):
                t = 2*subsets(J-p,4).index(y)+h
                X = {(p-{v},u):sum(row[c]*P[5*a+c][s] for c in range(5))
                     for w,v in enumerate(sorted(p)) for u,row in enumerate(U[w])}
                for b,z in enumerate(subsets(J-p,5)):
                    Y = {(z-{v},u):sum(row[c]*Z[5*b+c][t] for c in range(5))
                         for w,v in enumerate(sorted(z)) for u,row in enumerate(V[w])}
                    for X0, cx in X.items():
                        for Y0, cy in Y.items():
                            out[X0,Y0] += cx*cy
            check({k:v for k,v in out.items() if v}=={((x,l),(y,h)):f*g})
            checks += 1
    check(11*3*(2*64+4)<2**14)
    print("nonintegral slots exact flags with both heads and both controls",checks)


def two_cuts():
    # n=4,m=1,Ltoy=2. Orthogonal subspaces after a dense orthogonal
    # change on DE. Remove some flags in the remaining DE coordinates.
    # Thus the approximate two-cut estimate is attained, including mixed
    # costs where an AB branch is cheaper than a DE branch and conversely.
    from itertools import permutations
    flags = list(permutations(range(4),2))
    H = [[(-1)**((i&j).bit_count()) for j in range(4)] for i in range(4)]
    def rank(M):
        A = [[Q(x) for x in row] for row in M]
        r = 0
        for j in range(len(A[0])):
            k = next((k for k in range(r,len(A)) if A[k][j]),None)
            if k is None:
                continue
            A[r],A[k] = A[k],A[r]
            for i in range(r+1,len(A)):
                if A[i][j]:
                    c = A[i][j]/A[r][j]
                    A[i] = [x-c*y for x,y in zip(A[i],A[r])]
            r += 1
        return r
    for h in range(5):
        for f in range(13):
            # AB is block diagonal by flag. DE is a horizontal concatenation.
            first = [[sum(H[i][k]*H[j][k] for k in range(h)) for j in range(4)]
                     for i in range(4)]
            second = [[4*(i==j)-first[i][j] for j in range(4)] for i in range(4)]
            cost = 0
            for mat,nf in ((first,len(flags)),(second,f)):
                rab = nf*rank(mat)
                rde = rank([row*nf for row in mat])
                cost += min(rab, len(flags)*rde)
            loss = (12-f)*sum(x*x for row in second for x in row)
            check(cost*16+loss==12*4*16)
    print("two-cut equality with missing flags and rotated DE",65)


def color_moment():
    # Two 3-element sets of vertices, off-diagonal edges.
    for h in [1,2,3,4]:
        hist = Counter(sum(a[i]==b[j]==0 for i in range(3) for j in range(3) if i!=j)
                       for a in product(range(h),repeat=3) for b in product(range(h),repeat=3))
        mu = Q(6,h*h)
        check(sum(Q(k*k*v,h**6) for k,v in hist.items())/mu**2
              == 1+Q((h-1)**2,6)+Q(2*(h-1),3))
    print("R55 exact second moment",4)


def rates():
    # Take the n-limit FIRST. Floating-point values are illustrative only.
    def vol(x,k):
        p = k/x
        return x*(-p*log2(p)-(1-p)*log1p(-p)/log(2))
    for B in (6,12,24,48,96,192):
        t = 2.0**(-B)
        r,m = t/3,(1-t)/2
        D,V,delta = vol(m,r),vol(t,r),vol(t-r,r)
        W = vol(1-2*r,t-2*r)
        pad = vol(1,r)+vol(1-r,r)-2*D
        fee = pad+max(D-V,W)+max(D-delta,W)
        print("B, log2|Yp|, log2|Yx|, log2 k upper (all per ntB)",
              B, *(round(v/(t*B),7) for v in
                   (vol(m+t-2*r,t-r),vol(m+t-r,t),fee)))


if __name__=="__main__":
    interpolate()
    grouped()
    evaluate = evaluate_bases()
    contract(wires(),evaluate)
    repeated_heads()
    two_cuts()
    color_moment()
    rates()
    print("PASS")
