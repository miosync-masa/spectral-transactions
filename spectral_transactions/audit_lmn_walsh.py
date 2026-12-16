"""Independent LMN checks. Only the Python standard library is needed.

Run with python3 -O spectral_transactions/audit_lmn_walsh.py
The matrices are lists of middle gates, each a sparse column and sparse row.
No use of the old bound verifier or of an entrywise inclusion-exclusion oracle.
"""
from fractions import Fraction as Q
from math import comb
from functools import lru_cache
from itertools import product
from random import Random


def require(ok, detail):
    if not ok:
        raise ArithmeticError(detail)


def sign(v):
    return 1 - 2 * (v.bit_count() % 2)


def partition(n, adaptive, stress=False):
    """Greedy translated spheres. An assigned index is never assigned again."""
    N = 1 << n
    uncovered = set(range(N))
    pieces = []
    for k in range(n//3, n//2 + 1):
        layer = [x for x in range(N) if x.bit_count() == k]
        budget = (5*N+len(layer)-1)//len(layer) if adaptive else N
        if stress and k == n//3:
            # Exercise blocks of unequal radii even for tiny examples.
            budget = 1
        for _ in range(budget):
            if not uncovered:
                return pieces
            count = [0]*N
            for x in uncovered:
                for u in layer:
                    count[x^u] += 1
            a = count.index(max(count))
            block = [a^u for u in layer if (a^u) in uncovered]
            require(len(block)*N >= len(layer)*len(uncovered), 'cover rate')
            pieces.append((a, k, block))
            uncovered.difference_update(block)
        if not adaptive:
            break
    require(not uncovered, 'missed labels')
    return pieces


def active(labels, shift):
    """For each subset J list all labels which contain it after translation."""
    groups = {}
    for x in labels:
        word = x^shift
        j = word
        while True:
            groups.setdefault(j, []).append(x)
            if not j:
                break
            j = (j-1) & word
    return groups


def factors(rows, cols):
    left = [(a,active(block,a)) for a,_,block in rows]
    right = [(b,active(block,b)) for b,_,block in cols]
    for (a, A), (b, B) in product(left, right):
        for j in A.keys() & B.keys():
            # For row x and column y, the sign correction is
            # (-1)^(x.b + a.(y+b)). Zero-sided gates have been removed.
            yield ([(x,sign(x&b)) for x in A[j]],
                   [(y,sign(a&(y^b)) * (-2)**j.bit_count()) for y in B[j]])


def audit_circuit(n, adaptive=False, stress=False):
    N = 1 << n
    rows = partition(n, adaptive, stress)
    if stress:
        require(len({k for _,k,_ in rows})>1, 'expected mixed weights')
    # Translate the whole column partition differently to test the correction.
    delta = (N-1)//3
    cols = [(a^delta,k,[y^delta for y in B]) for a,k,B in rows]
    W = [[0]*N for _ in range(N)]
    wires = gates = 0
    for column, row in factors(rows, cols):
        gates += 1
        wires += len(column)+len(row)
        for i, c in column:
            for j, r in row:
                W[i][j] += c*r
    # Independent Sylvester construction of the target.
    expected = [[1]]
    for _ in range(n):
        expected = [v+v for v in expected] + [v+[-x for x in v] for v in expected]
    require(W == expected, (n, 'matrix product'))
    raw = 2 * len(rows) * sum(len(B)*(1<<k) for _, k, B in rows)
    require(wires <= raw, (n,wires,raw))
    if not adaptive:
        k = n//3
        require(raw == 2*N*len(rows)*(1<<k), 'fixed layer count')
        require(len(rows)*comb(n,k) <= (n+2)*N, 'cover size')
    print('circuit',n,'mixed' if stress else 'adaptive' if adaptive else 'fixed',
          'pieces, gates, active wires, raw wires:', len(rows),gates,wires,raw)


def audit_hashes():
    # Perform the two local decoders independently. Neither can inspect
    # the original remote label. A failure at either site kills the term.
    rng = Random(8001)
    for n,k in [(5,2),(8,3),(10,4),(11,5)]:
        labels = [i for i in range(1<<n) if i.bit_count()==k]
        D = comb(n-k,k)
        edges = [(i,j) for i in labels for j in labels if not i&j]
        require(len(edges)==len(labels)*D, 'edge count')
        def decoder(pairs, colors):
            d = {}
            for i,j in pairs:
                key = (i,colors[j])
                d[key] = j if key not in d else None
            return d
        for _ in range(100):
            f,g = [{x:rng.randrange(4*D) for x in labels} for _ in range(2)]
            left = decoder(edges,g)
            right = decoder([(j,i) for i,j in edges],f)
            out = set()
            for i,j in edges:
                u,v = left[i,g[j]],right[j,f[i]]
                if u is not None and v is not None:
                    require((i,u)==(v,j)==(i,j), 'spurious off-diagonal')
                    out.add((i,u))
            if 2*len(out) >= len(edges):
                break
        require(2*len(out)>=len(edges), 'no good coloring')
        print('hash', n,k,'decoded/total',len(out),len(edges))


# Independent rational certificate. Reduce the argument to [1,2] and use
# ln(y) = 2 atanh((y-1)/(y+1)), bounding the tail by a geometric series.
def ln_small(y):
    require(1<=y<=2, 'log range')
    z = Q(y-1,y+1)
    m = 24
    v = sum(2*z**(2*j+1)/(2*j+1) for j in range(m))
    return v, v+2*z**(2*m+1)/((2*m+1)*(1-z*z))


LN2 = ln_small(Q(2))


@lru_cache(None)
def neglog(p):
    y = 1/Q(p)
    k = 0
    while y>=2:
        y /= 2
        k += 1
    lo,hi = ln_small(y)
    return (k+lo/LN2[1], k+hi/LN2[0])


def H(x,i):
    return x*neglog(x)[i]+(1-x)*neglog(1-x)[i]


def audit_N():
    # Use H(a) <= -a log2(p) -(1-a) log2(1-p). The resulting affine
    # majorant is checked at both ends of [0,r]. All decisions use rationals.
    r = Q(9,25)
    nodes = [0,36,38,39,40,50,100]
    contacts = [None,222875,216121,212830,209595,180000,83446]
    bounds = [105733,125618,127741,128827,129930,141733,214822]
    for j,wi in enumerate(nodes):
        if not wi:
            cap = 2-H(r,0)
        else:
            p = Q(contacts[j],10**6)
            v = (r-p)/(1-p)
            def line(t):
                return (2*(1-H(r,0))+t*neglog(p)[1]+(1-t)*neglog(1-p)[1]
                        +Q(wi,50)*((r-t)*neglog(v)[1]+(1-r)*neglog(1-v)[1]))
            cap = max(line(Q(0)),line(r))
        require(cap<Q(bounds[j],100000), ('node',wi))
    certified = []
    for i,num in enumerate([1000,6131,9025,9210,11280,16444]):
        q = Q(num,100000)
        h0,h1 = [H(q,j)+1-q for j in (0,1)]
        c0,c1 = h0-H((1-q)/2,1), h1-H((1-q)/2,0)
        require(1<h0<=h1<2 and 0<c0<=c1<Q(1,2), 'slopes')
        require(0<h0-2*c1<=h1-2*c0<1,'mutual information')
        for j in [i,i+1]:
            certified.append((2-h0)*Q(bounds[j],100000)+2*c1*(1-Q(nodes[j],100))-1)
    require(max(certified) < Q(271765,10**6), 'overhead')
    alpha0,alpha1 = neglog(Q(3,8))
    require(Q(1415037499278,10**12) < alpha0 <= alpha1 < Q(1415037499279,10**12), 'alpha')
    print('rational N certificate passed, display only:',float(max(certified)))


if __name__ == '__main__':
    for n in range(1,201):
        k = n//3
        terms = [comb(n,j) << (n-j) for j in range(n+1)]
        require(terms[k] == max(terms) and sum(terms) == 3**n, n)
        require((n+1)*terms[k] >= 3**n, 'mode')
    audit_N()
    audit_hashes()
    for n in range(1,11):
        audit_circuit(n)
    for n in [6,8,9,10]:
        audit_circuit(n,True)
        audit_circuit(n,True,True)
