"""Independent exact checks of the cyclic scheme and simultaneous matchings.
Python 3.10+. No nonstandard dependencies. No imports from earlier audits.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Rat
from itertools import combinations, product
from math import comb, isqrt, lcm


def check(test, detail="failed check"):
    if not test:
        raise ArithmeticError(detail)


def words(n, m):
    return [sum(1 << i for i in s) for s in combinations(range(n), m)]


def ordered(n, m):
    left = words(n, m)
    v = [left.pop(0)]
    while left:
        new = next(x for x in left if any(x & y == 0 for y in v))
        v.append(new)
        left.remove(new)
    return v


def layers(v):
    n = len(v)
    adj = [{x for x in range(n) if v[x] & v[y] == 0} for y in range(n)]
    out = []
    while any(adj):
        owner = {}

        def augment(y, visited):
            for x in sorted(adj[y] - visited):
                if x in visited:
                    continue
                visited.add(x)
                if x not in owner or augment(owner[x], visited):
                    owner[x] = y
                    return True
            return False

        for y in range(n):
            check(augment(y, set()))
        for x, y in owner.items():
            adj[y].remove(x)
        out.append({y: x for x, y in owner.items()})
    check(all(len(g) == n == len(set(g.values())) for g in out))
    return out


def rank(rows):
    # Rational row elimination on sparse dictionaries.
    pivots = {}
    for row in rows:
        r = {j: Rat(w) for j, w in row.items() if w}
        while r:
            h = min(r)
            if h not in pivots:
                pivots[h] = {j: w / r[h] for j, w in r.items()}
                break
            scale = r[h]
            for j, w in pivots[h].items():
                t = r.get(j, 0) - scale*w
                if t:
                    r[j] = t
                else:
                    r.pop(j, None)
    return len(pivots)


def ternary(b):
    return sorted(sum(j*3**i for i, j in enumerate(bits))
                  for bits in product(range(2), repeat=b))


def cyclic(n, m, S, mode="cycle", mix=1, check_rank=True):
    """Expand C first. Do not replace W Q by V when computing leakage."""
    v = ordered(n, m)
    N, L, K = len(v), 2**(n+1), max(S)
    ns = range(N)
    all_edges = [(p,z) for p in ns for z in ns if v[p] & v[z] == 0]
    perm = layers(v)[-1]
    d = comb(n-m, m)
    c = [Rat((-1)**j * comb(n-2*m+j-1, j), d*comb(m, j))
         for j in range(m+1)]
    den = lcm(*(x.denominator for x in c))
    inv = [[int(den*c[(x & y).bit_count()]) for y in v] for x in v]
    check(all(sum(inv[z][j] for z in ns if v[i] & v[z] == 0)
              == den*(i == j) for i in ns for j in ns))
    line = mode == "line"
    # Scale V by 2. U below times (2I+mix P) is det times identity.
    det = 2**N - (0 if line else (-mix)**N)
    U = [[0]*N for _ in ns]
    for p in ns:
        for h in range(N-p if line else N):
            U[(p+h) % N][p] = (-mix)**h * 2**(N-1-h)
    Q = [[2*inv[z][y] + (0 if line and y+1 == N else mix*inv[z][(y+1)%N])
          for y in ns] for z in ns]

    def tag(q):
        if q == -1:
            return L//2 + N//2
        return (L//2)*(q%2) + q//2

    # B and D inverse lists. A and E share a separate identity factor L.
    B, D = defaultdict(list), defaultdict(list)
    for z in ns:
        for y in ns:
            for j, a in enumerate(S):
                if Q[z][y]:
                    B[z, tag(y)+a].append((y,j,Q[z][y]))
    for p in ns:
        for q in (p, p-1 if line else (p-1)%N):
            for j, a in enumerate(S):
                D[p, tag(q)+K-a].append(j)
    C = {}
    for w in range(-int(line),N):
        for a in S:
            port = (tag(w)+a,tag(w)+K-a)
            check(max(port)<L and port not in C)
            C[port] = max(w,0)  # sentinel goes to flag 0
    # Output coordinate (flag second word, A word, B word, B wire, D wire).
    response = defaultdict(Counter)
    for (b,f), w in C.items():
        for p,z in all_edges:
            for y,j,q in B[z,b]:
                for jd in D[p,f]:
                    for x in ns:
                        if U[x][p]:
                            response[w,perm[x],y,j,jd][p,z] += q*U[x][p]
    wanted = {(y,perm[y],y,j,j) for y in ns for j in range(len(S))}
    incorrect = sum(sum(row.values()) != (den*det if key in wanted else 0)
                    for key,row in response.items()) + len(wanted-response.keys())
    off = [row for key,row in response.items() if key not in wanted]
    ker = len(all_edges)-rank(off) if check_rank else None
    print(f"{mode} ({n},{m}) mix={mix}/2 tags={len(S)} wrong={incorrect} "
          f"ker={ker} (AE identity omitted)")
    return incorrect,ker


def alternating_heads():
    # Masks in each sublist receive the same output label on that side.
    groups = (
        [[20,3,10],[24,5],[18,12],[9,6],[36,17],[40,34],[33,48]],
        [[9,10,24],[36,6],[12,48],[5,40],[18,33],[3,17],[20,34]])
    v = words(6,2)
    L, F = 128,8
    for side in groups:
        check(sorted(sum(side,[])) == sorted(v))
    a,c = [{p: j for j,g in enumerate(side) for p in g} for side in groups]
    edges = [(p,z) for p in v for z in v if p & z == 0]
    bins = defaultdict(list)
    for p,z in edges:
        bins[a[p],c[z]].append((p,z))
    check(len(bins) == 49)
    chosen = {key: min(bucket) for key,bucket in bins.items()}
    colors = words(6,4)
    match = layers(v)
    check(len(match) == 6)
    check({(v[g[y]],v[y]) for g in match for y in g} == set(edges))

    # Each table uses only the local word and its own physical port.
    A, B, D, E = {}, {}, {}, {}
    for p in v:
        for h, x in enumerate(v):
            for r in range(F):
                A[p,h*F+r] = (x,a[p]*F+r)
                B[p,h*F+r] = (x,c[p]*F+r)
        for h, U in enumerate(colors):
            t = U ^ p
            if t not in a:
                continue
            for r in range(F):
                if chosen[a[p],c[t]] == (p,t):
                    D[p,h*F+r] = c[t]*F+r
                if chosen[a[t],c[p]] == (t,p):
                    E[p,h*F+r] = a[t]*F+r
    # Precontract only D and E with the equality test on their color.
    # Store multiplicities for every returned pair including wrong outputs.
    paths = Counter()
    for p,z in edges:
        for h in range(len(colors)):
            for i,j in product(range(F), repeat=2):
                if (p,h*F+j) in D and (z,h*F+i) in E:
                    paths[p,z,i,j,D[p,h*F+j],E[z,h*F+i]] += 1
    outputs = 0
    for g in match:
        for ty,tx in g.items():
            # C uses just (tx,i),(ty,j),(h,j),(h,i) and emits (v[tx],v[ty]).
            actual = Counter()
            for (p,z,i,j,jd,ie), w in paths.items():
                x,ia = A[p,tx*F+i]
                y,jb = B[z,ty*F+j]
                check((x,y)==(v[tx],v[ty]) and (ia,jb)==(ie,jd))
                actual[ia,jb] += w
            check(actual == Counter(product(range(56),repeat=2)))
            outputs += len(actual)
    check(outputs == 90*56*56 and 6*56**2 > L**2)
    print("one branch n=6 m=2: 6 permutations, 56 x 56, outputs",outputs,
          "gain",Rat(6*56**2,L**2),"wrong=0")

    # Optional diagnostic on 4 of the 8 spare indices per port.
    # A,B emit any fixed words and wire 0. D,E emit 1,0 respectively.
    # Thus all of this block lies outside T. Its C outputs are differences.
    encode = {p:(120+i//4,120+i%4) for i,p in enumerate(v)}
    ports = {}
    for j,(p,z) in enumerate(edges):
        u,f = encode[p]
        b,e = encode[z]
        key = (u,b,f,e)
        check(min(key)>=120 and max(key)<L and key not in ports)
        ports[key] = j
    off = defaultdict(Counter)
    for p,z in edges:
        u,f = encode[p]
        b,e = encode[z]
        j = ports[u,b,f,e]
        off[edges[j]][p,z] += 1
        off[edges[(j+1)%len(edges)]][p,z] -= 1
    check(all(sum(row.values())==0 for row in off.values()))
    check(rank(off.values())==89)
    print("optional spare-port response: 90 inputs, rank 89, wrong at M=0")


def dual_rows(nodes):
    """Coefficients in increasing degree of the Lagrange cardinal polynomials."""
    rows = {}
    for x in nodes:
        poly, div = [1],1
        for y in nodes:
            if x != y:
                poly = [a-y*b for a,b in zip([0]+poly,poly+[0])]
                div *= x-y
        rows[x] = [Rat(t,div) for t in poly]
        check(all(rows[x]))
        for z in nodes:
            check(sum(t*z**i for i,t in enumerate(rows[x]))==(x==z))
    return rows


def dual_heads():
    """Check head amplitudes before cancellation, including all errors."""
    n,m,L,F = 6,2,128,8
    v = words(n,m)
    N = len(v)
    idx = {p:i for i,p in enumerate(v)}
    colors = words(n,2*m)
    check(max(len(v),len(colors))*F <= L)
    edges = [(p,z) for p in v for z in v if p & z == 0]
    gs = layers(v)
    d = len(gs)
    check((N,d)==(15,6))
    check({(v[g[y]],v[y]) for g in gs for y in g} == set(edges))
    # Outer heads. A uses evaluation points 1..N, B uses columns of I+11^t.
    A = {p:[(1+idx[p])**i for i in range(d)] for p in v}
    B = {z:[1+int(k==idx[z]) for k in range(N)] for z in v}
    D,E = {},{}
    for z in v:
        rows = dual_rows([idx[p]+1 for p in v if p & z == 0])
        for U in colors:
            if z & U == z:
                E[z,U] = rows[idx[z ^ U]+1]
    for p in v:
        for U in colors:
            if p & U == p:
                D[p,U] = [int(idx[p ^ U]==j)*(N+1)-1 for j in range(N)]
    den = lcm(*(a.denominator for vec in E.values() for a in vec))
    # C accepts (x,r), (y,s), (U,s), (U,r) for x disjoint y.
    # First check the exact port rule and the common color on all raw edges.
    for p,z in edges:
        check([U for U in colors if (p,U) in D and (z,U) in E]==[p | z])
    ports = 0
    for g in gs:
        for y,x in g.items():
            for r,s in product(range(F),repeat=2):
                for h,U in enumerate(colors):
                    u,b,f,e = x*F+r,y*F+s,h*F+s,h*F+r
                    check(max(u,b,f,e)<L and (u%F,b%F)==(e%F,f%F))
                    check(colors[f//F]==U==colors[e//F])
                    ports += 1
    # Independent head tensor repeated for every flag and residual pair.
    # Axis order (A,B) by (E,D). Use integer arithmetic with a common scale.
    heads = list(product(range(d),range(N)))
    total = [[0]*len(heads) for _ in heads]
    # One fixed (E,D) column of the off-diagonal output alone suffices.
    off = [dict() for _ in heads[1:]]
    for p,z in edges:
        U = p | z
        a = [A[p][i]*B[z][j] for i,j in heads]
        b = [int(den*E[z,U][i])*D[p,U][j] for i,j in heads]
        check(all(a) and all(b))
        for h, coeff in enumerate(a):
            if h:
                off[h-1][p,z] = coeff*b[0]
            for k,c in enumerate(b):
                total[h][k] += coeff*c
    check(all(vv==(row==col)*den*(N+1) for row,t in enumerate(total)
              for col,vv in enumerate(t)))
    check(rank(off)==89)
    check(all(sum(vv.values())==0 for vv in off))
    # Every distinct pair p,p' has a common neighbour. A one-hot head
    # depending only on p would need 15 distinct values, not 6.
    check(all(any((p|q)&z == 0 for z in v) for p,q in combinations(v,2)))
    count = len(edges)*F**2*len(heads)
    check(count == 518400)
    print("dual heads: C ports",ports,"head terms",len(edges)*len(heads)**2,
          "flags",len(edges),"widths",d*F,N*F,"gain",Rat(d*d*N*F**2,L**2),
          "correct",count,"off-rank=89 wrong=0")


def all_flags_small():
    # n=8,m=3,ell=2,r=1. The only residual hole set is empty.
    n,L = 8,512
    v = words(n,3)
    flags = {(p,z) for p in v for z in v if p&z==0}
    left = set(flags)
    candidates = {(X,Y):{(x,y) for x,y in flags if x&X and y&Y}
                  for X in words(n,1) for Y in words(n,1) if X!=Y}
    owners, padding = {},[]
    while left:
        pair = max(candidates,key=lambda pair:len(left & candidates[pair]))
        owners.update({xy:len(padding) for xy in left & candidates[pair]})
        left -= candidates[pair]
        padding.append(pair)
    F = L//(3*len(padding))
    check(len(padding)==18 and F==9)
    # Deletion of one point from a word is indexed by increasing bit.
    def remove(p):
        return [p^b for b in words(n,1) if b&p]

    result = Counter()
    paths = 0
    for h,(X,Y) in enumerate(padding):
        J = 255 ^ X ^ Y
        bits = [b for b in words(n,1) if b&J]
        first,second = bits[:3],bits[3:]
        def tag(x,part):
            return sum(1<<j for j,b in enumerate(part) if b&x)

        # C's local table: no p,z supplied. All four headers must have h.
        table = {}
        for P,Q in product(range(8),repeat=2):
            t = sum(b for j,b in enumerate(first) if (P>>j)&1)
            t |= sum(b for j,b in enumerate(second) if not (Q>>j)&1)
            if t not in v:
                continue
            for alpha,x0 in enumerate(remove(t)):
                for beta,y0 in enumerate(remove(J ^ t)):
                    flag = X|x0,Y|y0
                    if owners.get(flag)!=h:
                        continue
                    # Canonical completion assigns the lower hole to t.
                    holes = [b for b in bits if not b & (flag[0]|flag[1])]
                    if t!=x0|holes[0]:
                        continue
                    for a,b in product(range(2),repeat=2):
                        port = ((3*h+alpha)*F+P+a,(3*h+beta)*F+Q+b,
                                h*F+Q+1-b,h*F+P+1-a)
                        check(max(port)<L and port not in table)
                        table[port] = flag
        for p,z in flags:
            if (p|z)&(X|Y):
                continue
            for alpha,x0 in enumerate(remove(p)):
                for beta,y0 in enumerate(remove(z)):
                    for i,j,jd,ie in product(range(2),repeat=4):
                        # A,D only see p. B,E only see z.
                        u = (3*h+alpha)*F+tag(p,first)+i
                        w = (3*h+beta)*F+tag(z,second)+j
                        f = h*F+tag(J ^ p,second)+1-jd
                        e = h*F+tag(J ^ z,first)+1-ie
                        paths += 1
                        if (u,w,f,e) in table:
                            flag = table[u,w,f,e]
                            check(flag==(X|x0,Y|y0) and (i,j)==(ie,jd))
                            result[flag,i,j] += 1
    check(result == Counter(product(flags,range(2),range(2))))
    print("packed headers: n=8 m=3 padding",len(padding),"raw paths",paths,
          "correct",len(result),"wrong=0")


def capacity(n,ell,r):
    # Integer safe bounds for the all-matching construction. Use common
    # padding headers on all four ports. No estimates from floating point.
    m = (n-ell)//2
    check(2*m+ell == n and 0 < 2*r <= ell and r <= m)
    D = comb(m,r)
    ceil = lambda x,y: (x+y-1)//y
    P = ceil((2*n+1)*comb(n,2*r)*comb(2*r,r), D*D)
    Z = ceil((n+1)*comb(n,ell),comb(n,2*r))
    cap = P*max(D,Z)
    L = 2**(n+1)
    # Reserve L/2 for a disjoint diagnostic if desired.
    width = (L//2)//cap
    h = width.bit_length()-2
    check(h > 0 and 2**((n-2*r+1)//2) <= 2**h)
    b = isqrt(h)
    size = ceil(2**(b*(b-1)), 1+b*2**(2*b))
    check(cap*width<=L//2 and 2**(b*b)<=width//2)
    tiles = ceil(L,size)**2
    d = comb(n-m,m)
    check(tiles < d and tiles**3 >= d*d)
    print(f"n={n} ell={ell} r={r} log2(k)<{tiles.bit_length()} "
          f"log2(d)>={d.bit_length()-1} (capacity only)")


def main():
    for n,m,h in [(4,1,3),(5,2,3)]:
        check(cyclic(n,m,ternary(h)) == (0,1))
    check(cyclic(6,2,ternary(3),"line") == (0,1))
    check(cyclic(4,1,ternary(3),mix=0)==(0,4))
    check(cyclic(3,1,ternary(1),"line")== (0,1))
    check(cyclic(5,1,ternary(2),"line")== (0,1))
    check(cyclic(5,1,ternary(2))[0] > 0)     # naive odd cycle
    check(cyclic(4,1,[0,1,2])[0] > 0)         # arithmetic progression
    check(cyclic(4,1,[0])[1] > 1)             # difference witness missing
    alternating_heads()
    dual_heads()
    all_flags_small()
    capacity(4000000,40000,12240)
    print("PASS")


if __name__ == "__main__":
    main()
