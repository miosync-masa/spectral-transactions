"""Two-sided recovery on disjointness graphs. Python >=3.10, standard library.
Run python3 -B verify_cross_branch.py (also under -O).
All checks use integers or exact rationals; the phase average is taken
by computing its character frequency modulo K, without floating point.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import comb, lcm
from collections import defaultdict


def check(ok, *details):
    if not ok:
        raise AssertionError(details)


@lru_cache(None)
def graph(n, m):
    words = [sum(1 << q for q in p) for p in combinations(range(n), m)]
    adj = [[j for j, v in enumerate(words) if u & v == 0] for u in words]
    return words, adj


def inverse(n, m):
    # Adjacency inverse with independently verified common denominator.
    words, adj = graph(n, m)
    d, ell = len(adj[0]), n-2*m
    check(ell >= 1)
    values = [Q((-1)**j*comb(ell+j-1, j), d*comb(m, j)) for j in range(m+1)]
    den = lcm(*(x.denominator for x in values))
    table = [[int(den*values[(x & y).bit_count()]) for y in words] for x in words]
    for i, row in enumerate(table):
        for j, ns in enumerate(adj):
            check(sum(row[q] for q in ns) == den*int(i == j))
    return adj, table, den


def matching_batches(n, m, P):
    # Factor the regular bipartite graph and partition each matching.
    words, adj = graph(n, m)
    N, d = len(words), len(adj[0])
    left = [set(g) for g in adj]
    batches = []
    for _ in range(d):
        dest = {}
        def visit(x, seen):
            for y in sorted(left[x]):
                if y in seen:
                    continue
                seen.add(y)
                if y not in dest or visit(dest[y], seen):
                    dest[y] = x
                    return True
            return False
        for x in range(N):
            check(visit(x, set()))
        pairs = sorted((x, y) for y, x in dest.items())
        check(len(set(x for x, _ in pairs)) == len(set(dest)) == N)
        for x, y in pairs:
            left[x].remove(y)
        batches.extend(pairs[i:i+P] for i in range(0, N, P))
    check(not any(left))
    return batches


def rank(mat):
    rows = [list(map(Q, row)) for row in mat]
    piv = 0
    for j in range(len(rows[0])):
        for i in range(piv, len(rows)):
            if not rows[i][j]:
                continue
            rows[piv], rows[i] = rows[i], rows[piv]
            for h in range(piv+1, len(rows)):
                f = rows[h][j]/rows[piv][j]
                rows[h] = [x-f*y for x, y in zip(rows[h], rows[piv])]
            piv += 1
            break
    return piv


def norm(x):
    return sum(a*a for a in x)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y))


def split(n, m):
    m1 = m//2
    n1 = 2*m1+(n-2*m)//2
    return n1, m1, n-n1, m-m1


def wire_choices(labels, heads, K):
    # The sender has tag a and wire i. The receiver has tag b and wire e.
    # C sees u=i-a (stored with a constant offset) and e.
    lookup = {c: r for r, c in enumerate(heads[:labels])}
    result = defaultdict(list)
    for a, b in product(range(labels), repeat=2):
        x, y = heads[a], heads[b]
        for i, e in product(range(len(heads)), repeat=2):
            u = sub(heads[i], x)
            guess = sub(heads[e], u)
            if guess not in lookup:
                continue
            sender = 2*dot(heads[i], x)-2*norm(x)
            receiver = norm(y)-2*dot(heads[e], y)
            centre = norm(guess)
            h = sender+receiver+centre
            check(h == norm(sub(heads[i], heads[e])) +
                  norm(sub(y, heads[e]))-norm(sub(x, heads[e])))
            result[a,b].append((i,e,lookup[guess],h % K))
    return result


def direct(n, m, size, xi, eta, heads, K):
    # Before any inverse is contracted, enumerate all input edges and
    # head indices accepted at C. A/B/C output edges are represented by
    # their slot numbers in the matching. Tail indices are exact identities.
    J, U, a = xi
    H, W, b = eta
    I, T = len(J), len(H)
    order = list(product(range(I), range(T)))[:size]
    slot = dict(zip(order, range(size)))
    wire1, wire2 = wire_choices(I, heads, K), wire_choices(T, heads, K)
    out = defaultdict(int)
    off = defaultdict(int)
    zfix = [defaultdict(int) for _ in range(I*T)]
    pfix = [defaultdict(int) for _ in range(I*T)]
    zoff = [defaultdict(int) for _ in range(I*T)]
    poff = [defaultdict(int) for _ in range(I*T)]
    # (u,t)=(first and second part of p), (s,v)=z.
    for s, t in product(range(I), range(T)):
        for u, v in product(J[s], H[t]):
            for sp, tp in product(range(I), range(T)):
                if (sp,t) not in slot or (s,tp) not in slot:
                    continue
                val = U[sp][u]*W[tp][v]
                for (i,e,sc,r), (j,f,tc,q) in product(wire1[sp,s], wire2[tp,t]):
                    if (sc,tc) not in slot:
                        continue
                    index = slot[sp,t], i, slot[s,tp], j, slot[sc,tc], f, e
                    off[index] += val
                    if size == I*T and i == e and j == f:
                        zoff[s*T+v][index] += val
                        poff[u*T+t][index] += val
                    if (r+q) % K:
                        continue
                    out[index] += val
                    if size == I*T:
                        zfix[s*T+v][index] += val
                        pfix[u*T+t][index] += val
    target = {(h,i,h,j,h,j,i): a*b for h in range(size)
              for i, j in product(range(len(heads)), repeat=2)}
    check({k:v for k,v in out.items() if v} == target)
    errors = sum(v != target.get(k,0) for k,v in off.items())
    check(errors > 0)
    print(f"  template={size} correct={len(target)} residual=0 "
          f"phase_off_wrong={errors}")
    if size != I*T:
        return
    # Test unprojected minors and both-EPR contraction independently.
    # Tail wires and the other blocks replicate the diagonal minors.
    for swap, fixed, inactive in [(False,zfix,zoff),(True,pfix,poff)]:
        for word, data in enumerate(fixed):
            l, r = divmod(word, T)
            groups = [slot[s,r] for s in J[l]] if swap else [slot[l,t] for t in H[r]]
            g = len(groups)
            gram = []
            old = []
            for row in groups:
                grow, orow = [], []
                for col in groups:
                    def key(i,j):
                        return (col,i,row,j,col,j,i) if swap else (row,i,col,j,col,j,i)
                    grow.append(sum(data.get(key(i,j),0) for i,j in
                                    product(range(len(heads)),repeat=2)))
                    orow.append(sum(inactive[word].get(key(i,j),0) for i,j in
                                    product(range(len(heads)),repeat=2)))
                    sc, tc = order[col]
                    for h, hp in product(range(len(heads)),repeat=2):
                        k = ((col,sc,row,h,col,hp,sc) if swap
                             else (row,h,col,tc,col,tc,hp))
                        check(g*data.get(k,0) == a*b*int(row == col and h == hp))
                gram.append(grow)
                old.append(orow)
            check(rank(gram) == g and rank(old) == 1)


def experiment(n,m,full):
    n1,m1,n2,m2 = split(n,m)
    xi, eta = inverse(n1,m1), inverse(n2,m2)
    I, T = len(xi[0]), len(eta[0])
    d1, d2 = len(xi[0][0]), len(eta[0][0])
    N, P, L, d = comb(n,m), I*T, 2**(n+1), comb(n-m,m)
    r = (max(I,T)-1).bit_length()
    heads = list(product(range(2),repeat=r))
    blocks = 1
    while blocks*(2**r) < 3**r:
        blocks *= 2
    check(L % (blocks*2**r) == 0)
    batches = matching_batches(n,m,P)
    check(len(batches) == d*((N+P-1)//P))
    def filters(size):
        entries = [x+y for x, y in product(heads[:I], heads[:T])][:size]
        freqs = {norm(sub(x,y)) for x,y in product(entries, repeat=2)}
        # A full prefix of binary labels attains each intervening distance.
        check(freqs == set(range(max(freqs)+1)))
        return max(freqs)+1
    ks = {len(q):filters(len(q)) for q in batches}
    K = ks[P]
    branches = blocks**2*sum(ks[len(q)] for q in batches)
    # Use the first n full matchings' first batch with different cyclic
    # splits. Every original word must activate a complete batch.
    check(sum(len(q)==P for q in batches) >= n)
    masks = [sum(1<<((i+j)%n) for j in range(n1)) for i in range(n)]
    check(all(any((z & mask).bit_count()==m1 for mask in masks)
              for z in graph(n,m)[0]))
    # All projected minors via equal-distance incidences, including for
    # larger examples in which we do not run the full contraction.
    for adj in [xi[0], eta[0]]:
        for ns in adj:
            mat = [[sum(norm(sub(heads[q],h)) % K == norm(sub(heads[t],h)) % K
                       for h in heads) for q in ns] for t in ns]
            check(rank(mat) == len(ns))
    print(f"n={n} m={m} L={L} N={N} d={d} P={P} filters={ks} "
          f"batches={len(batches)} k={branches} "
          f"Aminor={d2*L} Bminor={d1*L} projected={d2},{d1}")
    if full:
        for size in sorted(set(map(len,batches))):
            direct(n,m,size,xi,eta,heads,ks[size])


def unequal_heads():
    # B=2 code digits inside H=4 wire digits. Test K based only on the
    # accepted label diameter, including wraparound in the projected Gram.
    wires = list(product(range(4), repeat=2))
    code = list(product(range(2), repeat=2))
    K = 5
    for x, y in product(code,repeat=2):
        for i in wires:
            e = tuple(j+a-b for j,a,b in zip(i,y,x))
            if e not in wires:
                continue
            u = sub(i,x)
            check(sub(e,u)==y)
            obs = 2*dot(i,x)-2*norm(x)+norm(x)-2*dot(e,x)+norm(y)
            check(obs == norm(sub(x,y)) and 0 <= obs <= 2)
    G = [[sum(norm(sub(x,h))%K == norm(sub(y,h))%K for h in wires)
          for x in code] for y in code]
    check(rank(G)==len(code))
    print("  unequal digits B=2 H=4 K=5 projected rank",rank(G))


def scaling():
    for n in (256, 1024, 4096, 16384):
        m = 15*n//32
        n1,m1,n2,m2 = split(n,m)
        N, P = comb(n,m), comb(n1,m1)*comb(n2,m2)
        # ceil(log2(4*n / floor(log2(n)))).
        b = ((4*n-1)//(n.bit_length()-1)).bit_length()
        B, H = 2**b, 2**(2*b-1)
        r = (max(n1,n2)+b-1)//b
        K = 1+2*r*(B-1)**2
        check((H+B-1)**r <= 2*H**r and H**r <= 2**n)
        print("  width check",n,"K upper",K,"k/d upper",4*K*((N+P-1)//P))


if __name__ == "__main__":
    for n,m in [(6,2),(7,2),(8,2),(10,4),(12,4)]:
        experiment(n,m,n<=8)
    unequal_heads()
    scaling()
    print("PASS")
