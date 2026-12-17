#!/usr/bin/env python3
"""R62. Independent checks of R61. Python 3.10+, no nonstandard modules.

Part I contracts a sparse test cell, using the *actual* physical wire capacity
for n=31. It tests the three types of a mixed-depth h=4 tree (threshold 5).
The cell is a small local fixture, not the large-b asymptotic allocation.
Tensor entries factor into a tag/history routing table and the signed digit
matrices. Enumerating the former once for each type avoids redoing identical
joins for every choice of X vectors or translated suffix interval.
Part II uses integral recurrence checks and rational root isolation.
No imports from verify_asymmetric_crossing. No reliance on Python asserts.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Rat
from itertools import combinations, product
from math import comb, factorial


def require(ok, *info):
    if not ok:
        raise AssertionError(info)


def words(n, k):
    return [sum(1 << i for i in ids) for ids in combinations(range(n), k)]


def bits(x):
    return [1 << i for i in range(x.bit_length()) if x >> i & 1]


# Fixed test cell. n0=11, m0=1, r=4, ell=9, g=5, z=2, q=3.
ALL = (1 << 11) - 1
POOL = words(10, 3)
P = len(POOL)
H = 4
K = 2 * comb(7, 4)
L = 1 << 32
OUTSIDE = words(11, 5)
# The four retained anchors form two disjoint pairs. Other anchors can
# all use a third colour, which is discarded. The ranks are the tag IDs.
ANCHOR = (7, 56, 448, 515)
COLOR = {a: a // 2 for a in range(4)}
PAIRS = [(a, c) for a, c in product(COLOR, repeat=2) if COLOR[a] == COLOR[c]]
EXT = [(u, v) for u, v in product(bits(ALL), repeat=2) if u != v]


def make_tables(hsize):
    """Sparse inverse for the two endpoint parties, and an injection on anchors."""
    F = {}
    inv = {}
    for a, mask in enumerate(ANCHOR):
        F[a] = next(w for w in words(10, 5) if (w & mask) == mask and w not in F.values())
        candidates = [w for w in POOL if not w & mask and w & ANCHOR[a ^ 1]]
        require(len(candidates) >= hsize)
        for number, w in enumerate(candidates[:hsize]):
            key = COLOR[a], w
            require(key not in inv)
            inv[key] = a, number
    require(len(set((1023 ^ F[a], F[c]) for a, c in PAIRS)) == len(PAIRS))
    require(len(set((F[a], 1023 ^ F[c]) for a, c in PAIRS)) == len(PAIRS))
    return inv


def tag(p, a, high):
    return P * ((p >> 5) if high else (p & 31)) + a


def endpoint_rows(Z, color, inv, ssets, left):
    """Factor the two maps on a common input p (or z) by their local support.

    A uses p0 and the history inferred from p1 and c, D uses the complement
    predicted from Z and p0, and c. B and E have the reverse roles.
    Neither pair can access the true remote word. Retain *every* possible
    history and independently iterate the two endpoint suffix choices.
    """
    sset, other = ssets if left else ssets[::-1]
    history = defaultdict(list)
    for c in COLOR:
        if COLOR[c] != color:         # D/E checks own anchor against its wire
            continue
        for w in POOL:                # p1 on the left, z2 on the right
            entry = inv.get((COLOR[c], w))
            if entry is not None:
                guess, number = entry
                history[guess, c].append((w, number))
    rows = defaultdict(list)
    for p in OUTSIDE:
        if Z & p:
            continue
        predicted = ALL ^ Z ^ p
        for guess, c in history:
            first = tag(p, guess, not left)
            second = tag(predicted, c, left)
            for i, j in product(range(len(sset)), range(len(other))):
                keys = first + sset[i], second + other[-1] - other[j]
                rows[keys].append((p, guess, c, i, j))
    return rows, history


def decode(u, v, f, e, ssets):
    """The C map. Its only input is the four wire labels. No p,z or truth flag."""
    du, ac = u
    dv, bc = v
    Z, color, sigma, cd = f
    if f[:3] != e[:3]:
        return None
    ce = e[3]
    def pair(a, b, sset):
        twice = a + b - sset[-1]
        if twice < 0 or twice % 2 or a - twice // 2 not in sset:
            return -1, -1
        return divmod(twice // 2, P)
    lo, a = pair(ac, ce, ssets[0])
    hi, c = pair(bc, cd, ssets[1])
    if COLOR.get(a) != color or COLOR.get(c) != color or lo >= 32 or hi >= 64:
        return None
    p = lo + (((ALL ^ Z) >> 5 ^ hi) << 5)
    z = (hi << 5) + (((ALL ^ Z) & 31) ^ lo)
    if (Z & (p | z)) or p & z or p.bit_count() != 5 or z.bit_count() != 5:
        return None
    x = bits(p)[du]  # number the five 4-deletions by the one retained point
    y = bits(z)[dv]
    rem = bits(ALL ^ x ^ y)
    if (p ^ x) != sum(rem[:4]) or (z ^ y) != sum(rem[4:8]):
        return None
    return x, y, a, c


def inverse_C(x, y, a, c, i, j, sigma, ssets):
    """Enumerate the sparse nonzero C columns by inverse indexing."""
    sset, other = ssets
    rem = bits(ALL ^ x ^ y)
    p, z, Z = x | sum(rem[:4]), y | sum(rem[4:8]), rem[8]
    ta, tb = tag(p, a, False), tag(z, c, True)
    u = bits(p).index(x), ta + sset[i]
    v = bits(z).index(y), tb + other[j]
    f = Z, COLOR[c], sigma, tb + other[-1] - other[j]
    e = Z, COLOR[a], sigma, ta + sset[-1] - sset[i]
    return u, v, f, e


def routing(nx, ny, ssets, negative=False):
    """Contract every active column with every compatible physical input edge.

    C does not observe the suffix indices it checks. They index its support.
    The only joins across sides below are the original disjointness tests.
    """
    captured = []
    ni, nj = map(len, ssets)
    width = H ** ny
    inv = make_tables(width)
    f0 = L // max(5, 11 * K * (1 << nx))
    require(P * 64 < f0 // 2 and max(map(max, ssets)) < f0 // 2)
    groups = defaultdict(list)
    for (x, y), (a, c) in product(EXT, PAIRS):
        Z = bits(ALL ^ x ^ y)[-1]
        groups[Z, COLOR[a]].append((x, y, a, c))
    seen = mismatched = count = excluded = 0
    wanted = set(product(range(width), repeat=2))
    for (Z, color), flags in groups.items():
        left, lh = endpoint_rows(Z, color, inv, ssets, True)
        right, rh = endpoint_rows(Z, color, inv, ssets, False)
        for flag, i, j, sigma in product(flags, range(ni), range(nj), range(1 << nx)):
            u, v, f, e = inverse_C(*flag, i, j, sigma, ssets)
            require(decode(u, v, f, e, ssets) == flag)
            require(decode(u, v, f, (Z, 1-color, sigma, e[3]), ssets) is None)
            if nx:
                require(decode(u, v, f, (Z, color, 1 ^ sigma, e[3]), ssets) is None)
            seen += 1
            found = set()
            for (p, ah, c, sa, sd), (z, ch, a, sb, se) in product(left[u[1], f[3]], right[v[1], e[3]]):
                if p & z:
                    excluded += 1
                    continue
                for (p1, l), (z2, r) in product(lh[ah, c], rh[ch, a]):
                    if (p1 & ANCHOR[a]) or (z2 & ANCHOR[c]):
                        excluded += 1
                        continue
                    count += 1
                    observed = bits(p)[u[0]], bits(z)[v[0]], a, c
                    if (observed != flag or (ah, ch) != (a, c)
                            or (sa, sb, sd, se) != (i, j, j, i)):
                        mismatched += 1
                        if negative:
                            return mismatched
                        raise AssertionError((observed, flag, sa, sb, sd, se))
                    require((l, r) not in found)
                    found.add((l, r))
                    if flag == EXT[0] + PAIRS[0]:
                        captured.append((sa, sb, sd, se, l, r, sigma))
            require(found == wanted)
    require(seen == len(EXT)*len(PAIRS)*ni*nj*(1 << nx))
    require(count == seen * width**2 and mismatched == 0)
    require(not negative, "arithmetic-progression control failed to detect aliasing")
    print(f"cell X={nx} Y={ny} suffix={ni}x{nj} C-columns={seen} paths={count} rejected-blocks={excluded}")
    return captured, count

def sparse_digit(h):
    """(A,B,D,E) entries, produced by four endpoint maps and the C sign."""
    terms = []
    for i, j in combinations(range(h), 2):
        terms.append(({i: 1, j: 1}, {i: 1}, {j: 1}))
    for i in range(h):
        terms.append(({i: 1}, {i: 1}, {j: 1 if j == i else -1 for j in range(h)}))
    return terms


def digit_map(data, drop_bit=False, flip_sign=False, tie=False):
    result = Counter()
    if data is None:
        for l, r in product(range(H), repeat=2):
            if not tie or l == r:
                result[l, r, l, r] += (1 if flip_sign else -1)
    else:
        v, p, q = data
        for d, e in [(p, q), (q, p)][:1 if drop_bit else 2]:
            for a, b, i, j in product(v, v, d, e):
                result[a, b, i, j] += v[a]*v[b]*d[i]*e[j]
    return result


def mixed_tree(drop_bit=False, flip_sign=False, tie=False):
    # u=2 bits per digit, prices 3u-1=5, 2u=4. Stop at 5. A short
    # X is followed by a *residual* ordinary wire, not a new X or Y.
    X = [digit_map(data, drop_bit=drop_bit) for data in sparse_digit(H)]
    Y = digit_map(None, flip_sign=flip_sign, tie=tie)
    wire = {(a, b, b, a): 1 for a, b in product(range(H), repeat=2)}
    leaves = [(val, wire) for val in X] + [(Y, val) for val in X] + [(Y, Y)]
    out = Counter()
    for front, back in leaves:
        for first, second in product(front, back):
            index = tuple(H*u + v for u, v in zip(first, second))
            out[index] += front[first] * back[second]
    failures = sum(out[a, b, d, e] != int(a == e and b == d)
                   for a, b, d, e in product(range(H*H), repeat=4))
    return failures, len(leaves)


def patterns():
    # At h=8192 the coefficient depends only on the equality pattern.
    # For DE fixed, only {d,e} and singleton d or e can contribute.
    h = 8192
    classes = set()
    for item in product(range(4), repeat=4):
        order = list(dict.fromkeys(item))
        classes.add(tuple(order.index(i) for i in item))
    require(len(classes) == 15)
    for a, b, d, e in classes:
        pair = int(d != e and {a, b} <= {d, e})
        diag = sum((a == i == b)*((d == i)*(2*(e == i)-1) + (e == i)*(2*(d == i)-1))
                   for i in {d, e})
        require(pair + diag - (a == d and b == e) == (a == e and b == d))
    require(sum(comb(h, len(set(p))) * factorial(len(set(p))) for p in classes) == h**4)
    require(mixed_tree() == (0, 21))
    faults = [mixed_tree(**{param: True})[0] for param in ("drop_bit", "flip_sign", "tie")]
    require(min(faults) > 0)
    print(f"15 equality classes cover {h**4} entries. h=4 adaptive 21 leaves, 65536 entries, 0 errors")
    print("errors without second bit choice, with sign reversed, with histories tied:", faults)


M, RADIX = 33558528, 8192


def recurrence():
    # Coefficients of 1/(1-M z^38 - h z^26), by weighted prefix counts.
    length = 2048
    pref = [0] * length
    for x in range((length-1)//38 + 1):
        for y in range((length-1-38*x)//26 + 1):
            pref[38*x+26*y] += comb(x+y, x) * M**x * RADIX**y
    F = {v: 1 for v in range(-37, 1)}
    for T in range(1, length+1):
        F[T] = M * F[T-38] + RADIX * F[T-26]
        other = sum(mult * sum(pref[max(0,T-price):T])
                    for mult, price in ((M, 38), (RADIX, 26)))
        require(other == F[T], T)
    print("weighted stopping times 1..2048 agree with the generating series")


def log_enclosure(z, steps=50):
    w = (z-1)/(z+1)
    require(isinstance(w, Rat) and 0 < w < 1)
    lo = 2 * sum(w**(2*k+1)/(2*k+1) for k in range(steps))
    tail = 2*w**(2*steps+1)/((2*steps+1)*(1-w*w))
    return lo, lo+tail


def isolate():
    # z = 2^(2 alpha). Do not evaluate log, exp or real powers in floating point.
    def sign(num, den):
        return num**19 - RADIX*num**6 * den**13 - M*den**19
    a, b, den = 2, 3, 1
    require(sign(a, den) < 0 < sign(b, den))
    for _ in range(110):
        mid = a + b
        a, b, den = 2*a, 2*b, 2*den
        if sign(mid, den) > 0:
            b = mid
        else:
            a = mid
    require(sign(a, den) < 0 < sign(b, den))
    lo2, hi2 = log_enclosure(Rat(2))
    lo = log_enclosure(Rat(a,den))[0] / (2*hi2)
    hi = log_enclosure(Rat(b,den))[1] / (2*lo2)
    scale = 10**24
    floor = int(lo * scale)
    require(floor < lo*scale < hi*scale < floor+1)
    require(Rat(660081544367,10**12) < lo < hi < Rat(660081544368,10**12) < Rat(2,3))
    print(f"certified 0.{floor:024d} < alpha < 0.{floor+1:024d}")
    # Fixed-depth check: 2^(1/3)<1.26, so bound both radicals from above.
    c = Rat(126,100)
    require(c**3 > 2)
    rho_hi = (M * c**2 + (1 << 21)*c**2)/RADIX**2
    require(rho_hi < Rat(844,1000))
    # rho^3 is rational. The baseline exponent is 2/3 - log2(1/rho^3)/117.
    invcube = Rat(RADIX**6, 4*(M+(1 << 21))**3)
    u, v = log_enclosure(invcube)
    fixed_lo = Rat(2, 3) - v/(117*lo2)
    fixed_hi = Rat(2, 3) - u/(117*hi2)
    lower = int(fixed_lo*10**15)
    require(hi < fixed_lo < fixed_hi < Rat(lower+1,10**15) < Rat(2,3))
    print(f"fixed-depth factor < 0.844, exponent in (0.{lower}, 0.{lower+1})")


def end_to_end():
    # Copy the *actual* histories, common control bits and four suffix positions
    # from one flag's sparse contraction. Contract all 21 signed leaves here.
    total = 0
    groups, extra = divmod(L // (H**2), 3)
    require(extra == 1)
    for sets in product(((0, 1, 3), (0,)), repeat=2):
        net = Counter()
        size_i, size_j = map(len, sets)
        base = [0 if size == 3 else 3*groups for size in (size_i, size_j)]
        def wire(head, shift, pos):
            return head * (L // H**2) + shift + pos
        for nx, ny in [(1, 0), (1, 1), (0, 2)]:
            records, count = routing(nx, ny, sets)
            total += count
            for sa, sb, sd, se, left, right, sigma in records:
                def emit(a, b, d, e, weight):
                    key = (wire(a, base[0], sa), wire(b, base[1], sb),
                           wire(d, base[1], sd), wire(e, base[0], se))
                    net[key] += weight * (-1)**ny
                if not nx:
                    emit(left, right, left, right, 1)
                    continue
                for v, p, q in sparse_digit(H):
                    if sigma:
                        p, q = q, p
                    for a, b, d, e in product(v, v, p, q):
                        weight = v[a]*v[b]*p[d]*q[e]
                        if ny:
                            emit(H*left+a, H*right+b, H*left+d, H*right+e, weight)
                        else:
                            # Enumerate 16 interval pairs on the shorter leaf.
                            for i, j in product(range(H), repeat=2):
                                emit(H*a+i, H*b+j, H*d+j, H*e+i, weight)
        goal = {}
        for a, b, i, j in product(range(H**2), range(H**2), range(size_i), range(size_j)):
            u, v = wire(a, base[0], i), wire(b, base[1], j)
            goal[u, v, v, u] = 1
        require({k: v for k, v in net.items() if v} == goal, sets)
    require(routing(1, 0, ((0, 1, 2),)*2, negative=True) > 0)
    print("routing paths:", total, "signed contraction OK, AP alias detected in control")
    # Two X digits are not present at threshold 5. Explicitly check the
    # joint register for this additional type, including every bit string.
    records, _ = routing(2, 0, ((0, 1, 3),)*2)
    require(Counter(row[-1] for row in records) == {i: 9 for i in range(4)})


def ceildiv(a, b):
    return (a+b-1)//b


def resources():
    # Exhaustive stopping types of these finite instances, including the
    # edges of the floor(log) bins. Exactly check binomials at huge n
    # through the smaller parameter, not via Stirling approximations.
    tested = 0
    for b, ell, top in product((24, 25, 31, 64, 128, 257), (17, 18, 23, 40, 79, 111), (0,1)):
        n = ((ell << (b+1)) - 2 if top else ell << b) + ell % 2
        require(ell << b <= n < ell << (b+1) and (n-ell)%2 == 0)
        j = b-8
        threshold = j*(ell-16)
        for x in range(ceildiv(threshold,38)+1):
            for y in range(max(0,ceildiv(threshold-38*x,26)), (threshold+37-38*x)//26+1):
                weight = 38*x + 26*y
                if not ((x and weight-38 < threshold) or (y and weight-26 < threshold)):
                    continue
                lam = 13*(x+y)
                require(threshold <= weight <= threshold+37 and 2*lam <= weight)
                z, r = ceildiv(13*y+2, 2*j), ceildiv(lam,j)+4
                g, fixed = n//8, r-2*z
                n0, m0 = n-4*g-2*fixed, (n-ell)//2-2*g-fixed
                require(fixed >= 0 and 2*r < ell and 0 < z < g and 3*n0 >= n)
                require(n0 == 2*m0+ell and (n-ell)//2 == 2*(g-z)+m0+r)
                Q = comb(g+z,2*z)
                require(Q >= 4 << (13*y))
                D, W = comb(m0+r,r), comb(n0,ell-2*r)
                slots = max(D, (W*2*Q) << x)
                E = 20*(ell+b)
                require(slots <= 1 << (lam+E) and 4*(lam+E) <= n)
                require((n0+1)//2+2*g <= n//2+1)
                require(comb(n,ell) <= comb(n0,ell) << (2*ell))
                tested += 1
    for k in range(2, 513):
        # Digit alphabet 2^k with k digits and a fixed squared norm.
        upper_layers = 1+k*(1 << (2*k))
        exponent = (k+1)**2+1
        require(k*(k-1)+7*k+4 >= exponent + upper_layers.bit_length())
    print(tested, "admissible allocation types at bin edges, including ell=17")


if __name__ == "__main__":
    require(RADIX == 2**13 and 2*M == RADIX*(RADIX+1))
    patterns()
    end_to_end()
    resources()
    recurrence()
    isolate()
    print("PASS R62")
