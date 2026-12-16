"""Exact grid decoding tests and Arb checks for the S223 maximizing type.

Run with python3 -O spectral_transactions/verify_optimizer_223.py (python-flint).
Quantum examples are evaluated separately from the Euclidean inequalities.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb
from random import Random

from flint import arb, ctx

ctx.prec = 200
ln2 = arb(2).log()


def check(test, *args):
    if not test:
        raise ArithmeticError(args)


def words(n, k):
    return [sum(1 << i for i in s) for s in combinations(range(n), k)]


def test_grid(n, m, split, first, seed):
    """Private row at A, private column at B. C knows both and the edge.

    Use independent random partitions. The indicator that both decodings
    succeed depends on the two words together, so it is applied at C only.
    """
    universe = words(n, m)
    sectors = words(n, split)
    N = comb(n, m)
    D = comb(split, first)*comb(n-split, m-first)
    k = 1+N//(4*D)
    rng = Random(seed)
    pairs = [(x, y) for x in universe for y in universe if not x & y]
    target = [(x, y) for x, y in pairs if
              (x % (1 << split)).bit_count() == first and
              (y % (1 << split)).bit_count() == first]
    cells = list(product(range(k), repeat=2))
    needed = {(i, j, x, y) for i, j in cells for x, y in target}
    output = Counter()
    conflicts = 0
    for _ in range(4*len(needed).bit_length()):
        rows, cols = defaultdict(list), defaultdict(list)
        inverse = {}
        for i, j in cells:
            p = rng.choice(sectors)
            order = sorted(range(n), key=lambda z: not (p >> z & 1))
            inv = {x: sum(((x >> z) & 1) << a for a, z in enumerate(order))
                   for x in universe if (x & p).bit_count() == first}
            check(len(inv) == D)
            inverse[i, j] = inv
            for x in inv:
                rows[i, x].append(j)
                cols[j, x].append(i)
        for i, j in cells:
            inv = inverse[i, j]
            for x, y in pairs:
                if x not in inv or y not in inv:
                    continue
                if len(rows[i, x]) != 1 or len(cols[j, y]) != 1:
                    conflicts += 1
                    continue
                key = (i, j, inv[x], inv[y])
                if key not in needed:
                    continue
                needed.remove(key)
                # A and B independently infer their missing labels.
                aa = (i, rows[i, x][0], inv[x])
                bb = (cols[j, y][0], j, inv[y])
                cc = key
                output[aa, bb, cc] += 1
        if not needed:
            break
    expected = Counter(((i, j, x), (i, j, y), (i, j, x, y))
                       for i, j in cells for x, y in target)
    check(not needed and output == expected and k > 1, n, m, first, seed)
    return len(output), conflicts


def H(t):
    return -(t*t.log()+(1-t)*(1-t).log())/ln2


def certify():
    d = arb(1)/40
    k = -(4*d*(1-d)).log()/(2*ln2)
    b = (arb(1)/2-d)*((1-d)/d).log()/ln2
    for gmax, y in [(arb(1)/400, arb("0.194")), (arb(0), arb("0.19549"))]:
        margin = (1+(-y).exp()/2).log()/ln2-H(d)-(k+b*gmax)*y
        check(margin > 0)
        print("y =", y.str(6), "margin", margin.str(12))
    # At t = gamma * y and gamma <= 1/400 the stronger gap bound
    # obtained by adding the A and B relative entropies is not assumed.
    check(ln2.sqrt()/2 < arb("0.41628"))


def quantum(h):
    g = (h/(1+(1+h*h).sqrt()))**2
    lo, hi = arb(0), arb(1)/3
    def residual(t):
        return (1-g)*t.atanh()-g*((1-t)/(2*t)).log()
    for _ in range(130):
        t = (lo+hi)/2
        r = residual(t)
        if r < 0:
            lo = t
        else:
            check(r > 0)
            hi = t
    check(residual(lo) < 0 and residual(hi) > 0)
    t = lo.union(hi)
    s = (1-g)*H((1-t)/2)+g*(H(t)+1-t)
    gap = 1+g*(arb(3).log()/ln2-1)-s
    check(t > arb("0.194")*g and t < (ln2*g).sqrt())
    check(gap > 0 and gap < g)
    print(*(x.str(10) for x in (h, t, t/h, gap/g)))


if __name__ == "__main__":
    counts = [test_grid(*case, seed) for case in
              [(8, 2, 4, 0), (8, 2, 4, 2), (10, 3, 6, 3), (10, 3, 4, 0),
               (12, 4, 6, 1)] for seed in range(8)]
    print("tests, terms, rejected collisions", len(counts),
          sum(n for n, _ in counts), sum(n for _, n in counts))
    certify()
    print("quantum only: |h|, t, t/|h|, G/gamma")
    for j in range(1, 7):
        quantum(arb(1)/(10**j))
    print("PASS")
