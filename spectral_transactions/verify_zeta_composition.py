"""Finite checks for the zeta composition argument. No price oracle is used."""

from collections import Counter
from itertools import product
from math import comb, hypot, isclose


def check(ok, data):
    if not ok:
        raise AssertionError(data)


def mul(a, b):
    return tuple(a[2*i]*b[j] + a[2*i+1]*b[j+2]
                 for i in range(2) for j in range(2))


def det(a):
    return a[0]*a[3] - a[1]*a[2]


def kind(a):
    check(det(a), a)
    return sum(x != 0 for x in a)


def check_products():
    L, R, H = (1, 0, -1, 2), (1, 1, 1, 0), (1, 1, 1, -1)
    check(mul(L, R) == H, 'Tomar')
    for phi in range(-9, 10):
        if phi not in (0, 1):
            check(mul((1, 0, phi, 1-phi), R) == (1, 1, 1, phi), phi)
    mats = [a for a in product(range(-2, 3), repeat=4) if det(a)]
    kinds = {a: kind(a) for a in mats}
    table = Counter()
    for a, b in product(mats, repeat=2):
        i, j = sorted([kinds[a], kinds[b]])
        k = kind(mul(a, b))
        if i == 2:
            check(j == k, (a, b))
        if i == j == 3 and k == 4:
            # The zeros must use the same intermediate index for full support.
            check(a.index(0) % 2 == b.index(0) // 2, (a, b))
        table[i, j, k] += 1
    print('GL2 products:', sum(table.values()), sorted(table.items()))


def check_rank_caps():
    for n in range(1, 9):
        N = 2**n
        # Enumerate row degrees of L^tensor n and column degrees of R^tensor n.
        dl = [sum((x & y) == y for y in range(N)) for x in range(N)]
        dr = [sum((z & y) == 0 for y in range(N)) for z in range(N)]
        hist = Counter(a*b for a in dl for b in dr)
        check(hist == {2**j: comb(2*n, j) for j in range(2*n+1)}, n)
        for r in range(1, N+1):
            bound = sum(min(r, t)*count for t, count in hist.items())
            check((bound < N*N*r) == (r > 1), (n, r))
        print('n, rank cap, required:', n, bound, N**3)
    for n in (16, 64, 256, 1024):
        bound = sum(comb(2*n, j) * (1 << min(n, j)) for j in range(2*n+1))
        print('n, cap ratio:', n, bound / (1 << (3*n)))


def check_geometry():
    count = 0
    for h in (0.001, 0.1, 0.5, 1, 3, 20):
        optimum = h + hypot(1, h)
        for x, y in product(range(-12, 13), repeat=2):
            collapsed = h + sum(hypot(x/8-i/2, y/8-j*h/2)
                                for i, j in product((-1, 1), repeat=2))/2
            check(collapsed >= optimum - 1e-13, (h, x, y))
            if x == y == 0:
                check(isclose(collapsed, optimum), h)
            count += 1
    print('merged-site comparisons:', count)


if __name__ == '__main__':
    check_products()
    check_rank_caps()
    check_geometry()
