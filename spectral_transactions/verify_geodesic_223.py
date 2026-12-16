"""Exact finite checks for the S223/P223 geodesic criterion (stdlib Python 3).

Run with python3 -O spectral_transactions/verify_geodesic_223.py.
No spectral values are estimated. Check local maps and scalar certificates.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb, prod


def check(ok, *case):
    if not ok:
        raise ArithmeticError(case)


def cardinal(nodes, x):
    """All cardinal Lagrange polynomials evaluated at x."""
    return [prod((Q(x-v, u-v) for v in nodes if u != v), start=Q(1))
            for u in nodes]


def test_coefficients():
    # All mask-sector / shared-word incidences, both extremal shells included.
    count = 0
    for n in range(1, 4):
        M = 2**n
        for b, y in product(range(n+1), range(M)):
            active = [i for i in range(M) if bin(y ^ i).count('1') == b]
            D = comb(n, b)
            check(len(active) == D)
            for i in active:
                # t=D, lambda_i=i. The fixed sample nodes avoid all lambda_i.
                z = range(-2*D+1, 0)
                shared = [cardinal(active, s) for s in z]
                eps = [Q(j, D+1) for j in range(1, D+1)]
                at_zero = cardinal(eps, 0)
                result = {}
                for e, factor in zip(eps, at_zero):
                    x = [i+(j+1)*e for j in range(D)]
                    private = [cardinal(x, s) for s in z]
                    for j, u in enumerate(x):
                        out = cardinal(z, u)
                        wanted = cardinal(active, u)
                        for r, k in product(range(D), repeat=2):
                            actual = sum(l*a[r]*h[k] for l, a, h in
                                         zip(out, private, shared))
                            check(actual == (r == j)*wanted[k], n, b, y, i, e, j, r, k)
                            key = j, r, k
                            result[key] = result.get(key, 0) + factor*actual
                            count += 1
                for (j, r, k), value in result.items():
                    check(value == int(j == r and active[k] == i), n, b, y, i, j, r, k)
    return count


def test_tight():
    P = [(0, 0, 0), (0, 1, 1), (1, 0, -1), (1, 1, 0)]
    for n in range(1, 6):
        # q=2^m is the smallest power of 2 with q*2^n >= 3^n.
        m = (3**n-1).bit_length()-n
        q = 2**m
        check(q*2**(n-1) < 3**n <= q*2**n)
        freq = [{}, {}, {}]
        for indices in product(range(4), repeat=n):
            w = prod((1, 2, 2, 1)[i] for i in indices)
            A, B, C = [sum(P[i][j]*3**k for k, i in enumerate(indices))
                       for j in range(3)]
            for u in range(q):
                codes = (A+3**n*u, -B-3**n*u, C)
                check(sum(codes) == 0)
                for f, x in zip(freq, codes):
                    f[x] = f.get(x, 0)+w
        for f, size in zip(freq, (q*2**n, q*2**n, 3**n)):
            check(len(f) == size and set(f.values()) == {q*6**n//size})


def test_geometry():
    # Ordering, shared sites and all equal on a line, then actual planar grids.
    count = 0
    grid = list(product(range(4), repeat=2))
    for A, B, C in product(grid, repeat=3):
        def dist2(a, b):
            return sum((x-y)**2 for x, y in zip(a, b))
        ab, ac, bc = dist2(A, B), dist2(A, C), dist2(B, C)
        # Cross and dot use vectors CA, CB. No square-root rounding.
        x, y = (a-c for a, c in zip(A, C))
        u, v = (b-c for b, c in zip(B, C))
        between = x*v == y*u and x*u+y*v <= 0
        wire_max = ab-ac-bc >= 0 and (ab-ac-bc)**2 == 4*ac*bc
        check(between == wire_max, A, B, C)
        check((A == B or between) == (ab == 0 or wire_max))
        count += 1
    # Equilateral, epsilon=1/27. Multiply each log2 threshold by 81.
    # Prove both branches > 33/100100 bits using integer powers.
    # (33/100100 = 0.000329670...).
    a = Q(3, 2)**27 * Q(26**26, 27**27)**3 * 8
    b = Q(2**27 * 13**13 * 14**14, 27**27)
    for x in [a, b]:
        # Smaller exponent after reduction of 81 * 33/100100.
        s = Q(81*33, 100100)
        check(x.numerator**s.denominator > x.denominator**s.denominator << s.numerator)
    return count


if __name__ == '__main__':
    test_tight()
    print('tight labels and uniform marginals, n=1..5')
    print('moving-node coefficients, n=1..3:', test_coefficients())
    print('ordered triples on 4x4 grid:', test_geometry())
    print('equilateral gap > 33/100100 bits, exact integer certificate')
    print('PASS')
