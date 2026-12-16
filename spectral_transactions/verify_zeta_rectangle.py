"""Exact finite and interval checks for SGTT, Z and trapezoid copying.

python3 -O spectral_transactions/verify_zeta_rectangle.py
The envelope is an upper bound. No unknown spectral prices are sampled.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb
from flint import arb, ctx, fmpz_mat

ctx.prec = 220
LN = arb(2).log()


def check(ok, *data):
    if not ok:
        raise ArithmeticError(data)


def incidence(n):
    words = [[sum(1 << i for i in s) for s in combinations(range(n), m)]
             for m in range(n+1)]
    cells = 0
    for a in range(n+1):
        for b in range(n-a+1):
            X, Y = words[a], words[b]
            mat = [[int(not x & y) for y in Y] for x in X]
            N = sum(map(sum, mat))
            check(N == comb(n, a)*comb(n-a, b))
            check(fmpz_mat(mat).rank() == min(len(X), len(Y)))
            # Exchanging the two sides in the second factor places
            # both concatenated words in the same layer of 2n.
            for i, x in enumerate(X):
                for j, y in enumerate(Y):
                    zeta = int(x & ((2**n-1) ^ y) == x)
                    check(zeta == mat[i][j])
                    large_x, large_y = x+(y << n), y+(x << n)
                    check(large_x.bit_count() == large_y.bit_count() == a+b)
                    check(int(not large_x & large_y) == zeta)
            cells += N
    check(cells == 3**n)
    return cells


def geometry():
    # Top height (1+r)h; the two individual triangles have equal cost.
    tested = 0
    for i in range(1, 13):
        p = Q(i, 100)
        h, R = 2*p/(1-p*p), (1+p*p)/(1-p*p)
        data = []
        for j in range(21):
            z = p+(1-p)*Q(j, 20)
            k = h*(1-z*z)/(2*z)
            r = (1-k)/(1+k)
            d = (1+r)*h*(1+z*z)/(2*z)
            check(d**2 == (1-r)**2+((1+r)*h)**2)
            data.append((r, d))
        check(data[0][0] == 0 and data[-1][0] == 1)
        for (r, d), (q, e) in combinations(data, 2):
            distance = (q-r)*R
            check(distance**2 == (q-r)**2 + ((q-r)*h)**2)
            forward, reverse = e+distance-d, d+distance-e
            check(forward >= 0 and reverse >= 0)
            dw = (1+q+e)-(1+r+d)
            check(forward-dw == (q-r)*(R-1))
            tested += 1
    # Fixed top height instead, arbitrary intermediate apex (0,k).
    for i in range(1, 13):
        height = Q(i, 20)
        for j in range(1, 13):
            v = Q(j, 13)
            dx = height*(1-v*v)/(2*v)
            r = 1-dx
            if r < 0:
                continue
            d = height*(1+v*v)/(2*v)
            for l in range(13):
                u = Q(l, 13)
                k = 2*u/(1-u*u)
                R = (1+u*u)/(1-u*u)
                # sqrt(r^2+(height-k)^2) need not be rational.
                # Check triangle inequalities and the constant term.
                b2 = r*r+(height-k)**2
                check((R-d)**2 <= b2 <= (R+d)**2)
                check(1+R+(d-R)-(1+r+d) == -r)
                tested += 1
    return tested


def H(x):
    return -(x*x.log()+(1-x)*(1-x).log())/LN


def envelope(h):
    R = (1+h*h).sqrt()
    shift = h*h/(R+1)
    lo, hi = arb(0), arb(1)/3
    def diff(t):
        return H(t)+1-t-(1+shift/h)*H((1-t)/2)
    for _ in range(145):
        t = (lo+hi)/2
        val = diff(t)
        check(val > 0 or val < 0)
        if val < 0:
            lo = t
        else:
            hi = t
    check(diff(lo) < 0 and diff(hi) > 0)
    t = lo.union(hi)
    # The second branch is concave and increasing up to the crossing.
    check(h*((1-t)/(2*t)).log()-t.atanh() > 0)
    bound = 1-(h+R)*(1-H((1-t)/2))/shift
    check(bound > 0 and bound < 1)
    print(h.str(5), t.str(12), bound.str(13))


if __name__ == "__main__":
    print("incidences", sum(incidence(n) for n in range(1, 9)))
    print("geometry", geometry())
    Z = fmpz_mat([[1, 1], [0, 1]])
    M = fmpz_mat([[1, 1], [1, 0]])
    check(M*fmpz_mat([[0, 1], [1, 0]]) == Z)
    check(fmpz_mat([[1, 0], [-1, 2]])*M == fmpz_mat([[1, 1], [1, -1]]))
    print("h, crossing, upper envelope for rho (not rho itself)")
    for den in (1, 2, 4, 10, 100, 1000, 10000):
        envelope(arb(1)/den)
    print("PASS")
