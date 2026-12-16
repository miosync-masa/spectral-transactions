"""SGTT. Exact incidence tests and ball certificates for the transverse gap.

python3 -O spectral_transactions/verify_transverse_223.py
Requires python-flint. The calculated bounds are not spectral point estimates.
"""
from collections import Counter
from itertools import combinations
from math import comb
from flint import arb, ctx

ctx.prec = 160
ln2 = arb(2).log()


def check(test, *data):
    if not test:
        raise ArithmeticError(data)


def H(x):
    return -(x*x.log() + (1-x)*(1-x).log())/ln2 if x != 0 and x != 1 else arb(0)


def masks(n, m):
    return [sum(1 << i for i in sub) for sub in combinations(range(n), m)]


def rectangles():
    types = incidences = 0
    for n in range(2, 11, 2):
        halves = masks(n, n//2)
        for m in range(n//2+1):
            words = masks(n, m)
            expected = comb(n, m)*comb(n-m, m)
            for j in range(m+1):
                hits = Counter()
                for u in halves:
                    left = [x for x in words if (x & u).bit_count() == j]
                    right = [y for y in words if (y & u).bit_count() == m-j]
                    check(len(left) == len(right) == comb(n//2, j)*comb(n//2, m-j))
                    hits.update((x, y) for x in left for y in right if not x & y)
                count = comb(m, j)**2*comb(n-2*m, n//2-m)
                check(len(hits) == expected and set(hits.values()) == {count}, n, m, j)
                types += 1
                incidences += sum(hits.values())
    print("rectangle types and incidences", types, incidences)


d = arb(1)/25
A = arb(3).log()/ln2-1-H(d)
K = -(4*d*(1-d)).log()/(2*ln2)
B = (arb(1)/2-d)*((1-d)/d).log()/ln2


def coefficient(c, w, gamma):
    # c and the positive root factor 2A/(m+sqrt(...)) are increasing
    # and decreasing, respectively, in c. Bound them separately.
    m = K+B*gamma
    return 4*c*A*A / (w**4 * (m+(m*m+4*c*A*gamma).sqrt())**2)


def certificates():
    check(A > 0 and K > 0 and B > 0)
    limit = A*A/(64*ln2*K*K)
    check(limit > arb("0.00144942518"))
    print("lower coefficient in liminf", limit)
    # For 0 < |h| <= 1/10, w <= 2.005 and 0 < gamma <= 1/400.
    w, g = arb("2.005"), arb(1)/400
    c0 = 1/(4*ln2)
    # The denominator uses maximal c0. Lower-bound the numerator separately.
    bound = (1-g)*coefficient(c0, w, g)
    check(bound > arb("0.0014"))
    print("uniform coefficient through |h|=0.1", bound)
    for power in range(1, 8):
        h = arb(1)/10**power
        w = 1+(1+h*h).sqrt()
        g = (h/w)**2
        c = (1-g)*c0
        m = K+B*g
        t = 2*A*g/(m+(m*m+4*c*A*g).sqrt())
        low = coefficient(c, w, g)*h**4
        check((low-c*t*t).contains(0) and (low-A*g+m*t).contains(0))
        check(low > arb("0.0014")*h**4 and g < h**2/4)
        print("h=1e-"+str(power), "lower", low.str(10), "upper", g.str(10))


def tangents():
    n = 0
    for j in (0, 1, 5, 40, 90, 99):
        g = arb(j)/100
        for i in range(1, 100):
            t = arb(i)/100
            R = (1-t)*(1-H(d))+(1+g)*(H(d*(1-t))+H((1-d)*(1-t)))/2
            check(R < 1+g*H(d)+(K+B*g)*t)
            check(1-H((1-t)/2) > t*t/(2*ln2))
            n += 1
    print("tangent and binary entropy samples", n)


if __name__ == "__main__":
    rectangles()
    certificates()
    tangents()
    print("PASS")
