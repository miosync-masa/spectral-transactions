"""Finite audits for Proposition F. Requires python-flint.

No numerical estimates of unknown Euclidean spectral prices are used.
"""
from itertools import product
from fractions import Fraction as Q
from flint import arb, ctx

ctx.prec = 200
ln2 = arb(2).log()
L = arb(3).log()/ln2


def check(v, *context):
    if not v:
        raise ArithmeticError(context)


def H(x):
    return -(x*x.log() + (1-x)*(1-x).log())/ln2


def F_checks():
    counts = [0, 0, 0]
    for j in range(1, 101):
        s = arb(j)/301
        g = s*s
        for i in range(1, 101):
            u = arb(i)/100
            x = u*s
            loss = (1-g)*(1-H((1-x)/2))/g
            check((1-g)*u*u/(2*ln2) < loss < u*u/(2*ln2), j, i)
            counts[0] += 1
            B = u
            w = B*ln2
            lower = w*B - (1-g)*(1-H((1-w*s)/2))/g
            check(lower > ln2*B**2/2, i, j)
            counts[1] += 1
            # Real spectral example: weighted quantum functional.
        lo, hi = arb(0), arb(1)/3
        for _ in range(115):
            t = (lo+hi)/2
            r = (1-g)*t.atanh()-g*((1-t)/(2*t)).log()
            check(r > 0 or r < 0)
            if r < 0:
                lo = t
            else:
                hi = t
        t = lo.union(hi)
        B = H(s)-s
        A = ((1-g)*H((1-t)/2)+g*(H(t)+1-t)-1)/g
        check(ln2*B**2/2 < A < B < L-1)
        counts[2] += 1
    print("entropy inequalities, lambda choices, quantum examples", counts)


def copy_audit():
    checked = 0
    for n in range(1, 8):
        for c in product(range(3), repeat=n):
            # Each C word identifies a unique incident pair. A contraction
            # after copying x and y supplies its matrix coefficient.
            x = tuple(int(i == 2) for i in c)
            y = tuple(int(i == 1) for i in c)
            check(all(i+j <= 1 for i, j in zip(x,y)))
            check(tuple(2*i+j for i,j in zip(x,y)) == c)
            # Exponents on the two lower legs select the anti-diagonal.
            weight = n-sum(x)-sum(y)
            check(weight == c.count(0))
            checked += 1
    print("support, copying and degeneration terms", checked)
    # Exact rationals: h and rho parametrized so both lengths are rational.
    # R^2=1+h^2 and D^2=(1-rho)^2+(1+rho)^2 h^2.
    cases = 0
    for i in range(1, 13):
        p = Q(i, 100)
        h = 2*p/(1-p*p)
        R = (1+p*p)/(1-p*p)
        for j in range(1, 21):
            z = p+(1-p)*Q(j,20)
            k = h*(1-z*z)/(2*z)
            rho = (1-k)/(1+k)
            D = (1+rho)*h*(1+z*z)/(2*z)
            check(0 < rho <= 1 and R*R == 1+h*h)
            check(D*D == (1-rho)**2+(1+rho)**2*h*h)
            copy = (D+rho*R-R)/2
            hull = 1+rho+D
            check(copy >= 0 and 2*R+2*copy-hull == (1+rho)*(R-1))
            check(1+R+2*copy-hull == rho*(R-1))
            cases += 1
    print("exact trapezoid geometry identities", cases)


if __name__ == "__main__":
    F_checks()
    copy_audit()
    print("PASS")
