"""SGTT R20. Reproduce with python3 -B audit_trapezoid_uniformity.py.
Python 3.10+, python-flint 0.9.0. No estimated spectral price is used.
X_0=(X_r+r X_cross)/(1+r), with X_cross a two-site placement.
Input inequalities: OpenAI, Euclidean geometry in the asymptotic spectrum
of tensors, Theorem 1.1, Proposition 5.2 and Theorem 6.1.
The scalar envelope below is only a test of a system of inequalities.
"""
from itertools import combinations
from fractions import Fraction as F
from math import comb
from flint import arb, ctx

ctx.prec = 640


def check(truth, *info):
    if not truth:
        raise AssertionError(info)


def placements():
    cases = 0
    for a in range(11):
        for j in range(1, 13):
            r, h = F(a, 10), F(1, 2**j)
            x0 = (-1, 0, 1, 0, 0, h, 0, h)
            xr = (-1, 0, 1, 0, -r, (1+r)*h, r, (1+r)*h)
            cross = (-1, 0, 1, 0, 1, 0, -1, 0)
            check(all((1+r)*x == y+r*z for x,y,z in zip(x0,xr,cross)))
            cases += 1
    print("Exact labelled-placement identities", cases)


def cuts():
    cases = total = 0
    for n in range(1, 12):
        for m in range(n//2+1):
            words = [sum(1 << i for i in a) for a in combinations(range(n),m)]
            # For each nonzero |x,y,x,y> the AE vs BD position is ((x,y),(y,x)).
            # Distinct row and column indices certify the rank over any field.
            rows, cols = set(), set()
            for x in words:
                for y in words:
                    if not x & y:
                        check((x,y) not in rows and (y,x) not in cols)
                        rows.add((x,y))
                        cols.add((y,x))
            K = comb(n,m)*comb(n-m,m)
            check(len(rows)==len(cols)==K,n,m)
            cases += 1
            total += K
    print("Crossed ranks: cases, actual entries", cases,total)


def lg(x):
    return arb(x).log()/arb(2).log()


def g(x):
    return -x*lg(x)-(1-x)*lg(1-x)-x


def constants():
    # The analytic proof uses R < 1.005, D+R-r >= 1 on r <= 1/2.
    Rmax = arb("1.01").sqrt()
    check(2+arb("2.5")*(Rmax+1)<8)
    check(2*(Rmax+1)<5)
    check(arb(2).log()/2 < 1)
    # Scalar model on 0<=r<=1/2, 0<=height y<=1/5.
    # Q(s)=3s^2/4+2g(s/4), for s<=0.1.
    c=arb(3)/4
    check(c/100+2*g(arb(1)/40)<arb("0.35"))
    check((arb(1)+arb("0.4")**2).sqrt()*arb(".9")<1)
    check(lg(40)/2>1)
    check(arb(".35")+4*c*c/10<2*arb(".9"))
    check((2*c-arb(".5"))**2/(4*c)<1/(1+Rmax))
    print("Outward-rounded constants OK")


def samples():
    c=arb(3)/4
    count=0
    for j in range(1,70):
        s=arb(j)/700
        Q=c*s*s+2*g(s/4)
        for i in range(21):
            r=arb(i)/40
            for k in range(11):
                y=arb(k)/50
                D=((1-r)**2+y**2).sqrt()
                # Squared gradient of the branch after subtracting D.
                sq=((1-r)/D-Q)**2+(2*c*s-y/D)**2
                check(sq<1,j,i,k)
                count+=1
    print("Scalar copy-gradient samples",count)
    print("k, bound at r=h^(3/2), scalar J0-Jr at r=h/log2(1/h)")
    for k in (8,16,32,64,128,256):
        h=arb(2)**(-k)
        R=(1+h*h).sqrt()
        q=h*h/(1+R)
        r=h/k
        D=((1-r)**2+(1+r)**2*h*h).sqrt()
        check(r<arb(".5") and h<arb(".1"))
        # For s>=2h the tangent contributes <=2. Below 2h, g(s/4)
        # >= (s/4) log2(1/h). Complete the square in s.
        upper=(2*c*(1+r)-arb(".5"))**2/(4*c*(1+r))
        check(upper < 1/(R+1))
        check((1+r)**2/(D+1-r) > upper)
        jump=c*(1+R)-1+r
        check(jump>arb(".5"))
        # Bound for real prices using t<=h from the star upper bound.
        rr=h*h.sqrt()
        err=8*rr+5*rr*(lg(1/h)+lg(arb(1).exp()))/h
        check(2*rr*g(h)/q+8*rr < err)
        print(k, err.str(7), jump.str(8))


if __name__ == "__main__":
    placements()
    cuts()
    constants()
    samples()
    print("PASS")
