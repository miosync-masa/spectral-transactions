#!/usr/bin/env python3
"""R64. Cost of a shared direction across digits (complex vector spaces).
Uses python-flint, as in R63. No large block or input tensors are allocated.
"""
from collections import Counter, defaultdict
from itertools import product
from math import comb, factorial, prod

from flint import arb as R, ctx, fmpz_mat
from verify_symmetric_power_crossing import size, log, check, de_by_dp, words

ctx.prec = 230


def partitions(n, bound=None):
    if n == 0:
        yield ()
        return
    for m in range(min(n, bound or n), 0, -1):
        for tail in partitions(n-m, m):
            yield (m,) + tail


def mod_rank(k):
    # D forms modulo the common direction s. Only the exponent choices remain.
    poly = [1]
    for m in k:
        poly = [sum(poly[max(0, j-m):j+1]) for j in range(len(poly)+m)]
    return poly[sum(k)//2]


def labels(h, p):
    D = size(h, p)
    for u in range(p+1):
        K, full = size(h, p-u), comb(2*u, u)
        hist = Counter()
        for k in partitions(2*u):
            den = prod(factorial(i) for i in Counter(k).values())
            multiplicity = comb(h, len(k))*factorial(len(k))//den
            hist[mod_rank(k)] += multiplicity
        check(sum(hist.values()) == size(h,2*u))
        for cap, count in hist.items():
            check(1 <= cap <= full and K*full <= D)
            yield count, K, full, cap


def block_certificate():
    h, p = 2282018, 10
    D = size(h,p)
    q = R(size(h,p-1))/D
    check(size(h,p-1)*(h+p-1) == p*D)
    rows = list(labels(h,p))
    print("node groups",len(rows),"single slot bad fraction",q.str(14))

    def masses(a,z,beta=0):
        # log2 of each one-slot moment, including the projected-width factor.
        # z=0 denotes the projection forbidding every occurrence of s.
        f = 1-q+q*z**(R(2)/3)
        common = R(0)
        surcharge = R(0)
        for m,K,full,r in rows:
            scale = R(K)*(r+z*(full-r))/(D**3)
            weight = (m*K) * scale**a * R(K)**beta
            common += weight
            surcharge += weight * (R(K*full)/D)**2
        return log(common)-R(3)/2*a*log(f), log(surcharge)-(R(3)/2*a+1)*log(f)

    base = R("0.658352911820")
    z = R(1)/1024
    b = 2**34
    z23 = z**(R(2)/3)
    mode = (b+1)*q*z23/(1-q+q*z23)
    j = int(mode.floor().unique_fmpz())
    check(j < mode < j+1)
    print("block",b,"mode",j,"z",z.str(9))
    check(masses(R("0.658352970700"),R(1))[0]>0)
    check(masses(R("0.658352970701"),R(1))[0]<0)
    # This comparison is between the two moment formulas, not optimal costs.
    check(masses(R("0.658352911850"),R(0))[0]>0)
    l0,y0=masses(R("0.658352911860"),R(0))
    check(2*b*l0 < -1 and 2+2*b*y0 < -1)
    print("zero allowance reference: 0.658352911850 < root < 0.658352911860")
    for beta,eps in [("0","0"),(".27",".028"),(".39",".059"),(".48",".092"),(".53",".112")]:
        a = base + R(eps)
        L,Y = masses(a,z,R(beta))
        main = 3*a*log(b+1) + 2*b*L
        extra = 2+(3*a+2)*log(b+1) + 2*b*Y
        print("beta",beta,"log moments",L.str(11),Y.str(11),
              "log2 block bounds",main.str(10),extra.str(10))
        check(main < -1 and extra < -1)


def toy():
    # h=4, p=1. Use D and E basis (s,x1,x2,x3), and its dual
    # (e4,e1-e4,e2-e4,e3-e4) at B and A. The first factor is special.
    h = 4
    lin = [(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,-1,-1,-1)]
    dual = [(1,1,1,1),(1,0,0,0),(0,1,0,0),(0,0,1,0)]
    check(all(sum(lin[k][i]*dual[j][k] for k in range(h)) == (i==j)
              for i,j in product(range(h),repeat=2)))
    slots = []
    for k in words(h,2):
        de = de_by_dp(k)
        # de_by_dp divides by no factorials or powers of two. For degree 2
        # reconstruct the projected row entries using integer substitutions.
        mat = [[sum(v * lin[d.index(1)][i] * lin[e.index(1)][j]
                    for (d,e),v in de.items()) for j in range(h)] for i in range(h)]
        check(fmpz_mat(mat).rank()==2 and fmpz_mat(mat[1:]).rank()<=mod_rank(k))
        values = [sum(x*y for x,y in zip(v,k)) for v in dual]
        denom = 4*prod(map(factorial,k))
        slots.append((values,mat,denom))
        if k == (2,0,0,0):
            repeated = mat
    ij = list(product(range(h),repeat=2))
    pair = [[repeated[i][k]*repeated[j][l] for k,l in ij] for i,j in ij]
    check(fmpz_mat(pair).rank()==4 and fmpz_mat(pair[1:]).rank()==3)
    # Check the projected output INCLUDING the Y terms. The rank test
    # above checks the saving on one individual repeated node pair.
    single = defaultdict(int)
    for values,mat,denom in slots:
        for a,b,d,e in product(range(h), repeat=4):
            single[a,b,d,e] += (8//denom)*values[a]*values[b]*mat[d][e]
    for a,b in ij:
        single[a,b,a,b] -= 8
    kept = [(k,v) for k,v in single.items() if v]
    joint = defaultdict(int)
    for ((a,b,d,e),s),((aa,bb,dd,ee),t) in product(kept,repeat=2):
        if (b,bb)!=(0,0) and (d,dd)!=(0,0):
            joint[(a,aa),(b,bb),(d,dd),(e,ee)] += s*t
    goal = {(a,b,b,a):64 for a in ij for b in ij[1:]}
    check(joint == goal)
    print("two digits: repeated DE rank 4 -> 3, output width 16 x 15, exact entries",len(goal))


def budget_test():
    # A finite check of the extra-branch accounting for capacity failures.
    for A,K,R0 in product(range(1,18), repeat=3):
        if K*R0<=A:
            continue
        if K<=A:
            width = A//K
            parts = (R0+width-1)//width
        else:
            parts = ((K+A-1)//A)**2*R0
        check(parts*A*A<=4*(K*R0)**2)
    print("integer splitting tests passed")


if __name__=="__main__":
    toy()
    budget_test()
    block_certificate()
    print("PASS R64")
