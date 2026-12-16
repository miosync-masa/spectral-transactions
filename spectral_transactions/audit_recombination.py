"""Finite checks for the SGTT fixed-type recombination argument.
Python 3.10+. Integer tests, and analytic constants via python-flint 0.9.0.
Run python3 -B audit_recombination.py. Fails identically under python -O.
No spectral price is estimated. No input files or network required.
"""
from itertools import combinations, product
from collections import defaultdict
from math import comb
from random import Random
from flint import arb,ctx,fmpz_mat
ctx.prec=256


def check(p,*msg):
    if not p:
        raise AssertionError(msg)


def masks(n,m):
    return [sum(1<<i for i in s) for s in combinations(range(n),m)]


def certificates(n,m):
    # z=integer x+y=x XOR y for disjoint masks. Isolate by a public
    # family of linear hashes. A syndrome is accepted only if globally
    # unique in the full type, and only at its first successful trial.
    Z=masks(n,2*m)
    k=len(Z)
    ell=(2*k-1).bit_length()
    rng=Random(1000*n+m)
    for attempt in range(100):
        trials=[]
        covered=set()
        for j in range(k.bit_length()):
            rows=[rng.randrange(1<<n) for _ in range(ell)]
            values=[sum(((x&a).bit_count()%2)<<i for i,a in enumerate(rows))
                    for x in range(1<<n)]
            bins=defaultdict(list)
            for z in Z:
                bins[values[z]].append(z)
            use={h:b[0] for h,b in bins.items() if len(b)==1 and b[0] not in covered}
            covered.update(use.values())
            trials.append((values,use))
            if len(covered)==k:
                return trials
    raise AssertionError("could not isolate type")


def crossed(n,m,X,pairs):
    # Illustrate the five-party transaction at the 15 cuts, in order ABCDE.
    # The global GHZ branch is omitted. L is the SAME on both sides.
    N=len(X)
    K=len(pairs)
    L=2**(n+1)
    H=fmpz_mat([[int(not (x&y)) for y in X] for x in X])
    check(H.rank()==N)
    for mask in range(1,16):
        A,B,C,D,E=[(mask>>i)&1 for i in range(5)]
        u=1 if A==D==B==E else (K if A!=D and B!=E else N)
        v=1 if A==B==C else (K if A==B else N)
        source=u*L**sum(p!=C for p in [A,B,D,E])
        target=v*L**((A!=E)+(B!=D))
        check(source>=target,n,m,mask)
    # The two label restrictions isolate a whole induced matching,
    # without requiring the C party to see the two labels in advance.
    for x,y in pairs:
        check((x|y).bit_count()==2*m and x==(x|y)^y)
    for z in masks(n,2*m):
        sub=[x for x in X if x&~z==0]
        check(len(sub)==comb(2*m,m))
        check(all([y for y in sub if not (x&y)]==[x^z] for x in sub))


def tests():
    types=edges=weights=kept=0
    for n in range(1,11):
        for m in range(n//2+1):
            X=masks(n,m)
            pairs=[(x,y) for x in X for y in X if not x&y]
            N=len(X)
            d=comb(n-m,m)
            K=len(pairs)
            check(K==N*d)
            crossed(n,m,X,pairs)
            # Input CD|ABE and CE|ABD: columns belonging to different
            # singleton rows have disjoint supports. Target AB|C is diagonal.
            check(len({x for x,y in pairs})==len({y for x,y in pairs})==N)
            check(len({x+y+(x<<n) for x,y in pairs})==K)
            # Conditional cuts AD|BCE at fixed y and BE|ACD at fixed x.
            for pos in [0,1]:
                groups=defaultdict(set)
                for pair in pairs:
                    groups[pair[pos]].add(pair[1-pos])
                check(len(groups)==N and {len(z) for z in groups.values()}=={d})
            trials=certificates(n,m)
            for x,y in pairs:
                zz=[accept[H[x]^H[y]] for H,accept in trials if H[x]^H[y] in accept]
                check(zz==[x+y])
                z=zz[0]
                # Ancilla size 3 for exhaustive tests of shifts.
                # u=x+j and v=y+k are the two incoming indices at C.
                for j,k in product(range(3),repeat=2):
                    u=x+j
                    v=y+k
                    left=2*x*x-4*u*x
                    right=2*y*y-4*v*y
                    center=(u-v)**2+2*(u+v)*z-z*z
                    e=left+right+center
                    check(e==(j-k)**2)
                    if not e:
                        check((z+u-v,z-u+v)==(2*x,2*y))
                        kept+=1
                    weights+=1
            types+=1
            edges+=K
    check(kept==3*edges)
    print("types, edges, shift weights, recovered terms",types,edges,weights,kept)
    print("five-party flattenings checked",types*15)


def copytest():
    # Polynomial product tensor P_s,s. First coordinate i goes to C.
    total=0
    for s in (2,4,8,16,32):
        for a,i,j in product(range(s),repeat=3):
            k=i+j
            e=i*i+(a*a+2*a*j)-2*a*k
            check(e==(i-a)**2)
            if e==0:
                check(i==a and k-a==j)
            total+=1
    print("hash-copy weights",total)


def lg(x):
    return arb(x).log()/arb(2).log()


def H(t):
    return -t*lg(t)-(1-t)*lg(1-t)


def geometry():
    print("k, t=h/4, r=h/log2(1/h), local LB/q, local UB/q, controlled LB/q, controlled UB/q")
    for k in (5,10,20,40,80):
        h=arb(2)**(-k)
        t=h/4
        r=h/k
        R=(1+h*h).sqrt()
        q=h*h/(R+1)
        D=((1-r)**2+(1+r)**2*h*h).sqrt()
        g=4*r/((1+r)*R+D)
        a=H((1-t)/2)
        b=1-t+H(t)
        c=b-a
        check(c>0 and H(t)>c)
        local_lo=2*r*c+r*q*b
        local_hi=2*r*R*H(t)+2*r*q
        ctrl_lo=g*c
        ctrl_hi=g*H(t)
        check(local_hi>local_lo and ctrl_hi>ctrl_lo)
        # U Crofton = a W_r + c(1+r)q. V Crofton = a W_0 + c q.
        diff=(2*r+(2*r+r*r)*(R+1))*q/(D+R-r)
        check((g*c-a*diff-r*q*c-(2*r*c-b*diff)).contains(0))
        print(k,*[(x/q).str(9) for x in (local_lo,local_hi,ctrl_lo,ctrl_hi)])


if __name__=="__main__":
    tests()
    copytest()
    geometry()
    print("PASS")
