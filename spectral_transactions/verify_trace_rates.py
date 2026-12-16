"""Mixed-trace asymptotic constructions: independent checks (standard library).

All finite combinatorics and symbolic index bounds use integers. The rate
table alone uses floats and bisection. It is not used to prove inequalities.
"""
from itertools import combinations, product
from math import comb, log2
from collections import Counter


def check(ok,*args):
    if not ok:
        raise AssertionError(args)


def subsets(S,r):
    return list(map(frozenset, combinations(sorted(S),r)))


def greedy(targets, choices, hits):
    rem=set(targets)
    out=[]
    while rem:
        c=max(choices,key=lambda u: sum(hits(u,v) for v in rem))
        take={v for v in rem if hits(c,v)}
        check(take)
        rem-=take
        out.append(c)
    return out


def ap_test(F,max_tag):
    # A short concrete AP-free set for the finite wiring checks.
    # This digit construction is NOT used to bound asymptotic density.
    def acceptable(s):
        while s:
            if s%3==2:
                return False
            s//=3
        return True
    D=F//2-1
    S=[u for u in range(D+1) if acceptable(u)]
    check(max_tag+D<F)
    decoder={}
    for t,s in product(range(max_tag+1),S):
        decoder[t+s,t+D-s]=(t,s)
    check(len(decoder)==len(S)*(max_tag+1))
    # Test all pairs, including different offsets at the two endpoints.
    for t,i,e in product(range(max_tag+1),S,S):
        got=decoder.get((t+i,t+D-e))
        check(got==((t,i) if i==e else None))
    chunks=[range(i,min(i+len(S),F)) for i in range(0,F,len(S))]
    check([i for chunk in chunks for i in chunk]==list(range(F)))
    return len(S),len(chunks)


def padded_test():
    n,m,r=7,2,1
    L,ell=2**(n+1),n-2*m
    allpos=frozenset(range(n))
    V=subsets(allpos,m)
    targets={(x,y) for x,y in product(V,repeat=2) if not x&y}
    pairs=[(x,y) for x,y in product(subsets(allpos,r),repeat=2) if not x&y]
    pads=greedy(targets,pairs,lambda p,g:p[0]<=g[0] and p[1]<=g[1])
    accepted=Counter()
    H=4
    F=L//H
    s,blocks=ap_test(F,2**((n-2*r+1)//2)-1)
    paths=0
    color_sizes=[]
    for X,Y in pads:
        J=allpos-X-Y
        # Choose a small family of missing sets, each of size ell-2r.
        holes=greedy(subsets(J,ell),subsets(J,ell-2*r),lambda z,T:z<=T)
        colors=[J-Z for Z in holes]
        color_sizes.append(len(colors))
        check(len(colors)<=H and comb(m,r)<=H and H*F==L)
        flagwords=subsets(J,m)
        cut=len(J)//2
        low=frozenset(sorted(J)[:cut])
        high=J-low
        def tag(P,B):
            return sum(1<<i for i,a in enumerate(sorted(B)) if a in P)
        def expand(P,c):
            return P-subsets(P,r)[c]
        # C stores exactly one inverse description for each assigned target.
        program={}
        for x,y in sorted(targets,key=lambda e:(sorted(e[0]),sorted(e[1]))):
            if (x,y) in accepted or not (X<=x and Y<=y):
                continue
            x0,y0=x-X,y-Y
            c=next(j for j,U in enumerate(colors) if (x0|y0)<=U)
            extra=sorted(colors[c]-x0-y0)
            check(len(extra)==2*r)
            p,z=x0|frozenset(extra[:r]),y0|frozenset(extra[r:])
            a=subsets(p,r).index(p-x0)
            b=subsets(z,r).index(z-y0)
            key=(c,tag(p,low),tag(z,high),a,b)
            check(key not in program)
            program[key]=(x,y)
        # Exhaust the local forward map on all input words, colors and
        # flags, independently of the inverse program. AP pairs above
        # already enforce equality of each of the two residual wires.
        for p,z in product(flagwords,repeat=2):
            if p&z:
                continue
            for c,U in enumerate(colors):
                if not p<=U or not z<=U:
                    continue
                # E sees only z, c. D sees only p, c.
                tE=tag(U-z,low)
                tD=tag(U-p,high)
                check(tE==tag(p,low) and tD==tag(z,high))
                for a,b in product(range(comb(m,r)),repeat=2):
                    paths+=1
                    g=program.get((c,tE,tD,a,b))
                    if g is not None:
                        h=(X|expand(p,a),Y|expand(z,b))
                        check(h==g and not h[0]&h[1])
                        accepted[h]+=1
    check(accepted==Counter(targets))
    check(H**2*F**2==L**2)
    print("padded construction:",len(pads),"padding pairs, colors per pad",
          sorted(set(color_sizes)),"AP size",s,"residual blocks",blocks)
    print("  local flag paths",paths,"target edges",len(accepted),
          "exact terms after wire factors",len(accepted)*L**2)


def scale_checks():
    count=0
    for n in range(4,58):
        for m in range(1,(n-1)//2+1):
            N=comb(n,m)
            ell=n-2*m
            d=comb(n-m,m)
            W=comb(n,ell)
            check(W*comb(2*m,m)==N*d)
            for r in range(1,min(ell//2,m)+1):
                # Covering ratios for ordered pads, then for missing sets.
                P=comb(n,r)*comb(n-r,r)
                U=comb(n-2*r,ell-2*r)
                check(P*comb(n-2*r,m-r)*comb(n-m-r,m-r)
                      ==N*d*comb(m,r)**2)
                check(U*comb(n,2*r)==comb(n,ell)*comb(ell,2*r))
                count+=1
            if ell<=m:
                n0=n-3*ell
                N0=comb(n0,n0//2)
                N1=comb(3*ell,ell)
                d1=comb(2*ell,ell)
                check(N0*N1*d1<=N*d)
                check(N1==comb(3*ell,2*ell))
                check(d1*(2*ell+1)>=2**(2*ell))
                check(N0*(n0+1)>=2**n0)
    print("covering and load identities:",count,"integer parameter triples")


def H(x):
    return -x*log2(x)-(1-x)*log2(1-x) if 0<x<1 else 0.0


def rates(t):
    a=(1-t)/2
    lo,hi=0.0,t/2
    for _ in range(70):
        s=(lo+hi)/2
        if a*H(s/a)+H(2*s)<H(t):
            lo=s
        else:
            hi=s
    s=(lo+hi)/2
    F=a*H(s/a)
    C=H(t)-H(2*s)
    check(abs(F-C)<1e-12 and F+(1-2*s)/2<1)
    P=H(2*s)+2*s-2*F
    check(P>-1e-12)
    c=(1+t)/2*H(2*t/(1+t))
    return (t,c,s,P+2*max(F,C),c+H(a)-1-t)


if __name__=="__main__":
    padded_test()
    scale_checks()
    print(" t           old          s             padded       split")
    for t in [0.0001,0.001,0.01,0.05,0.1,0.2,1/3]:
        print(" ".join(f"{x:.10f}" for x in rates(t)))
    print("PASS")
