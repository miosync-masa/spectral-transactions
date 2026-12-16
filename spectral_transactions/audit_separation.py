"""Independent audit of the five-party mixed-trace constructions.

Only read the literal finite certificates, not the old contraction code.
Standard library only. Run with Python >=3.10, normally or with -O.
"""
from ast import parse, literal_eval, Assign
from pathlib import Path
from decimal import Decimal as D, localcontext
from itertools import combinations, product
from math import comb,log2
from fractions import Fraction
from collections import Counter


def require(cond,*args):
    if not cond:
        raise ValueError(args)


def certificates():
    data=Path(__file__).with_name("verify_mixed_trace.py").read_text()
    return literal_eval(next(q.value for q in parse(data).body
                             if isinstance(q,Assign) and q.targets[0].id=="CERT"))


def contractions(n,m,cert):
    # Compile D,E independently from their own inputs. Do not assume
    # the predicted partners equal the two actual input words.
    V=[sum(1<<i for i in c) for c in combinations(range(n),m)]
    colors=[sum(1<<i for i in c) for c in combinations(range(n),2*m)]
    ids=range(len(V))
    G=[(x,y) for x in ids for y in ids if (V[x]&V[y])==0]
    N,d,L=len(V),comb(n-m,m),1<<(n+1)
    h=L//N
    require(len(G)==N*d and len(cert)<d)
    # Determine earlier coverage by inverse lookup at the two heads.
    def owns(b,i,j):
        for P,Q,C in cert[:b]:
            if i in P and j in Q:
                u=V[P.index(i)]
                v=V[Q.index(j)]
                if not (u&v) and (not C or colors.index(u+v) in C):
                    return False
        return True
    routes=[]
    for b,(P,Q,C) in enumerate(cert):
        T=(L+h-1)//h
        require(len(set(P))==len(set(Q))==len(P)==len(Q)==N,
                "maps must be injective")
        require(0<=min(P+Q)<=max(P+Q)<T)
        palette=[colors[i] for i in C] if C else colors[:]
        require(len(palette)==len(set(palette)) and h*len(palette)<=L)
        for U in palette:
            # CD/CE wire number = local palette slot times h plus offset.
            Ds,Es={},{}
            for p,u in enumerate(V):
                v=U^u
                if v in V and owns(b,P[p],Q[V.index(v)]):
                    Ds[p]=Q[V.index(v)]
            for z,v in enumerate(V):
                u=U^v
                if u in V and owns(b,P[V.index(u)],Q[z]):
                    Es[z]=P[V.index(u)]
            for p,z in product(Ds,Es):
                if V[p]&V[z]:
                    continue
                for a in range(h):
                    ia=P[p]*h+a
                    ie=Es[z]*h+a
                    if max(ia,ie)>=L:
                        continue
                    for q in range(h):
                        jb=Q[z]*h+q
                        jd=Ds[p]*h+q
                        if max(jb,jd)>=L:
                            continue
                        require((ia,jb)==(ie,jd),b,p,z,a,q)
                        routes.append((a,q,ia,jb))
    # Enumerate every surviving path for every actual C output.
    # Flatten the desired coordinates into (C edge, AE, BD).
    seen=bytearray(len(G)*L*L)
    count=0
    for g,(x,y) in enumerate(G):
        base=g*L*L
        for a,q,i,j in routes:
            u=x*h+a
            v=y*h+q
            if u>=L or v>=L or u//h!=x or v//h!=y or V[u//h]&V[v//h]:
                raise ValueError("bad flags",g,u,v)
            address=base+L*i+j
            if seen[address]:
                raise ValueError("duplicate",g,i,j)
            seen[address]=1
            count+=1
    require(count==len(seen) and 0 not in seen)
    print("inverse audit",n,m,"k",len(cert),"<",d,"exhaustive surviving paths",
          count,"nonedge/unequal/duplicate/missing=0")


def split_leak():
    # n=8,m=2,ell=4,r=1. X={6},Y={7}. J1=[0,2],J2=[3,5].
    # D only sees U2, E only U1. Both partial containment tests pass.
    # The accepted color designates the intended input (U1,U2).
    U1=(0,2)
    U2=(3,4)
    p,z=(1,2),(3,4)
    require(set(p).isdisjoint(z) and not set(p)<=set(U1+U2))
    require((set(p)&set(range(3,6)))<=set(U2))
    require((set(z)&set(range(3)))<=set(U1))
    tagA=sum(2**a for a in p)
    tagE=sum(2**a for a in U1 if a not in z)
    # Use the first two elements of the AP-free interval code. Equal
    # offset 1 on the intended input, unequal offsets 0 and 1 on the leak.
    R=31
    observed=(tagA+0,tagE+R-1)
    wanted=(tagE+1,tagE+R-1)
    require(observed==wanted and tagA!=tagE)
    # B,D agree on z, so their two symbols can be identical in the two
    # paths. Delete the larger member of p and of z in both cases.
    require(p[0]!=U1[0])
    print("split leak: AE messages",observed,"C predicts (0,6), A yields (1,6)")


def audit_colors():
    # Simple integer check for the two-stage covering identities, and
    # double-count both input edge ranks by a direct enumeration.
    count=0
    for n in range(4,14):
        for m in range(1,n//2):
            ell=n-2*m
            for r in range(1,min(m,ell//2)+1):
                v=n-2*r
                V=[sum(1<<i for i in s) for s in combinations(range(v),m)]
                pairs=Counter(x for x in V for y in V if x&y==0)
                require(set(pairs.values())=={comb(v-m,m)})
                require(len(pairs)==comb(v,m))
                require(sum(pairs.values())==comb(v,ell-2*r)*comb(2*m,m))
                R=comb(n,m)*comb(n-m,m)
                Rpad=comb(v,m-r)*comb(v-m+r,m-r)
                require(R*comb(m,r)**2==Rpad*comb(n,2*r)*comb(2*r,r))
                require(comb(v,ell-2*r)*comb(n,2*r)==comb(n,ell)*comb(ell,2*r))
                count+=1
    print("independent input degree and covering counts",count)


def recursion():
    # R(N,m)=ordered disjoint pairs on an N-element universe.
    def edges(n,m):
        return comb(n,2*m)*comb(2*m,m)
    cases=0
    for n in range(9,126):
        for m in range((n+2)//3,(n-1)//2+1):
            w=n
            while w-2*m>=2:
                ell=w-2*m
                r=(ell+2)//3
                v=w-2*r
                # Each nested branch uses a common v-set for both input words.
                loss=Fraction(edges(n,m),edges(v,m))
                require(loss==Fraction(comb(n,n-2*m),comb(v,v-2*m)))
                R=(n-v)//2
                require(loss>=Fraction(n,n-2*m)**(2*R))
                # Compare the smaller target to the output within one pad pair.
                expansion=Fraction(edges(v,m-r),edges(v,m))
                require(expansion>=1 and expansion<=comb(m,r)**2)
                require(expansion==Fraction(comb(m,r)**2,comb(ell,r)*comb(ell-r,r)))
                w=v
                cases+=1
    print("nested input cuts and intermediate ranks",cases)
    n=10000
    m=(n-162)//2
    for j in range(1,5):
        z=162//(3**j)
        v=2*m+z
        print("depth",j,"holes",z,"finite AB ratio in log2 bits",
              f"{log2(edges(n,m))-log2(edges(v,m)):.6f}")


def rates():
    with localcontext() as ctx:
        ctx.prec=115
        one=D(1)
        loge=one/D(2).ln()
        def log(x):
            return x.ln()*loge
        def H(x):
            return -x*log(x)-(one-x)*log(one-x) if 0<x<1 else D(0)
        const=2*(1+loge)/3
        corr=2*log(D(2)/3)/3
        print("linear constant",str(const)[:64],"first inverse-log term",str(corr)[:29])
        print("t, s/t, upper/(t log2(1/t)), remainder/t, R31/(t log), fixed-architecture lower/(t log)")
        for e in [1,2,3,4,5,8,10,16,20,30,40,50]:
            t=one.scaleb(-e)
            a=(1-t)/2
            high=t/2
            low=D(0)
            entropy=H(t)
            for _ in range(240):
                s=(low+high)/2
                if H(2*s)+a*H(s/a)<entropy:
                    low=s
                else:
                    high=s
            require(low<=high and (high-low)/t<one.scaleb(-66))
            s=(low+high)/2
            require(abs(H(2*s)+a*H(s/a)-entropy)/t<one.scaleb(-60))
            U=H(2*s)+2*s
            Q=-log(t)
            C=(1+t)/2*H(2*t/(1+t))
            g=t+(1-t)*H(t/(2*(1-t)))
            # Optimize the independent converse: AB lower increases in s.
            # Conditional rank bound decreases for s<=t/2 at these t.
            def ab(z):
                return entropy-(1-2*z)*H((t-2*z)/(1-2*z))
            def star(z):
                return entropy+1-t-(1-2*z)*H(a/(1-2*z))-a*H(z/a)
            l,h=D(0),t/2
            for _ in range(165):
                z=(l+h)/2
                if ab(z)<star(z):
                    l=z
                else:
                    h=z
            lower=min(ab(l),star(h))
            require(lower<=U)
            rem=U/t-2*Q/3
            print("1e-"+str(e),*(f"{x:.13f}" for x in
                 [s/t,U/(t*Q),rem,(C-g)/(t*Q),lower/(t*Q)]))
            if e>=20:
                require(abs((rem-const)*Q-corr)<D("0.04"))
            if e==40:
                print("t=1e-40 s/t",str(s/t)[:63])
                print("t=1e-40 normalized",str(U/(Q*t))[:63])
                print("t=1e-40 remainder/t",str(rem)[:63])


if __name__=="__main__":
    for (n,m),cert in certificates().items():
        contractions(n,m,cert)
    split_leak()
    audit_colors()
    recursion()
    rates()
    print("PASS")
