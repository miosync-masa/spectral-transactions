#!/usr/bin/env python3
"""Independent finite checks for SGTT R50 and the variable-padding extension.
Python >=3.10, standard library only. All combinatorics and linear algebra
are exact. Decimal output is diagnostic and does not prove an asymptotic.
"""
from collections import Counter, defaultdict
from decimal import Decimal as D, localcontext
from fractions import Fraction
from itertools import combinations, product
from math import comb as C, factorial, isqrt
from random import Random

def check(b, msg="failed"):
    if not b:
        raise ArithmeticError(msg)

def masks(n, k):
    return [sum(1 << i for i in a) for a in combinations(range(n), k)]

def subs(u, r):
    bits = [1 << i for i in range(u.bit_length()) if u >> i & 1]
    return [sum(a) for a in combinations(bits, r)]

def moments():
    # Enumerate all subsets of successful vertices separately on each side.
    for ell,r in [(3,1),(4,1),(5,1),(5,2)]:
        vs = masks(ell,r)
        v,deg = len(vs), C(ell-r,r)
        g = v*deg
        h = isqrt(g)//2
        den = 2*h
        adj = [sum(1<<j for j,b in enumerate(vs) if not a&b) for a in vs]
        wt = [(den-1)**(v-i.bit_count()) for i in range(1<<v)]
        x1=x2=pos=0
        for i,a in enumerate(wt):
            aa = [s for j,s in enumerate(adj) if i>>j&1]
            for j,b in enumerate(wt):
                e = sum((s&j).bit_count() for s in aa)
                x1 += a*b*e
                x2 += a*b*e*e
                pos += a*b*(e>0)
        q = Fraction(1,den)
        mu = g*q**2
        shared = 2*g*(deg-1)
        total = den**(2*v)
        check(x1 == total*mu)
        check(x2 == total*(mu+shared*q**3+(g*g-g-shared)*q**4))
        check(x2*total <= 4*x1*x1 and 4*pos>=total)
        print("moments",ell,r,"assignments",4**v,"success",Fraction(pos,total))

def counts():
    seen=0
    for n in range(5,101):
        for m in range(1,(n-1)//2+1):
            l=n-2*m
            for r in range(1,min(m,(l-1)//2)+1):
                d,w,g = C(m,r),C(n-2*r,l-2*r),C(l,r)*C(l-r,r)
                # number of ordered pads; compare AB ratio by cross multiplication
                p=C(n,r)*C(n-r,r)
                check(p*w == C(n,l)*g)
                check(p*C(l,2*r)==C(n,2*r)*g)
                check(C(n,m)*C(n-m,m)==C(n,l)*C(2*m,m))
                check(C(n-2*r,m-r)*C(n-m-r,m-r)*p==C(n,l)*C(2*m,m)*d*d)
                check((3**n)*g*3**(16*n)<4**(16*n))
                seen+=1
    print("fixed support, coverage, candidate and union checks", seen)

def rate():
    with localcontext() as ctx:
        ctx.prec=194
        one=D(1)
        ln2=D(2).ln()
        def binent(a,b):
            return (a*a.ln()-b*b.ln()-(a-b)*(a-b).ln())/ln2
        c=(2/ln2-binent(one,D(2)/3))/3
        print("linear",str(c)[:35])
        for exponent in (2,6,10,20,40,80,120):
            t=D(10)**(-exponent)
            B=-t.ln()/ln2
            a=(1-t)/2
            s=t/3
            for _ in range(10):
                err=binent(a,s)-binent(1-2*s,t-2*s)
                deriv=(((a-s)/s).ln()+2*((1-2*s)/(t-2*s)).ln())/ln2
                s-=err/deriv
                check(0<s<t/2)
            f=binent(a,s)
            check(abs(f-binent(1-2*s,t-2*s))<t*D('1e-60'))
            U=binent(one,t)-f
            check(abs(U-binent(one,2*s)+binent(t,2*s))<t*D('1e-60'))
            lin=U/t-2*B/3
            delta=t.sqrt()
            poz=binent(delta,s)-binent(delta/2,s)
            pool=binent(one,t)-binent(1-2*delta,t)
            var=2*(pool+poz+f)-binent(t,2*s)-2*s
            print("t=1e-%d s/t=%.10f U/t-2B/3=%.12f B*shift=%.9f B*remainder=%.9f poolcost/t^1.5=%.8f" %
                  (exponent,s/t,lin,B*(s/t-one/3),B*(lin-c),(var-U)/t**D('1.5')))
        check(abs(B*(lin-c)-D(2)/27)<D(".001"))
        check(abs(B*(s/t-one/3)-one/9)<D(".001"))

def matmul(a,b):
    bt=list(zip(*b))
    return [[sum(x*y for x,y in zip(r,c)) for c in bt] for r in a]

def invpair(h,seed):
    # Nonsymmetric dense integer matrix and scaled inverse by diagonal scaling.
    # A = diag(u)*(I+seed*11^t)*diag(v), keep a common integral denominator.
    u=[i+1 for i in range(h)]
    v=u[::-1]
    K=factorial(h)**2
    a=[[u[i]*(int(i==j)+seed)*v[j] for j in range(h)] for i in range(h)]
    b=[[(K//(v[i]*u[j]))*((1+seed*h)*int(i==j)-seed) for j in range(h)] for i in range(h)]
    return a,b,K*(1+seed*h)

def dual(h,selected):
    # Matrix columns are products, inverse rows use the matched control j.
    # Form all h^4 entries by a separate matrix multiplication, no floating point.
    left=[invpair(h,c) for c in (1,2)]
    right=invpair(h,3)
    scale=left[0][2]*left[1][2]*right[2]
    pairs=list(product(range(h),repeat=2))
    a=[]; b=[]
    for i,j in pairs:
        c=j%2
        aa,bb,_=left[c]
        f,g,_=right
        a.append([aa[u][i]*f[v][j] for u,v in pairs])
        b.append([bb[i][u]*g[j][v]*left[1-c][2] for u,v in pairs])
    check(all(all(row) for row in a+b))
    prod=matmul(list(zip(*a)),b)
    check(all(prod[i][j]==scale*(i==j) for i in range(h*h) for j in range(h*h)))
    # Weight one padding class differently, tracking an actual off-diagonal.
    u,v=0,1
    by_pad=Counter()
    for k,pair in enumerate(pairs):
        by_pad[selected[pair][:2]]+=a[k][u]*b[k][v]
    check(sum(by_pad.values())==0)
    if len(by_pad)>1:
        check(any(by_pad.values()))
    print("head",h,"entries",h**4,"offdiag contributions by padding",sum(bool(v) for v in by_pad.values()))

def ports():
    # AP construction tested independently by enumerating all pairs AND offsets.
    offsets=[0,1,3,4,9,10,12,13]
    K=max(offsets)
    seen={}
    for t in range(448):
        for c in offsets:
            pair=t+c,t+K-c
            check(pair not in seen)
            seen[pair]=(t,c)
    for t in range(448):
        for i,j in product(offsets,repeat=2):
            got=seen.get((t+i,t+K-j))
            check(got==((t,i) if i==j else None))
    return len(offsets)

def pool_test():
    # One flag, a physically budgeted one-branch test. Not a full cover.
    n,m,r,b,h=24,9,2,8,16
    R=255; S=255<<8; full=(1<<n)-1; ext=full^(R|S)
    x=15|(15<<8)|(1<<16)
    y=240|(240<<8)|(1<<17)
    T=full^(x|y)
    L=1<<(n+1)
    width=512
    check(40*max(C(m,r),C(n-2*b,n-2*m-2*r))*C(b,r)*width<=L)
    Xs=subs(x&R,r); Ys=subs(y&S,r)
    trank={u:i for i,u in enumerate(masks(8,2))}
    rng=Random(503173)
    # A and E see p without S, B and D see z without R. Two trials force
    # distinct pad pairs into the same flag. For the rest use random tables.
    def newtable():
        return defaultdict(lambda:(rng.randrange(2),rng.randrange(h)))
    pa=[newtable() for _ in range(40)]
    pb=[newtable() for _ in range(40)]
    candidates=[]
    inv={}
    muA=defaultdict(set);muB=defaultdict(set)
    for X,Y,a in product(Xs,Ys,subs(T,r)):
        for b0 in subs(T^a,r):
            Z=T^(a|b0)
            p=x^X|a
            z=y^Y|b0
            check(not(p&z or p&y or z&x))
            # Outer filters, D/E predictions and split tags
            check(not(p&X or z&Y or p&(Y|Z) or z&(X|Z)))
            pe=full^(S|X|Z|z)
            zd=full^(R|Y|Z|p)
            check(pe==p&~S and zd==z&~R)
            left=trank[p&R]*16+((p>>16)&15)
            right=trank[(z&S)>>8]*16+(z>>20)
            check(left<448 and right<448)
            U=full^(X|Y|Z)
            half=R|(15<<16)
            pp=(masks(8,2)[left//16]|((left%16)<<16)) | ((U&~half) ^
                     ((masks(8,2)[right//16]<<8)|((right%16)<<20)))
            zz=U^pp
            aa=subs(p,r).index(a); bb=subs(z,r).index(b0)
            check(pp==p and zz==z and (pp^subs(pp,r)[aa]|X)==x and (zz^subs(zz,r)[bb]|Y)==y)
            hdr=X,aa,Y,bb,Z,left,right
            check(hdr not in inv)
            inv[hdr]=p,z
            muA[p|x,(X,aa),(Y,Z)].add((p,z))
            muB[z|y,(Y,bb),(X,Z)].add((p,z))
            candidates.append((X,Y,p,z,pe,zd))
    check(len(inv)==3240==len(set(inv.values())))
    check(max(map(len,muA.values()))==max(map(len,muB.values()))==1)
    for side in (4,5):
        check(len(set(w[side] for w in candidates))==90)
        check(set(Counter(w[side] for w in candidates).values())=={36})
    sel={}
    for nu in range(40):
        for X,Y,p,z,pe,zd in candidates:
            c,i=(nu,Xs.index(X)) if nu<2 else pa[nu][pe]
            e,j=(0,Ys.index(Y)) if nu<2 else pb[nu][zd]
            if e==0 and c==j%2:
                sel.setdefault((i,j),(X,Y,p,z,nu))
        if len(sel)==h*h:
            break
    check(len(sel)==h*h and len({w[:2] for w in sel.values()})==36)
    residual=ports()
    print("pool paths",len(inv),"pad pairs",36,"selected",len(sel),"trials used",nu+1,
          "width per side",h*residual,"residual port tests",448*residual**2)
    dual(h,sel)

def entropy_audit():
    # Use exact products for 2^(sample size * entropy). Letters a,b,c,e
    # denote AC,BC,CD,CE. These are witness tables, not complete protocols.
    from functools import lru_cache
    from math import prod
    n,m,r=9,3,1
    u=(1<<n)-1
    rng=Random(5275)
    for mode in ("full","shared","coarse"):
        rows=[]
        for x in masks(n,m):
            for y in subs(u^x,m):
                if rng.randrange(8): continue
                t=u^(x|y)
                paths=[]
                for X,Y,i in product(subs(x,r),subs(y,r),subs(t,r)):
                    for j in subs(t^i,r):
                        p,z=x^X|i,y^Y|j
                        Z=t^i^j
                        paths.append((p,z,(X,subs(p,r).index(i)),(Y,subs(z,r).index(j)),
                                      (Y,Z),(X,Z),p|x,z|y))
                selected=rng.sample(paths,4)
                if mode=="shared":
                    selected[3]=selected[0]  # multiplicity control only
                for l,(p,z,a,b,c,e,s,t1) in enumerate(selected):
                    if mode=="coarse":
                        c=e=0
                    rows.append(dict(x=x,y=y,l=l,p=p,z=z,a=a,b=b,c=c,e=e,s=s,t=t1))
        M=len(rows)
        @lru_cache(None)
        def counts(s):
            return Counter(tuple(v[j] for j in s) for v in rows)
        @lru_cache(None)
        def weight(s):
            return prod(k**k for k in counts(s).values())
        def H(s,g=""):
            return Fraction(weight(g),weight(g+s))
        def fiber(s,g):
            return max(Counter(k[:len(g)] for k in counts(g+s)).values())
        W="pz"; Q="xyl"
        check(fiber(W,Q)==fiber("x","pa")==fiber("y","zb")==1)
        ma,mb=fiber(W,"sac"),fiber(W,"tbe")
        vd,ve,vb=[fiber("l","xypz"+g) for g in ("ac","be","ab")]
        N=C(n,m)
        budget=max(len(counts("a")),len(counts("e")))*max(len(counts("b")),len(counts("c")))
        cost=budget**M
        check(cost*ma**M>=H(W+"ac","s")==H("p","s")*H("z","p")*H("ac",W)/H("s","p"))
        check(cost*mb**M>=H(W+"be","t")==H("z","t")*H("p","z")*H("be",W)/H("t","z"))
        check(cost>=H("a","p")*H("b","z")>=H("s","p")*H("t","z")*H("ab",W)/H("st",W))
        hl=H("l",W+"xy")
        check(H("ac",W)*vd**M>=H("x",W)*hl)
        check(H("be",W)*ve**M>=H("y",W)*hl)
        check(H("ab",W)*vb**M>=H(Q,W))
        check(H("p","s")*H("z","t")*H("st","xy")>=H(W,"xy"))
        check(H(W,"xy")*hl==4**M)
        check(H(W)*H(Q,W)==M**M)
        G=C(n-2*m,r)*C(n-2*m-r,r)
        check(max(H("st",W),H("st","xy"))<=G**M)
        check(budget**3*ma*mb*vd*ve*vb*G**2*N**2>=M**2*4)
        print("entropy",mode,"records",M,"mu",ma,mb,"nu",vd,ve,vb)


def capacity():
    # An integer existence certificate, not a materialized large tensor.
    n,m,r,b=10**6,495000,3475,100000
    ell=n-2*m
    V=C(b//2,r)
    J=C(b,r)
    G=C(ell,r)*C(ell-r,r)
    h=1<<((isqrt(V*V*G)//2).bit_length()-1)
    check(2*J<=h)
    qt=(2*n+1)*C(n,b)*C(n-b,b)
    qb=(C(m,b//2)*C(m-b//2,b//2))**2
    q=(qt+qb-1)//qb
    headers=(16*n+1)*q*J*max(C(m,r),C(n-2*b,ell-2*r))
    L=1<<(n+1)
    F=L//headers
    check(F//2>=1<<(n-b))
    digits=isqrt((F//2).bit_length()-1)
    # Lower bound for the largest squared-norm layer, rounded down.
    count=(1<<(digits*(digits-1)))//(1+digits*(1<<(2*digits)))
    tail=1<<(count.bit_length()-1)
    check((1<<(digits*digits))<=F//2)
    check(h*F<=L and L%(h*tail)==0)
    logk=2*((L//(h*tail)).bit_length()-1)
    d=C(n-m,m)
    check((1<<logk)<d)
    print("pool capacity","n",n,"log2(h)",h.bit_length()-1,
          "pad count bits",J.bit_length(),"log2(k)",logk,"floor log2(d)",d.bit_length()-1)


def crossed():
    # Exhaust all ordered pairs of input and output edges at n=7.
    # S=x union (p minus y), T=y union (z minus x); X,Y are additions
    # and Z contains holes common to the two edges.
    from math import prod
    n,m=7,3
    u=(1<<n)-1
    ell=n-2*m
    edges=[(x,y) for x in masks(n,m) for y in subs(u^x,m)]
    for jmax in (0,1,2,6):
        counts={k:Counter() for k in ("w","wx","wy","wxy","wc","wcx","wcy","wst",
                                        "xy","xyst","px","pxs","zy","zyt")}
        fibers=[defaultdict(set),defaultdict(set)]
        for (p,z),(x,y) in product(edges,repeat=2):
            c=(z&x,p&y)
            if sum(i.bit_count() for i in c)>jmax: continue
            s=x|(p&~y); t=y|(z&~x)
            check(not s&t)
            X,Y,Z=x&~p,y&~z,u&~(x|y|p|z)
            fibers[0][s,X,Y,Z].add((p,z))
            fibers[1][t,X,Y,Z].add((p,z))
            v=dict(w=(p,z),x=x,y=y,c=c,s=s,t=t,p=p,z=z)
            for key,dist in counts.items():
                dist[tuple(v[a] for a in key)]+=1
        M=sum(counts["w"].values())
        B=sum(C(ell+jmax,i) for i in range(ell+1))
        mu=[max(map(len,f.values())) for f in fibers]
        check(max(mu)<=B**2)
        wts={key:prod(k**k for k in d.values()) for key,d in counts.items()}
        def H(key,g):
            return Fraction(wts[g],wts[key])
        I=H("wx","w")*H("wy","w")/H("wxy","w")
        check(H("wc","w")<=I*H("wcx","wx")*H("wcy","wy"))
        check(max(H("wcx","wx"),H("wcy","wy"),H("pxs","px"),H("zyt","zy"))<=B**M)
        check(H("wst","w")<=H("wc","w")*3**(ell*M))
        check(H("xyst","xy")<=3**(ell*M))
        print("cross cap",jmax,"records",M,"fibers",mu,"B",B)


def fibers():
    # All legal variable swaps in a small graph. Compare explicit headers
    # with missing pad labels. The latter are only a count, not a protocol.
    n,m,r=8,3,1
    u=(1<<n)-1
    dense=defaultdict(set);coarse=defaultdict(set)
    size=0
    for x in masks(n,m):
        for y in subs(u^x,m):
            t=u^(x|y)
            for X,Y,a in product(subs(x,r),subs(y,r),subs(t,r)):
                p=x^X|a
                z=y^Y|(t^a)
                alpha=subs(p,r).index(a)
                dense[p|x,X,alpha,Y].add((p,z))
                coarse[p|x,alpha].add((p,z))
                size+=1
    d,e=[max(map(len,v.values())) for v in (dense,coarse)]
    check(d==1 and e>1)
    print("swap records",size,"max fiber, explicit / erased",d,e)

if __name__=="__main__":
    moments()
    counts()
    rate()
    dual(3,{p:(0,0) for p in product(range(3),repeat=2)})
    fibers()
    entropy_audit()
    crossed()
    pool_test()
    capacity()
    print("PASS")
