#!/usr/bin/env python3
"""R51 audit and R52 candidate. Python standard library only.

All small-instance port checks and entropy inequalities are exact.
The large run checks capacities, not a large tensor expansion.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import comb as C, prod, log2, isqrt
from fractions import Fraction
from random import Random

def check(ok, why="check failed"):
    if not ok:
        raise ArithmeticError(why)

def subsets(mask, k):
    bits=[1<<i for i in range(mask.bit_length()) if mask>>i&1]
    return [sum(s) for s in combinations(bits,k)]

def audit(rows,n,m,quiet=False):
    """Positive integers/Fractions represent 2**(M * entropy in bits)."""
    M=len(rows)
    N=C(n,m); ell=n-2*m
    @lru_cache(None)
    def hist(key):
        return Counter(tuple(r[ch] for ch in key) for r in rows)
    @lru_cache(None)
    def power(key):
        return prod(v**v for v in hist(key).values())
    def H(key,g=""):
        return Fraction(power(g),power(g+key))
    def I(u,v,g=""):
        return H(u,g)/H(u,g+v)
    def fiber(v,g):
        return max(Counter(t[:len(g)] for t in hist(g+v)).values())
    def bits(x):
        return (log2(x.numerator)-log2(x.denominator))/M
    Q="xyl"; W="pz"
    h=fiber("l","xy")
    check(len(hist(Q))==M==len(hist("xy"))*h)
    check(fiber("x","pa")==fiber("y","zb")==1)
    cap=max(len(hist("a")),len(hist("e")))*max(len(hist("b")),len(hist("g")))
    B=cap**M
    # Exact entropy versions; no independence or uniformity of headers.
    ma=H(W,"sag"); mb=H(W,"tbe")
    nus=[H("l","xypz"+pair) for pair in ("ag","be","ab")]
    mu=ma*mb
    nu=prod(nus)
    cost=H("s","pa")*H("t","zb")
    adj=I("s","ag")*I("t","be")
    check(B*ma>=H(W+"ag","s")*I("s","ag"))
    check(B*mb>=H(W+"be","t")*I("t","be"))
    check(H(W+"ag","s")==H("p","s")*H("z","p")*H("ag",W)*H("s",W+"ag")/H("s","p"))
    check(H(W+"be","t")==H("z","t")*H("p","z")*H("be",W)*H("t",W+"be")/H("t","z"))
    check(B>=H("a","p")*H("b","z")>=H("s","p")*H("t","z")*H("ab",W)/(cost*H("st",W)))
    check(H("ag",W)*H("be",W)*H("ab",W)*nu>=H(Q,W)**2*H("l","xypz")*I("x","y",W))
    check(H("p","s")*H("z","t")*H("st","xy")>=H(W,"xy"))
    check(H(W,"xy")*H("l","xypz")==h**M)
    err=cost*H("st",W)*H("st","xy")/I("x","y",W)
    lhs=Fraction(B**3,h**(3*M))*nu
    base=H("xy")**2/(H("p")*H("z"))
    check(lhs*mu*err>=base*adj)
    check(lhs*mu*err>=(Fraction(len(hist("xy")),N))**(2*M))
    # Alternative proof using conditional edge entropies (the cross terms cancel).
    check(lhs*err*H(W,"ag")*H(W,"be")>=base*H("s")*H("t"))
    # R52, the opposite unions. Test direct conditional projection
    # entropies as well as the factorization by single words.
    da=H(Q,"ytag"); db=H(Q,"xsbe"); dab=H("l","xypzab")
    check(da<=H("p","tag")*H("l","xypag"))
    check(db<=H("z","sbe")*H("l","xyzbe"))
    check(H(Q)<=H("yt")*B*da and H(Q)<=H("xs")*B*db)
    check(B>=H("x","p")*H("y","z")*H("ab","xypz"))
    check(H("ab","xypz")*dab==H("l","xypz"))
    correction=H("st","xy")*H("s","px")*H("t","zy")
    check(B*dab*correction*H("p")*H("z")>=H("xs")*H("yt")*h**M)
    check(B**3*da*db*dab*correction>=base*h**(3*M))
    if all(not (r['p']&r['y'] or r['z']&r['x']) for r in rows):
        check(err<=9**(ell*M))
        check(H("s")*H("t") >= (Fraction(len(hist("xy")),C(n-m,m)*2**ell))**(2*M))
        if fiber("p","zag")==fiber("z","pbe")==1:
            check(H(W,"ag")<=N**M and H(W,"be")<=N**M)
            check(lhs*36**(ell*M)>=(Fraction(len(hist("xy")),N))**(4*M)/C(n-m,m)**(2*M))
    if not quiet:
        print("opposite fibers",fiber("p","tag"),fiber("z","sbe"),
              "loss in bits",bits(da*db*dab*correction))
        check(da*db*dab*correction==1)
        print("rows",M,"head",h,"mu_max",fiber(W,"sag"),fiber(W,"tbe"),
              "ambiguity bits",round(bits(ma),5),round(bits(mb),5),
              "I total",round(bits(adj),5),"nu bits",round(bits(nu),5))

def stress():
    rng=Random(92071)
    modes=Counter()
    for n,m in ((6,2),(7,2),(8,3),(9,3)):
        full=(1<<n)-1
        flags=[(x,y) for x in subsets(full,m) for y in subsets(full^x,m)]
        for test in range(36):
            mode=test%3
            h=rng.randrange(1,7)
            rows=[]
            for x,y in rng.sample(flags,rng.randrange(1,min(48,len(flags)))):
                v=full^(x|y)
                for l in range(h):
                    if mode==0:
                        p,z=rng.choice(flags)
                    elif mode==1:
                        p,z=x,y
                    else:
                        i=rng.choice(subsets(v,1))
                        j=rng.choice(subsets(v^i,1))
                        p=x^rng.choice(subsets(x,1))^i
                        z=y^rng.choice(subsets(y,1))^j
                    # Local XOR masks determine x,y. Coarsen some headers
                    # and add duplicates to exercise non-unit nu factors.
                    a=(p^x,l%2); b=(z^y,l%3)
                    g=rng.randrange(1+test%4); e=rng.randrange(1+test%5)
                    if test%4==0:
                        g=(g,p); e=(e,z)
                    rows.append(dict(x=x,y=y,p=p,z=z,a=a,b=b,g=g,e=e,l=l,
                                     s=x|(p&~y),t=y|(z&~x)))
            audit(rows,n,m,True)
            modes[mode]+=1
    print("random witness tables (cross, fixed, one swap)",dict(modes))

def full_cover(flags,L,width):
    # Copy the verified cell by common coordinate permutations. Use one
    # reciprocal coverage count per flag at C, not postselection on words.
    rng=Random(52052)
    all_mask=(1<<12)-1
    target={(x,y) for x in subsets(all_mask,4) for y in subsets(all_mask^x,4)}
    check(len(target)==34650)
    cover=Counter()
    cells=[]
    for _ in range(1024):
        pi=list(range(12))
        rng.shuffle(pi)
        table={v:sum(1<<pi[i] for i in range(12) if v>>i&1)
               for v in {w for xy in flags for w in xy}}
        cell={(table[x],table[y]) for x,y in flags}
        check(len(cell)==len(flags))
        cells.append(cell)
        cover.update(cell)
        if len(cover)==len(target): break
    check(set(cover)==target)
    out=Counter()
    weights={e:Fraction(1,num) for e,num in cover.items()}
    for cell in cells:
        for e in cell: out[e]+=weights[e]
    check(len(out)==len(target) and set(out.values())=={1})
    # Both ends use identical disjoint partitions, so it suffices to check
    # the single-line bijection and then take its Cartesian square.
    check([q*width+j for q in range(L//width) for j in range(width)]==list(range(L)))
    print("all flags",len(out),"cells",len(cells),"cover multiplicity",
          min(cover.values()),max(cover.values()),"full k",len(cells)*(L//width)**2)


def ports():
    # n=12, m=4, fixed X={10},Y={11}, balanced J_1,J_2.
    # Each half has 2+2+1 coordinates. Identify half-sets by 5-bit strings.
    vs=subsets(31,2)
    ng={v:[w for w in vs if not w&v] for v in vs}
    def col(v):
        return sum(i for i in range(5) if v>>i&1)%5
    dec={(v,col(w)):w for v in vs for w in ng[v]}
    check(len(dec)==30)
    # A reads p, alpha. D reads p, gamma=(e,f,u).
    # E reads z, epsilon=(e,f,v). B reads z, beta.
    # C only gets matching (e,f) and the two AP tags, never p or z.
    L=8192; F=64
    offsets=(0,1,3,4,9,10,12,13)
    check(5*5*3*F<=L and 2*F<=L)
    K=max(offsets)
    accepted={(t+c,t+K-c):(t,c) for t in range(10) for c in offsets}
    check(len(accepted)==80)
    for t,i,j in product(range(10),offsets,offsets):
        check(accepted.get((t+i,t+K-j))==((t,i) if i==j else None))
    def Dmap(p1,p2,g):
        e,f,u=g
        if e!=col(p1) or (p2,f) not in dec: return None
        z2=dec[p2,f]
        if ng[z2][u]!=p2: return None
        return vs.index(z2)
    def Emap(z1,z2,bh):
        e,f,v=bh
        if f!=col(z2) or (z1,e) not in dec: return None
        p1=dec[z1,e]
        if ng[p1][v]!=z1: return None
        return vs.index(p1)
    def central(ag,bh,tp,tz,a,b):
        e,f,u=ag
        check((e,f)==bh[:2])
        p1,z2=vs[tp],vs[tz]
        z1,p2=ng[p1][bh[2]],ng[z2][u]
        x1=subsets(p1,1)[a]; y2=subsets(z2,1)[b]
        # Assign each output to its lexicographically first completion.
        if p1!=x1|min(subsets(31^(x1|z1),1)): return None
        if z2!=y2|min(subsets(31^(y2|p2),1)): return None
        return x1|(p2<<5)|1024,z1|(y2<<5)|2048
    flags=Counter(); rows=[]
    headers=list(product(range(5),range(5),range(3)))
    candidates=0
    for p1,p2 in product(vs,repeat=2):
        for z1,z2 in product(ng[p1],ng[p2]):
            p=p1|(p2<<5); z=z1|(z2<<5)
            validD=[(g,Dmap(p1,p2,g)) for g in headers if Dmap(p1,p2,g)!=None]
            validE=[(e,Emap(z1,z2,e)) for e in headers if Emap(z1,z2,e)!=None]
            live=0
            for (g,tb),(e,ta) in product(validD,validE):
                if g[:2]!=e[:2]: continue
                live+=1
                check(ta==vs.index(p1) and tb==vs.index(z2))
                for a,b in product(range(2),repeat=2):
                    candidates+=1
                    x=subsets(p1,1)[a]|(p2<<5)|1024
                    y=z1|(subsets(z2,1)[b]<<5)|2048
                    out=central(g,e,ta,tb,a,b)
                    if out is None: continue
                    check(out==(x,y) and not x&y)
                    flags[out]+=1
                    rows.append(dict(x=x,y=y,l=0,p=p,z=z,s=x|p,t=y|z,a=a,b=b,g=g,e=e))
            check(live==1)
    check(len(flags)==900 and set(flags.values())=={1})
    check(candidates==3600)
    audit(rows,12,4)
    print("fixed cell",len(flags),"candidates",candidates,"correct diagonal coordinates",len(flags)*len(offsets)**2)
    full_cover(flags,L,len(offsets))

def capacity():
    # Uniformly random coordinate permutations of one cell cover all outputs.
    n,m,r=1000000,495000,3750
    ell=n-2*m; w=ell//2-r; a=m//2
    D=C(a+w,w)
    N=C(n,m)
    d=C(n-m,m)
    cell=(C(m+w,a)*C(a+w,a-r))**2
    cover=((2*n+1)*N*d+cell-1)//cell
    # At least 1/4 success per trial; at most 3^n possible input edges.
    trials=16*n
    heads=trials*max(C(a,r),4*D**3)
    L=1<<(n+1)
    F=L//heads
    check(F>=2*C(m+w,a))
    digits=isqrt((F//2).bit_length()-1)
    check((1<<(digits**2))<=F//2)
    ap=(1<<(digits*(digits-1)))//(1+digits*(1<<(2*digits)))
    width=1<<(ap.bit_length()-1)
    k=cover*(L//width)**2
    check(width<=L and L%width==0)
    den=C(w+r,r)*trials
    check(D>den)
    print("integer example",n,m,r,"log2(k) upper",k.bit_length(),"floor log2 d",
          d.bit_length()-1,"ambiguity per side at least", (D//den).bit_length()-1,"bits")
    for j in (4,10,40,120):
        # Comparator for small t. Evaluate binomial exponents without
        # subtracting nearly equal entropies.
        from decimal import Decimal as Dec,localcontext
        with localcontext() as ctx:
            ctx.prec=180
            t=Dec(10)**(-j)
            r0=3*t/8; w0=t/8; a0=(1-t)/4
            def entropy(a,b):
                return (a*a.ln()-b*b.ln()-(a-b)*(a-b).ln())/Dec(2).ln()
            scale=-t*t.ln()/Dec(2).ln()
            pub=entropy(a0,r0)
            priv=entropy(a0+w0,w0)
            cover_rate=entropy(Dec(1),2*a0)+entropy(1-2*a0,2*a0)-2*(
                entropy(2*a0+w0,a0)+entropy(a0+w0,a0-r0))
            rate=cover_rate+2*max(pub,3*priv)
            print("t=1e-%d normalized rate %.9f ambiguity lower %.9f" %
                  (j,rate/scale,(priv-entropy(r0+w0,r0))/scale))

def mixed():
    # For E=ell/2 = z0+r+w, count precisely the possible messages
    # (common holes, completion) given one outer word; apply chain rule.
    tested=0
    for a in range(1,30):
        for E in range(1,18):
            for r in range(min(a,E)+1):
                for w in range(E-r+1):
                    z0=E-r-w
                    D=C(a+w,w)
                    num=C(a+E,E)
                    messages=C(a+E,z0)*C(a+E-z0,r)
                    check(num*C(E,w)*C(E-w,r)==messages*D)
                    tested+=1
    print("private candidate entropy counts",tested)
    from decimal import Decimal as Dec, localcontext
    with localcontext() as ctx:
        ctx.prec=190
        def F(a,b):
            if b==0 or a==b: return Dec(0)
            return (a*a.ln()-b*b.ln()-(a-b)*(a-b).ln())/Dec(2).ln()
        for j in (24,100,200,400):
            t=Dec(2)**(-j)
            a=(1-t)/4; B=Dec(j)
            # cap by 1/8 to keep z0 nonnegative
            for u in (Dec(1)/16,min(Dec(1)/8,1/B.sqrt())):
                w=t*u; r=(t+w)/3; z0=(t-2*r-2*w)/2
                if abs(z0)<t*Dec('1e-45'): z0=Dec(0)
                check(z0>=0)
                pub=F(a,r)
                D=F(a+w,w)
                priv=2*F(2*a+w+z0,z0)+3*D
                cover=F(1+Dec(0),2*a)+F(1-2*a,2*a)-2*(
                    F(2*a+w+z0,a)+F(a+w+z0,a-r))
                rate=cover+2*max(pub,priv)
                amb=D-F(t/2,w)-F(t/2-w,r)
                print("B=%d w/ell=%.6f rate/(tB)=%.8f ambiguity/(tB)>=%.8f" %
                      (j,u,rate/(t*B),amb/(t*B)))

def guards():
    # Minimal separation of the two kinds of ambiguity. These are witness
    # tables only, no assertion that a circuit realizes these rows.
    # z fixed, x=p, y=z. Same T and headers can hide different p.
    rows=[dict(x=p,y=4,p=p,z=4,s=p,t=4,l=0,a=0,b=0,g=0,e=0)
          for p in (1,2)]
    check(len({(v["t"],v["a"],v["g"]) for v in rows})==1)
    check(len({(v["x"],v["y"],v["l"]) for v in rows})==2)
    audit(rows,3,1,True)
    # Fictitious empty headers for all flags violate the loss-free claim
    # but satisfy both inequalities with their actual penalties.
    rows=[dict(x=p,y=z,p=p,z=z,s=p,t=z,l=0,a=0,b=0,g=0,e=0)
          for p in subsets(31,1) for z in subsets(31^p,1)]
    audit(rows,5,1,True)
    check(len(rows)==20 and len(rows)>C(5,1))
    print("projection ambiguity controls passed")


if __name__=="__main__":
    stress()
    guards()
    mixed()
    ports()
    capacity()
    print("PASS")
