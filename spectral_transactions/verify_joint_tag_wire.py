#!/usr/bin/env python3
"""Independent R53 audit and two-word R54 experiment, standard library only.

All support/phase/normalization comparisons are integer tests. Each flag
cell uses a pair of residual wires of length two. Repeated R-sums are
cached before applying the residual-wire test. No imports from R53.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import comb
from fractions import Fraction


def require(ok, what):
    if not ok:
        raise ArithmeticError(what)


def choose(universe, size):
    return tuple(frozenset(x) for x in combinations(sorted(universe), size))


def smallsets(S, b):
    return tuple(x for j in range(b+1) for x in choose(S,j))


def check_letters():
    # All one-sided local identities, not just the singleton holes.
    pairs = 0
    for M in range(3,10):
        J=frozenset(range(M))
        a=M//2
        for h in range(1,min(4,a)+1):
            top=choose(J,h)
            for P in choose(J,a):
                vals={R:1+int(P.isdisjoint(R)) for R in top}
                Z=sum(vals.values())
                require(Z==len(top)+comb(M-a,h),'public denominator')
                low=smallsets(P,h)
                for H in top:
                    right=int(not (P&H))
                    v=sum((-1)**len(R) for R in low if R<=H)
                    require(v==right and vals[H]*Z-Z==right*Z,'local identity')
                    pairs+=1
    print('local identities on (P,H):',pairs)


def pack(tags):
    # Digits are actual port symbols; wires use different offsets from tags.
    b=(len(tags)-1).bit_length()
    label={x:tuple(map(int,format(i,'0%db'%b)[::-1])) for i,x in enumerate(tags)}
    table={v:x for x,v in label.items()}
    def emit(x,i,negative=False):
        return tuple(t+(int(k!=i) if negative else int(k==i))
                     for k,t in enumerate(label[x]))
    @lru_cache(None)
    def receive(u,v):
        twice=[a+b-1 for a,b in zip(u,v)]
        dec=None if any(s%2 for s in twice) else table.get(tuple(s//2 for s in twice))
        return dec,sum((a+1-b)**2 for a,b in zip(u,v))
    return 3**b,emit,receive


def simulate(old):
    # The seed letter is a point of Y, invisible to the output flag.
    # The two cells have different dimensions and different completions.
    if old:
        n,m,u,v=15,5,6,5
        sizes=(2,3,3,1)
    else:
        n,m,u,v=12,4,4,6
        sizes=(2,2,1,2)
    J=frozenset(range(u))
    K=frozenset(range(u,u+v))
    Y=frozenset(range(u+v,n))
    seeds=sorted(Y)
    P,Q,Z,W=(choose(s,j) for s,j in zip((J,K,J,K),sizes))
    H=choose(J,1)
    h2=v-sizes[1]-sizes[3]
    G=comb(u-sizes[0],sizes[2])
    require(u-sizes[0]-sizes[2]==1,'first hole')
    L=2**(n+1)
    cap1,left,read1=pack(P)
    cap2,right,read2=pack(W)
    hd=comb(v,h2)*len(smallsets(J,1))
    he=len(Y)*len(H)*len(smallsets(K,h2))
    require(max(hd*cap2,he*cap1)<=L,'port capacity')
    marker=(frozenset(range(m)),frozenset(range(m,2*m)))
    flags={(p|q,Y|w) for p,q,w in product(P,Q,W) if not q&w}
    require(marker not in flags,'outside flag')
    wires=tuple(product(range(2),repeat=4))
    target={(x,y,i,j,i,j,(x,y)):G*len(Y) for x,y in flags for i,j in product(range(2),repeat=2)}
    total=Counter()
    errors=Counter()
    control=Counter()
    no_tag=Counter()
    no_wire=Counter()
    correct_ports=set()
    wrong_ports=set()
    witnesses=defaultdict(set)
    count=wrong_count=raw=bad_raw=0
    zsum=defaultdict(Counter)
    # Return aggregate coefficient on an ordinary flag and on the garbage
    # flag separately. This is a contraction of explicit D,E,C tables.
    @lru_cache(None)
    def contraction(p,w,h,g,seed,wireok):
        rp=smallsets(p,1)
        rw=smallsets(w,h2)
        if old:
            single=0
            wire=(-1)**((seed%2)*int(not wireok))
            for r,s in product(rp,rw):
                if r<=h and s<=g:
                    single+=wire*(1 if not (r or s) else 2*(seed//2)*(-1)**(len(r)+len(s)))
            # Independently contract all dense coefficients on the top layer.
            top1=H
            top2=choose(K,h2)
            c=sum(1+int(not p&r) for r in top1)
            d=sum(1+int(not w&s) for s in top2)
            dense=0
            for r,s in product(top1,top2):
                D=1+int(not p&r)
                E=1+int(not w&s)
                C=1 if seed<2 else 2*(c*int(r==h)-1)*(d*int(s==g)-1)-1
                require(C*D*E!=0,'dense zero')
                dense+=D*E*C*wire
            require(dense==c*d*single,'two R53 implementations')
            return single,0,len(top1)*len(top2)
        normal=outside=0
        for r,s in product(rp,rw):
            allowed=r<=h and s<=g
            weight=1 if seed==0 else -1
            if seed and wireok and allowed:
                weight+=2*(-1)**(len(r)+len(s))
            require(weight!=0,'R54 zero')
            if allowed:
                normal+=weight
            else:
                outside+=weight
        return normal,outside,len(rp)*len(rw)

    for p,q,z,w in product(P,Q,Z,W):
        if p&z or q&w:
            continue
        x,y=p|q,Y|w
        require(len(x)==len(y)==m and x.isdisjoint(y),'word sizes')
        for h,g in product(choose(J-z,1),choose(K-q,h2)):
            # E reads z,w,seed and hypothesizes h; D reads p,q and hypothesizes g.
            predp=J-(z|h)
            predw=K-(q|g)
            bad=(p!=predp or w!=predw)
            for i,j,e,f in wires:
                ac,bc=left(p,i),right(w,j)
                cd,ce=right(predw,f,True),left(predp,e,True)
                p0,l=read1(ac,ce)
                w0,r=read2(bc,cd)
                wireok=l+r==8
                if not bad:
                    require(wireok==(i==e and j==f),'equal-norm identity')
                flag=marker
                if p0 is not None and w0 is not None and not p0&h and not w0&g:
                    flag=(p0|(K-(w0|g)),Y|w0)
                    require(flag in flags,'legal decoding')
                diagonal=i==e and j==f
                require(not diagonal or ((flag==(x,y))== (not bad)),'all individual witnesses')
                key=(x,y,i,j,e,f,flag)
                fail=(x,y,i,j,e,f,marker)
                ns=ms=0
                for seed,pt in enumerate(seeds):
                    zz=z|w|{pt}
                    require(len(zz)==m and not zz&x,'valid input edge')
                    a,b,c=contraction(p,w,h,g,seed,wireok)
                    require(a!=0,'nonzero contribution for each word')
                    ns+=a
                    ms+=b
                    total[key]+=a
                    total[fail]+=b
                    zsum[zz][key]+=a
                    zsum[zz][fail]+=b
                    if bad:
                        errors[key]+=a
                        errors[fail]+=b
                        wrong_count+=1
                        bad_raw+=c
                    count+=1
                    raw+=c
                    # Control: replace the tag phase by the identity (R53),
                    # or repeat the first seed instead of the second (R54).
                    if old:
                        control[key]+=1 if seed%2==0 or wireok else -1
                    elif seed==0:
                        control[key]+=2*a
                        control[fail]+=2*b
                    if not old:
                        # Suppress only nonempty correction terms, retaining
                        # the two seed-independent opposite base weights.
                        no_tag[key]+=2*int(seed==1 and wireok)
                        # Force the public wire test to accept every packet.
                        u0,v0,_=contraction(p,w,h,g,seed,True)
                        no_wire[key]+=u0
                        no_wire[fail]+=v0
                    col=(ac,bc,cd,ce,h,g,pt)
                    if diagonal and flag==(x,y):
                        require(not p&h and not w&g,'only empty subsets on correct sparse routes')
                        correct_ports.add(col)
                        witnesses[x,y].add((z,h,g,pt))
                    elif bad:
                        wrong_ports.add(col)
                require(ns==len(Y)*int(diagonal and not bad) and ms==0,'local cancellation')
    require({x:c for x,c in total.items() if c}==target,'full equality')
    require(not any(errors.values()),'all errors vanish')
    require(all(control[k]==v for k,v in target.items()),'control preserves correct entries')
    control.subtract(target)
    norm=sum(t*t for t in target.values())
    energy=Fraction(sum(t*t for vec in zsum.values() for t in vec.values()),norm)
    off=sum(t!=0 for t in control.values())
    require(off>0 and len(witnesses)==len(flags),'ablation and witnesses')
    require(all(len(a)==len(Y)*G for a in witnesses.values()),'all complements and seeds')
    require(all((p|q,Y|w) in flags for p,q,w in product(P,Q,W) if not q&w),'cell')
    print('R53' if old else 'R54','n,m',n,m,'ports CD,CE',hd*cap2,he*cap1,
          'flags/target',len(flags),len(target),'nonzero routes/bad',raw,bad_raw,
          'contracted/bad',count,wrong_count,'wrong final',sum(t!=0 for t in errors.values()),
          'control off',off,'shared columns',len(correct_ports&wrong_ports),
          'energy',energy)
    if old:
        require(len(correct_ports&wrong_ports)==2176 and off==4072 and energy==Fraction(52817,9600),
                'independent R53 comparison')
        for (x,y),wit in witnesses.items():
            for z,h,g,pt in wit:
                require((J-(z|h))|(K-((y&K)|g))==x,'R53 recovered x')
                require(Y|(K-((x&K)|g))==y,'R53 recovered y')
    else:
        require(len(flags)==540 and G==2 and len(correct_ports&wrong_ports)>0,'R54 size')
        for name,table in [('drop tag',no_tag),('drop wire',no_wire)]:
            require(all(table[k]==v for k,v in target.items()),'single control on good entries')
            table.subtract(target)
            require(any(table.values()),'each test matters')
            print('R54',name,'off support',sum(x!=0 for x in table.values()),
                  'relative squared error',Fraction(sum(x*x for x in table.values()),norm))
        min_witnesses(J,K,Y,witnesses)

def min_witnesses(J,K,Y,wit):
    # For fixed q,w, the six p's can produce only four singleton z's.
    # For fixed p,q, the six w's can produce only 2 h's times 2 seeds.
    # Minimize sum c log2 c exactly by minimizing product c^c.
    from math import prod
    seeds=sorted(Y)
    def complexity(values):
        return prod(n**n for n in Counter(values).values())
    bins=tuple(range(4))
    require(min(complexity(v) for v in product(bins,repeat=6))==16,'integer minimum 4 bits / 6')
    left=defaultdict(list)
    right=defaultdict(list)
    for (x,y),choices in wit.items():
        p=x&J
        q=x&K
        w=y&K
        t=choose(K-q,2).index(w)
        a,b=sorted(J-p)
        first=a if (b-a)%4 in (1,2) else b
        point=first if t<3 else a+b-first
        z=frozenset([point])
        h=J-(z|p)
        g=K-(w|q)
        seed=seeds[int(t%3==2)]
        require((z,h,g,seed) in choices,'attaining witness')
        for zz,hh,gg,ss in choices:
            require(zz<=J and len(zz)==1 and gg==g and (K-(w|gg))==q,'A fiber')
            require(hh<=J-p and len(hh)==1 and ss in Y,'B fiber')
        left[y,g].append(z)
        right[x].append((h,seed))
    for groups in (left,right):
        require(len(groups)==90 and all(len(vals)==6 and complexity(vals)==16
                                        for vals in groups.values()),'simultaneous equality')
    print('R54 all witnesses: A*,B* >= 2/3 bit each; simultaneous minima attained')


def combinatorics():
    cells=0
    for ell in range(4,18):
        for m in range(4,28):
            a,b=m//2,(m+1)//2
            for r in range(2,min(ell//2,a)+1):
                w=ell//2-r
                u=ell-2*r-w
                M1=2*a+w
                M2=2*b+u
                n=2*m+ell
                flags=comb(M1,a)*comb(M1-a,a-r)*comb(M2,b)*comb(M2-b,b-r)
                core=comb(M1,a)*comb(M1-a,a-1)*comb(M2,b)*comb(M2-b,b)
                G=comb(w+r,r-1)*comb(u+r,r)
                require(flags*G==core*comb(b,r)*comb(a-1,r-1),'completion count')
                pi=Fraction(comb(m,r)**2,comb(n,r)*comb(n-r,r))*Fraction(
                    comb(m-r,a)*comb(m-r,b)*comb(ell,w+r),comb(M1+M2,M1))
                require(pi==Fraction(flags,comb(n,m)*comb(n-m,m)),'coverage')
                for width,h,rem in [(a,w+1,r-1),(b,u,r)]:
                    require(comb(width+h+rem,width)*comb(h+rem,rem)==
                            comb(width+h+rem,rem)*comb(width+h,h),'entropy ratios')
                cells+=1
    print('even and odd cell counts, probabilities and entropy ratios',cells)


def conditional_cuts():
    # Target after fixing y has exactly t*I*J independent AD rows.
    # Check both orientations using actual indices and the full flag on C.
    graph=[(p,z) for p,z in product(choose(range(6),2),repeat=2) if not p&z]
    for I,J in product(range(1,6),repeat=2):
        for side in (0,1):
            cols=defaultdict(set)
            rows=defaultdict(set)
            for (p,z),i,j in product(graph,range(I),range(J)):
                y=(p,z)[side]
                rows[y].add(((z,p)[side],i,j))
                cols[y].add((p,z,i,j))
            require(all(len(rows[y])==len(cols[y])==6*I*J for y in rows),'target rank')
    for d in range(1,101):
        for a,b in product(range(1,35),repeat=2):
            # a=L/I, b=L/J. The minimum is per branch when each
            # branch is itself exact. Use one fixed orientation otherwise.
            require(min(Fraction(d,a*b),a,b)**3<=d,'per-branch inequality')
    print('conditional target ranks, rectangular capacity PASS')


def exact_padding_cuts():
    # Rank tests of the conditioned disjointness matrix over Q with
    # duplicate columns from the seeds. Compare both finite counts.
    def matrix_rank(rows):
        pivots={}
        for row in rows:
            x=list(map(Fraction,row))
            for j in range(len(x)):
                if not x[j]:
                    continue
                if j not in pivots:
                    pivots[j]=[v/x[j] for v in x]
                    break
                scale=x[j]
                x=[a-scale*b for a,b in zip(x,pivots[j])]
        return len(pivots)
    trials=0
    for a,r,w in [(2,2,0),(2,2,1),(3,2,0),(3,2,1),(3,3,1)]:
        M=2*a+w
        J=frozenset(range(M))
        # Fix y_1, y_2. The p_2 rows give repeated blocks or zero.
        y1=next(iter(choose(J,a-r)))
        cols=[z for z in choose(J,a-1) if y1<=z]
        rows=([int(not p&z) for z in cols for seed in (0,1)] for p in choose(J,a))
        rank=matrix_rank(rows)
        require(rank==len(cols),'conditioned incidence rank')
        require(rank*comb(M,a-r)*comb(M,a)==comb(M,a-1)*comb(M,a)*comb(a-1,r-1),
                'sum over y')
        trials+=1
    print('conditioned disjointness rank on two-seed cells:',trials)


def rates():
    # Independent bisection on the exact entropy functions after n -> infinity.
    from decimal import Decimal as D, localcontext
    with localcontext() as ctx:
        ctx.prec=126
        one=D(1)
        ln2=D(2).ln()
        def log(x):
            return x.ln()/ln2
        def H(x):
            return -x*log(x)-(1-x)*log(1-x) if 0<x<1 else D(0)
        c=(2/ln2-H(D(2)/3))/3
        def bisect(f):
            low=one/4
            high=one*2/5
            require(f(low)<0<f(high),'root bracket')
            for _ in range(90):
                x=(low+high)/2
                if f(x)<0:
                    low=x
                else:
                    high=x
            return (low+high)/2
        print('B ; s ; (rate/t-2B/3-c)*B for split lower and R50 upper ; gap * B/t')
        for B in (12,32,80,160,280):
            t=D(2)**(-B)
            h=H(t)
            a=(1-t)/4
            def holes(s):
                return (1-2*s*t)*H((1-2*s)*t/(1-2*s*t))
            def tail(s):
                return h-(1-2*s)*t-a*H(s*t/a)
            def both(s):
                return h-holes(s)
            root=bisect(lambda s:both(s)-tail(s))
            root50=bisect(lambda s:2*a*H(s*t/(2*a))-holes(s))
            lb=both(root)
            ub=both(root50)
            value=(lb/t-2*one*B/3-c)*B
            other=(ub/t-2*one*B/3-c)*B
            print(B,*(format(v,'.10f') for v in (root,value,other,value-other)))
        require(abs(value-D(8)/27)<D('0.004') and abs(other-D(2)/27)<D('0.004'),
                'subleading comparison')


if __name__=='__main__':
    check_letters()
    combinatorics()
    conditional_cuts()
    simulate(True)
    simulate(False)
    exact_padding_cuts()
    rates()
