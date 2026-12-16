"""Partial-word duals in a five-party exact restriction. Python 3.10+, stdlib.
n=18, m=5, ell=8, r=3, u=w=1. Fixed disjoint pads X,Y of size 3
are implicit. The remaining 12 bits index two halves of six.
"""
from collections import Counter, defaultdict
from fractions import Fraction as R
from functools import lru_cache
from itertools import combinations, product
from math import comb
from decimal import Decimal, localcontext


def check(q, message="check failed"):
    if not q:
        raise ArithmeticError(message)


def bits(p):
    return tuple(1 << i for i in range(p.bit_length()) if (p >> i) & 1)


def subsets(p, k):
    return tuple(map(sum,combinations(bits(p),k)))


L, J, U, V = 2**19, 4095, 63, 63 << 6
labels = (0,1,3,4,9,10,12,13)
B = 1 << 10  # spare room for tags and offsets
check(450*B <= L)


@lru_cache(None)
def colour(t):
    # Round-robin 1-factorization of K_6. Infinity is vertex 5.
    a,b = (i.bit_length()-1 for i in bits(t))
    return a if b==5 else (3*(a+b))%5


def target_choices():
    # x,y exclude their pads. For a fixed x on the left there are four
    # possible holes. Their colours include at least one complete pair.
    for u in bits(U):
        check({colour(u|v) for v in bits(U^u)} == set(range(5)))
    choices = {}
    for x1,y1 in product(bits(U),repeat=2):
        if x1==y1:
            continue
        for x2,y2 in product(bits(V),repeat=2):
            if x2==y2:
                continue
            H1,H2 = U^x1^y1,V^x2^y2
            good = []
            for h1,h2 in product(bits(H1),bits(H2)):
                l = tuple(x1|a for a in bits(H1^h1))
                r = tuple((y2|b)>>6 for b in bits(H2^h2))
                lc,rc = set(map(colour,l)),set(map(colour,r))
                pairs = ({0,1},{2,3})
                if any(s<=lc for s in pairs) and any(s<=rc for s in pairs):
                    good.append((x2|h2,y1|h1,l,r))
            check(good)
            choices[x1|x2,y1|y2] = good[0]
    check(len(choices)==900)
    return choices


@lru_cache(None)
def window(t, family, mode):
    if mode=="basis":
        h = colour(t)
        if h==4 or h^1 not in set(map(colour,family)):
            return None
        return R(1)
    # coefficient [X] of the cardinal polynomial at t
    a,b = (s for s in family if s!=t)
    return R(-a-b,(t-a)*(t-b))


@lru_cache(None)
def local(t, mode, dual):
    if mode=="basis":
        v = ((1,1),(1,-1),(1,2),(-2,1),(1,3))[colour(t)]
        scale = sum(a*a for a in v) if dual else 1
        return tuple(R(a,scale) for a in v)
    return (t,1) if dual else (1,t)


def ap_test():
    # True tags are equal before the two offsets are chosen. Decode even
    # against all wrong potential tags. Includes the AP guard at C.
    lookup = {(t+a,t+max(labels)-a):t for t in range(64) for a in labels}
    check(len(lookup)==64*len(labels))
    check(max(map(max,lookup))<B)
    for t,i,j in product(range(64),labels,labels):
        check(lookup.get((t+i,t+max(labels)-j))==(t if i==j else None))
    return lookup


@lru_cache(None)
def deletions(p):
    return tuple(p^a for a in subsets(p,3))


def rank(vectors):
    rows = [list(map(R,v)) for v in vectors]
    k = 0
    for i in range(len(rows[0])):
        pivot = next((j for j in range(k,len(rows)) if rows[j][i]),None)
        if pivot is None:
            continue
        rows[k],rows[pivot] = rows[pivot],rows[k]
        for j in range(k+1,len(rows)):
            if rows[j][i]:
                t = rows[j][i]/rows[k][i]
                rows[j] = [a-t*b for a,b in zip(rows[j],rows[k])]
        k += 1
    return k


def active_components(families, expected):
    # Each flag forces its active edge weights to be equal. Overlaps between
    # flags identify variables. Unused input edges have free coefficients.
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for group in families:
        a = root(group[0])
        for w in group[1:]:
            parent[root(w)] = a
    check(set(parent)==set(expected))
    count = Counter(root(e) for e in parent)
    total = comb(12,5)*comb(7,5)
    nullity = total-len(parent)+len(count)
    print("active components",len(count),"largest",max(count.values()),
          "kernel on fixed padding including unused",nullity)
    return nullity


def cell(choices, mode):
    groups = sorted(set(t[:2] for t in choices.values()))
    check(len(groups)<=225)
    lookup = ap_test()
    wanted = [int(i==k and j==l) for i,j,k,l in product(range(2),repeat=4)]
    # Build C coefficient table from the proposed inverse image of each flag.
    tab = defaultdict(dict)
    group_id = {pq:h for h,pq in enumerate(groups)}
    bases = Counter()
    for (x,y),(P,Q,left,right) in choices.items():
        K = J^P^Q
        h = group_id[P,Q]
        for t,w in product(left,right):
            a,b = window(t,left,mode),window(w,right,mode)
            if a is None or b is None:
                continue
            p = t | ((K & V) ^ (w<<6)) | (P & x)
            z = (w<<6) | ((K & U) ^ t) | (Q & y)
            check((p&z)==0 and p.bit_count()==z.bit_count()==5)
            ca = 2*h+bits(P).index(p&P)
            cb = 2*h+bits(Q).index(z&Q)
            i,j = deletions(p).index(x),deletions(z).index(y)
            dest = tab[ca,cb,t,w]
            check((i,j) not in dest)
            dest[i,j] = (x,y,a*b)
            bases[colour(t)//2,colour(w)//2] += 1
    # Forward expansion. D uses p, E uses z. Enumerate their filters
    # independently, including possible spurious p,z pairings.
    words = subsets(J,5)
    paths = defaultdict(list)
    families = defaultdict(list)
    edges_used = Counter()
    tested = live = 0
    for h,(P,Q) in enumerate(groups):
        K = J^P^Q
        D,E = [],[]
        for p in words:
            if not (p&Q) and (p&P).bit_count()==1:
                D.append((p,2*h+bits(P).index(p&P),((K&V)&~p)>>6))
        for z in words:
            if not (z&P) and (z&Q).bit_count()==1:
                E.append((z,2*h+bits(Q).index(z&Q),(K&U)&~z))
        for (p,ca,wd),(z,cb,te) in product(D,E):
            if p&z:
                continue
            t,w = p&U,(z&V)>>6
            check(t==te and w==wd)
            tested += 100
            # The 10 x 10 deletion headers are independent of the AP offsets.
            bucket = tab.get((ca,cb,t,w))
            if not bucket:
                continue
            for (i,j),(x,y,c) in bucket.items():
                check(deletions(p)[i]==x and deletions(z)[j]==y)
                # Physical check of every returned pair of residual labels.
                for a,b in product(labels,repeat=2):
                    u,v = i*B+t+a,j*B+w+b
                    f,e = ca*B+wd+13-b,cb*B+te+13-a
                    check(max(u,v,f,e)<L and (u//B,v//B,f//B,e//B)==(i,j,ca,cb))
                    check((lookup[u%B,e%B],lookup[v%B,f%B])==(t,w))
                A,Bv = local(t,mode,False),local(w,mode,False)
                Dv,Ev = local(wd,mode,True),local(te,mode,True)
                terms = [c*a*b*e*f for a,b,e,f in product(A,Bv,Ev,Dv)]
                check(all(terms))
                paths[x,y].append(terms)
                families[x,y].append((p,z))
                edges_used[p,z] += 1
                live += 1
    check(len(paths)==900 and live==sum(map(len,tab.values())))
    for flag,vs in paths.items():
        check(len(vs)==(4 if mode=="basis" else 9))
        check([sum(row) for row in zip(*vs)]==wanted)
        check(rank([[a for a,b in zip(row,wanted) if not b] for row in vs])==len(vs)-1)
    if mode=="basis":
        check(len(bases)==4)
    print(mode,"groups",len(groups),"candidate headers",tested,
          "active",live,"input edges used",len(edges_used),
          "flags",len(paths),"widths",2*len(labels),2*len(labels),
          "correct",len(paths)*4*len(labels)**2,"wrong=0",
          "per-flag kernel=1")
    if mode=="basis":
        print("basis choices by path",dict(sorted(bases.items())))
    active_components(families.values(),edges_used)


def polynomial_check():
    for h in range(1,11):
        nodes = [k*k+3 for k in range(1,2*h)]
        result = [[R(0) for _ in range(h)] for _ in range(h)]
        for z in nodes:
            poly = [1]
            den = 1
            for w in nodes:
                if z!=w:
                    poly = [a-w*b for a,b in zip([0]+poly,poly+[0])]
                    den *= z-w
            weight = R(poly[h-1],den)
            check(weight)
            for i,j in product(range(h),repeat=2):
                result[i][j] += weight*z**(i+h-1-j)
        check(all(result[i][j]==(i==j) for i,j in product(range(h),repeat=2)))
    print("cardinal-polynomial tests h=1..10 PASS")


def ratios():
    count=0
    for m in range(2,33):
        for r in range(1,m):
            if (m-r)%2:
                continue
            for w in range(1,8):
                for u in range(1,(m-r)//2+1):
                    p = R(comb((m-r)//2,u)*comb(r+w,w),comb(m+w,u+w))
                    p0 = R(comb(r+w,w),comb(m+w,w))
                    M = comb(w+u,u)
                    check((p/p0)**2/M == M*R(comb((m-r)//2,u),comb(m,u))**2)
                    count+=1
    print("private-colour identities",count)


def dense(n,k,c,dual=False):
    # Column k of I+c*11^T or row k of its inverse.
    val = R(-c,1+c*n) if dual else c
    return [val+(k==i) for i in range(n)]


def check_controlled(h):
    # For each j, use the A basis indexed by j's parity. Check even
    # coefficients not on the diagonal, using rational arithmetic.
    for c in (1,2):
        for i in range(h):
            a = dense(h,i,c)
            for d in range(h):
                b = dense(h,d,c,True)
                check(all(a) and all(b))
                check(sum(x*y for x,y in zip(a,b))==(i==d))
    for phase in range(2):
        for parity in range(2):
            # (a_{i|j} tensor b_j) vs. (dual_{k|l} tensor dual_l).
            for j,l in product(range(h),repeat=2):
                right = sum(x*y for x,y in zip(dense(h,j,phase+1),dense(h,l,phase+1,True)))
                if j==l:
                    check(right==1 and (j+parity)%2==(l+parity)%2)
                else:
                    check(right==0)


def every_colour(shuffle):
    # Same fixed pads, now all 2970 internal flags. Use a deterministic
    # finite certificate from a seeded sampler; the existence proof is
    # separate. A, E use p's code and B, D use z's code.
    from random import Random
    from math import isqrt
    rng = Random(391822)
    m,r,ell = 5,3,8
    words = subsets(J,m)
    Zs = subsets(J,ell-2*r)
    f = len(subsets(words[0],r))
    R0 = comb(ell,2*r)*comb(2*r,r)
    h = isqrt(R0)//2
    check((len(Zs),f,R0,h)==(66,10,560,11))
    check_controlled(h)
    trials = 40
    B0 = 128
    check(max(f,len(Zs))*trials*B0<=L and 64+max(labels)<=B0)
    ca = [{p:rng.randrange(2*h) for p in words} for _ in range(trials)]
    cb = [{z:rng.randrange(2*h) for z in words} for _ in range(trials)]
    colours = {Z:k for k,Z in enumerate(Zs)}
    s = Counter()
    flags = 0
    used = set()
    families = []
    for x in subsets(J,m-r):
        for y in subsets(J^x,m-r):
            flags += 1
            T = J^x^y
            candidates = [(x|a,y|b) for a in subsets(T,r) for b in subsets(T^a,r)]
            check(len(candidates)==R0)
            # Desired bases vary with the output and the neighbour's label.
            phase,parity = (x^y)&1,((x^y)>>1)&1
            pick = {}
            # Both orders are fixed offline when the C table is built.
            if shuffle:
                rng.shuffle(candidates)
            order = rng.sample(range(trials),trials) if shuffle else range(trials)
            for count,t in enumerate(order):
                for p,z in candidates:
                    lab,lb = ca[t][p],cb[t][z]
                    j = lb%h
                    if lb//h==phase and lab//h==(parity+j)%2:
                        pick.setdefault((lab%h,j),(t,p,z))
                if len(pick)==h*h:
                    break
            check(len(pick)==h*h,(x,y,len(pick)))
            families.append([(p,z) for t,p,z in pick.values()])
            s[count+1]+=1
            for (i,j),(t,p,z) in pick.items():
                Z = J^p^z
                used.add((p,z))
                W = J^Z
                # Forward local tests. D, E receive only their own word and
                # the index of Z. They never receive x,y or the other labels.
                check(not (p&Z or z&Z or p&z))
                pred_z,pred_p = W^p,W^z
                check(ca[t][pred_p]==ca[t][p]==h*((parity+j)%2)+i)
                check(cb[t][pred_z]==cb[t][z]==h*phase+j)
                ltag,rtag = p&U,z&V
                check(pred_p&U==ltag and pred_z&V==rtag)
                # C recovers p,z using only the two half tags and W.
                p0,z0 = ltag|((W&V)^rtag),rtag|((W&U)^ltag)
                u,v = deletions(p).index(x),deletions(z).index(y)
                check((deletions(p0)[u],deletions(z0)[v])==(x,y))
                check(max((t*f+u)*B0,(t*f+v)*B0,(t*len(Zs)+colours[Z])*B0)+127<L)
    check(flags==2970)
    print("all colours: shuffled",shuffle,"flags",flags,"candidates per flag",R0,
          "controlled basis pairs",h*h,"max trials visited",max(s),"allocated",trials,
          "width",h*len(labels),"input edges used",len(used),
          "correct",flags*(h*len(labels))**2,"by factorisation")
    nullity = active_components(families,used)
    if shuffle:
        check(len(used)==16632 and nullity==1)


def pool_local():
    # Isolated test of asymmetric local selectors on two pools.
    # No physical width claimed at this small n.
    n,m,r = 16,5,2
    Xp,Yp = 15,240
    outside = ((1<<n)-1)^Xp^Yp
    T = (1<<n)-1
    accepted = 0
    for X,Y,Z in product(subsets(Xp,r),subsets(Yp,r),subsets(outside,2)):
        allowed = T^X^Y^Z
        for p in subsets(allowed,m):
            z = allowed^p
            # A and E know X but not Y. B and D know Y but not X.
            a = p & ~Yp
            e = (T^Yp) & ~(X|Z|z)
            b = z & ~Xp
            d = (T^Xp) & ~(Y|Z|p)
            check(a==e and b==d)
            p0 = a | ((allowed & Yp) & ~b)
            check(p0==p and allowed^p0==z)
            accepted += 1
    # Check the four filters independently across all wrong input pairs
    # for a canonical choice. Permutations within pools move it to any other.
    X,Y,Z = 3,48,768
    rows = subsets(T^X,m)
    zs = subsets(T^Y,m)
    col = {z for z in zs if not z&(X|Z)}
    actual = {(p,z) for p in rows if not p&(Y|Z) for z in col if not p&z}
    check(actual=={(p,T^X^Y^Z^p) for p in subsets(T^X^Y^Z,m)})
    # Both restricted labels still distinguish all local choices.
    flags = 0
    for xpart,ypart in product(subsets(Xp,2),subsets(Yp,2)):
        for x0,y0 in product(bits(outside),repeat=2):
            if x0==y0:
                continue
            x=xpart|(Yp^ypart)|x0
            y=(Xp^xpart)|ypart|y0
            holes=T^x^y
            f={(x^xpart^a)&~Yp for a in subsets(holes,r)}
            g={(y^ypart^b)&~Xp for b in subsets(holes,r)}
            check(len(f)==len(g)==15)
            flags+=1
    print("pool selectors: n=16 accepted",accepted,"flags",flags,
          "(local rules only)")


def pool_capacity(n,ell,r):
    # Rigorous integer capacities. Bounds count every trial and every pad.
    from math import isqrt
    k = isqrt(n*ell)//2*2
    m = (n-ell)//2
    check(n==2*m+ell and k>=2*r)
    ceil = lambda a,b: (a+b-1)//b
    q = ceil((2*n+1)*comb(n,2*k)*comb(2*k,k),
             comb(m,k//2)**2*comb(m-k//2,k//2)**2)
    pads = ceil((n+1)*comb(k,r),comb(k//2,r))
    headers = q*pads*(16*n)*max(comb(m,r),comb(n-2*k,ell-2*r))
    R0 = comb(ell,2*r)*comb(2*r,r)
    head = isqrt(R0)//2
    port = (1<<(n+1))//headers
    check(2**(n-k+1)<=port)
    b = isqrt(port.bit_length()-2)
    ap = ceil(2**(b*(b-1)),1+b*2**(2*b))
    check(2**(b*b)<=port//2 and head>0)
    tiles = ceil(2**(n+1),head*ap)**2
    print("pool capacity only n",n,"ell",ell,"r",r,"pool size",k,
          "log2(headers)<",headers.bit_length(),"log2(k)<",tiles.bit_length(),
          "log2(d)>=",comb(n-m,m).bit_length()-1)


def global_capacity(n,ell,r):
    # Fixed-pad construction with a separate physical copy for each pad
    # and each returned wire rectangle. All checks here are integer bounds.
    from math import isqrt
    m=(n-ell)//2
    check(2*m+ell==n and 0<2*r<ell)
    ceil=lambda a,b:(a+b-1)//b
    D=comb(m,r)
    W=comb(n-2*r,ell-2*r)
    G=comb(ell,2*r)*comb(2*r,r)
    pads=ceil((2*n+1)*comb(n,2*r)*comb(2*r,r),D**2)
    # Maximum right degree vs minimum left degree in the matching problem.
    check(comb(m-1,r-1)**2 >= pads*G*comb(n,2))
    # A pair of adjacent edges has at least ell-1 common unused sites.
    den=comb(n,2*r)
    num=comb(ell-1,2*r)
    L=1<<(n+1)
    port=L//((16*n+8)*max(D,W))
    check(port>=2**(1+(n-2*r+1)//2))
    b=isqrt(port.bit_length()-2)
    size=ceil(2**(b*(b-1)),1+b*2**(2*b))
    h=1<<((isqrt(G)//2).bit_length()-1)
    width=h*(1<<(size.bit_length()-1))
    check(2**(b*b)<=port//2 and L%width==0 and h>=2)
    k=pads*(L//width)**2
    check(k*num >= 5*n*den)
    check(k*comb(ell,2*r)>=den)
    print("fixed-pad global certificate n",n,"ell",ell,"r",r,
          "log2(k)<",k.bit_length(),"log2(d)>=",comb(n-m,m).bit_length()-1,
          "Hall and coverage inequalities PASS (capacity only)")


def exact_point():
    # n here is only a common denominator for rates. Compare powers of
    # two without evaluating any floating-point logarithm.
    n,ell,r=40000,400,139
    m=(n-ell)//2
    def entropy_exp(a,b):
        return R(a**a,b**b*(a-b)**(a-b))
    D = entropy_exp(m,r)
    W = entropy_exp(n-2*r,ell-2*r)
    upper = entropy_exp(n,2*r)/entropy_exp(ell,2*r)*max(R(1),W/D)**2
    check(upper < 2**(51*n//1000))
    check(upper > 2**(509*n//10000))
    check(max(D,W)**2 < 2**(n+2*r))
    print("exact fixed-s rate at t=.01, s=.003475 in (.0509,.0510)")


def entropy_rates():
    with localcontext() as ctx:
        ctx.prec=90
        Q = Decimal
        log2 = Q(2).ln()
        def H(t):
            return (-t*t.ln()-(1-t)*(1-t).ln())/log2 if 0<t<1 else Q(0)
        def F(x,y):
            return x*H(y/x)
        def root(t,kind):
            a=(1-t)/2
            low,high=Q(0),t/2
            for _ in range(175):
                s=(low+high)/2
                w=t/2-s
                cost=H(t)-H(2*s)
                if kind=="all":
                    cost=F(1-2*s,t-2*s)
                if kind=="split":
                    u=w/3
                    cost-=F(w+u,u)+2*F((a-s)/2,u)-2*F(a,u)
                if F(a,s)>cost:
                    high=s
                else:
                    low=s
            return (low+high)/2
        coef=2/(3*log2)-H(Q(2)/3)/3
        print("linear term",str(coef)[:22])
        for e in (2,3,4,6,10,20,40):
            t=Q(10)**(-e)
            a=(1-t)/2
            r=root(t,"all")
            u=root(t,"split")
            cost=H(2*r)-t*H(2*r/t)
            alt=H(t)-F(1-2*r,t-2*r)
            check(abs(cost-alt)<t*Q("1e-42"))
            check(abs(F(a,r)-F(1-2*r,t-2*r))<t*Q("1e-42"))
            check(cost<H(2*u)<H(2*u)+2*u)
            check(F(a,r)+(1-2*r)/2 < 1)
            B0=-t.ln()/log2
            print("t=1e-%d"%e,"s/t=%.10f"%(r/t),"old=%.11g"%(H(2*u)+2*u),
                  "partial=%.11g"%H(2*u),"all=%.11g"%cost,
                  "linear=%.10f"%(cost/t-2*B0/3))
        check(abs(cost/t-2*B0/3-coef)<Q("0.01"))


if __name__ == "__main__":
    polynomial_check()
    ratios()
    choices = target_choices()
    for mode in ("basis","interpolate"):
        cell(choices,mode)
    every_colour(False)
    every_colour(True)
    pool_local()
    pool_capacity(100000,1000,348)
    pool_capacity(1000000,10000,3475)
    global_capacity(1000000,10000,3475)
    exact_point()
    entropy_rates()
    print("PASS")
