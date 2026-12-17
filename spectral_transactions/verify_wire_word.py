#!/usr/bin/env python3
"""R55 independent audit. Python 3.10+, standard library only.

Rational or integer equality except for the explicitly marked asymptotic
decimal calculation. Small cells are tested by contracting the five local
maps in two stages. No import of previous experiments.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product, combinations
from math import comb, prod
from collections import Counter


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def subsets(G, r):
    return tuple(frozenset(a) for a in combinations(sorted(G), r))


def rank(rows):
    piv = {}
    for row in rows:
        v = list(map(Q, row))
        for c in range(len(v)):
            if not v[c]:
                continue
            if c not in piv:
                piv[c] = [x/v[c] for x in v]
                break
            scale = v[c]
            v = [x-scale*y for x, y in zip(v, piv[c])]
    return len(piv)


def tensor_cut_audit():
    # A tiny instance with unrestricted signed maps (not a recovery).
    # Deliberately compress B images, vary the support, and sum over p,z
    # before flattening. Columns have the indices (B word, j, C label, e).
    from random import Random
    rng = Random(55109)
    L, N = 2, 4
    M = [[int(p!=z) for z in range(N)] for p in range(N)]
    # m=1,n=4 graph. L=2 is a test of the dimension-free rank lemma.
    T = range(L)
    nt = eq = improved = 0
    for trial in range(9):
        rnd = lambda: rng.randrange(-2,3)
        A = {(p,u,x,i):rnd()*(p!=trial%5) for p,u,x,i in product(range(N),T,range(N),T)}
        B = {(z,v,y,j):rnd()*((v+z)%N==y or trial%3==0)
             for z,v,y,j in product(range(N),T,range(N),T)}
        C = {(u,v,f,e,c):rnd() for u,v,f,e,c in product(T,repeat=5)}
        D = {(p,f,l):rnd() for p,f,l in product(range(N),T,T)}
        E = {(z,e,q):rnd() for z,e,q in product(range(N),T,T)}
        for group in [(y,) for y in range(N)]+[(0,1),(1,2,3),tuple(range(N))]:
            xs = [x for x in range(N) if any(x!=y for y in group)]
            ps = [p for p in range(N) if any(A[p,u,x,i] for u,x,i in product(T,xs,T))
                  and any(D[p,f,l] for f,l in product(T,T))]
            zs = [z for z in range(N) if any(B[z,v,y,j] for v,y,j in product(T,group,T))
                  and any(E[z,e,q] for e,q in product(T,T))]
            cut = rank([[M[p][z] for z in zs] for p in ps])
            left = list(product(xs,T,T))
            right = list(product(group,T,T,T))
            pre = {(p,u,f,x,i,l):A[p,u,x,i]*D[p,f,l]
                   for p,u,f,(x,i,l) in product(ps,T,T,left)}
            post = {(z,u,f,y,j,c,q):sum(B[z,v,y,j]*E[z,e,q]*C[u,v,f,e,c]
                                         for v,e in product(T,T))
                    for z,u,f,(y,j,c,q) in product(zs,T,T,right)}
            mat = [[sum(pre[p,u,f,x,i,l]*M[p][z]*post[z,u,f,y,j,c,q]
                        for p,z,u,f in product(ps,zs,T,T))
                    for y,j,c,q in right] for x,i,l in left]
            limit = min(len(xs),cut)*L*L
            got = rank(mat)
            check(got<=limit, 'conditional rank')
            nt += 1
            eq += got==limit
            improved += cut<len(zs)
    print('signed five-map tests / equality / rank below column count', nt, eq, improved)


def audit_counts():
    tested = 0
    for a in range(2,16):
        for r in range(1,a+1):
            for w in range(7):
                M = 2*a+w
                ell, n = 2*(r+w), 2*(M+r)
                E = comb(n,2*a)*comb(n-2*a,2*a)
                check(E==comb(n,ell)*comb(4*a,2*a),'edge count')
                core = comb(M,a)**2*comb(M-a,a-1)*comb(M-a,a)
                check(core<=comb(n-2*r+1,ell-2*r+1)*comb(4*a,2*a),'AB')
                count = comb(M,a-1)*comb(M,a)*comb(a-1,r-1)
                by_y = comb(M,a-r)*comb(M,a)*comb(M-a+r,r-1)
                check(count==by_y and count<=2**(n-2*r)*comb(a,r),'column sum')
                tested += 1
    print('R54 exact symmetric types',tested)


def audit_rate():
    # Unrelaxed factorial entropy rates. Unlike a bisection on the two
    # simplified R54 formulae, solve the exact type intersection by Newton.
    with localcontext() as ctx:
        ctx.prec = 142
        D = Decimal
        ln2 = D(2).ln()
        lg = lambda x: x.ln()/ln2
        def h(q):
            return -q*lg(q)-(1-q)*lg(1-q)
        def volume(x,y):
            return x*h(y/x)
        def diff(x,y,dx,dy):
            return dx*lg(x/(x-y))+dy*lg((x-y)/y)
        c = (2/ln2-h(D(2)/3))/3
        print('B / next root term / next lower-bound term / R50 gap scale')
        for B in [12,32,80,160,320]:
            t = D(2)**(-B)
            a = (1-t)/4
            target = h(t)+1-t
            s = D('0.31')
            for _ in range(9):
                M = (1-2*t*s)/2
                ab = 2*volume(M,a)+2*volume(M-a,a)
                col = 2*volume(M,a)+volume(a,t*s)
                der = 2*diff(M-a,a,-t,0)-diff(a,t*s,0,t)
                s -= (ab-col)/der
            check(abs(ab-col)<t*D('1e-34'),'type intersection')
            # Use the exact active edge count for the first cut.
            lb = target-ab
            r = D('0.32')
            for _ in range(9):
                x = 1-2*t*r
                y = t*(1-2*r)
                residual = volume(x,y)-volume(2*a,t*r)
                deriv = diff(x,y,-2*t,-2*t)-diff(2*a,t*r,0,t)
                r -= residual/deriv
            check(abs(residual)<t*D('1e-34'),'R50 root')
            old = h(t)-volume(2*a,t*r)
            delta = (s-D(1)/3-D(1)/(9*B))*B**2
            coeff = (lb/t-D(2)*B/3-c)*B
            gap = (lb-old)*B/t
            print(B,*(format(z,'.10f') for z in (delta,coeff,gap)))
        expected = (4-3*lg(D(3)))/27
        check(abs(delta-expected)<D('0.001') and abs(coeff-D(8)/27)<D('0.001')
              and abs(gap-D(2)/9)<D('0.001'),'independent asymptotics')


def lagrange(nodes,t):
    return tuple(prod(Q(t-b,a-b) for b in nodes if a!=b) for a in nodes)


def data(K):
    d = 4*K-4
    x = tuple(10*(k+1) for k in range(K))
    h = tuple(range(20*K+1,20*K+d+1))
    return d,x,h


def evalpoint(x,i,j):
    return ((x,-x),(2-x,4+x))[i][j]


@lru_cache(None)
def side(K,isB,bit,h):
    d,x,_ = data(K)
    center = ((0,3),(1,2))[isB][bit]
    anchors = tuple((evalpoint(z,bit,bit)-center)**2 for z in x)
    return lagrange(anchors,(h-center)**2)


@lru_cache(None)
def decoder(K,i,j,k):
    d,x,h = data(K)
    u = evalpoint(x[k],i,j)
    c = 2*(K-1)*((0,3)[i]+(1,2)[j])
    return tuple(v*(1+Q(u-t,sum(h)-c)) for t,v in zip(h,lagrange(h,u)))


def words(K,i,j):
    return [tuple(a*b for a,b in product(side(K,0,i,h),side(K,1,j,h)))
            for h in data(K)[2]]


def recovery(K,i,j,di,dj):
    d,x,h = data(K)
    m = words(K,i,j)
    failed = 0
    for k in range(K):
        w = decoder(K,di,dj,k)
        check(all(w),'necessary samples')
        for q in range(K**2):
            got = sum(v*row[q] for v,row in zip(w,m))
            failed += got!=int(q==k*(K+1))
    return failed


def test_interpolation():
    for K in (2,3,4,5,7):
        d,x,h = data(K)
        for i,j in product(range(2),repeat=2):
            m = words(K,i,j)
            check(all(all(row) for row in m),'dense output')
            check(rank(m)==d,'product rank')
            check(recovery(K,i,j,i,j)==0,'exact output')
            check(recovery(K,1-i,j,i,j)>0 and recovery(K,i,1-j,i,j)>0,'wire use')
            # Explicit deletion test for each of the twelve samples.
            if K==4:
                for q in range(d):
                    for k in range(K):
                        v = tuple(int(z==k*(K+1)) for z in range(K*K))
                        check(rank(m[:q]+m[q+1:]+[v])==d,'deletion cannot be repaired')
        print('K / independent samples / target coordinates checked', K,d,4*K**3)

def small_cell():
    # n=14,m=5: 6 balanced coordinates and two fixed padding positions.
    # Core consists of six free positions. Fill one on each side, delete
    # one from each of the two-element input words.
    K=4
    d,_,ts=data(K)
    reg=frozenset(range(6))
    active=subsets(reg,3)[:d]
    out=subsets(reg,3)[:K]
    J=frozenset(range(6,12))
    X,Y=frozenset([12]),frozenset([13])
    ps=subsets(J,2)
    holes=subsets(J,2)
    off=(0,1,3,4)
    L=2**15
    base=2*d*len(ps)+max(off)
    check(max(len(holes),2)*base<=L,'physical slots')

    def send(h,p,s,minus):
        tag=2*(h*len(ps)+ps.index(p))
        return tag+(max(off)-s if minus else s)
    def recv(u,v):
        delta=u+max(off)-v
        if delta not in [2*s for s in off]:
            return None
        s=delta//2
        if (u-s)%2:
            return None
        h,r=divmod((u-s)//2,len(ps))
        return h,ps[r],s
    # AC emits the left word, BC emits the right word. Their parity
    # controls depend on the physical wire slot, not on a public seed.
    def emit(h,p,r,s,right):
        u=send(h,p,s,False)
        reduced=frozenset([sorted(p)[r]])
        digits=side(K,right,u%2,ts[h])
        return u,reduced,digits
    # D has p, hypothesizes a hole set and sends the predicted z.
    # E has z, hypothesizes a hole set and sends the predicted p.
    def guesses(h,p,s):
        return {H:send(h,J-p-H,s,True) for H in holes if not H&p}

    # Verify each product packet and each cancellation by separation:
    # C enforces equal holes. For each surviving core flag and diagonal
    # check the complete K^3 rational table via test_interpolation.
    core=Counter()
    prefix=set()
    for h,p,z in product(range(d),ps,ps):
        if p&z:
            continue
        check((active[h]|p).isdisjoint((reg-active[h])|z),'shared input')
        for j,i in product(off,repeat=2):
            cd=guesses(h,p,j)
            ce=guesses(h,z,i)
            common=set(cd)&set(ce)
            check(common=={J-p-z},'hole check')
            H=next(iter(common))
            for s in off:
                check(recv(send(h,p,s,False),ce[H])==((h,p,s) if s==i else None),'AE')
                check(recv(send(h,z,s,False),cd[H])==((h,z,s) if s==j else None),'BD')
            for a,b in product(range(2),repeat=2):
                u,x,A=emit(h,p,a,i,False)
                v,y,B=emit(h,z,b,j,True)
                check(recv(u,ce[H])==(h,p,i) and recv(v,cd[H])==(h,z,j),'C reads')
                check(u%2==i%2 and v%2==j%2 and all(A) and all(B),'local polynomial')
                core[x,y,i,j,h]+=1
                prefix.add((x,y))
    check(len(prefix)==30 and len(core)==30*16*d and set(core.values())=={12},'G=12')
    flags={(x|X|q,y|Y|(reg-q)) for x,y in prefix for q in out}
    check(len(flags)==120 and all(len(x)==len(y)==5 and not x&y for x,y in flags),'flags')
    # The filtered row set has full support in h at every projected y.
    # Projecting onto allowed A words removes p containing the core y
    # only if *every* reduction still intersects y. Use p avoiding y as
    # a minor, which already has full column rank.
    y=next(iter(subsets(J,1)))
    subcols=[z for z in ps if y<=z]
    minor=[[int(not p&z) for z in subcols] for p in ps if not p&y]
    check(rank(minor)==len(subcols)==5,'core column rank')
    big=[[int(h==k and not p&z) for k,z in product(range(d),subcols)]
         for h,p in product(range(d),ps) if not p&y]
    check(rank(big)==60,'full conditional rank')
    # Collecting K output labels does not multiply the input rank.
    check(rank([r*K for r in big])==60,'reuse')
    whole=len(flags)*16
    print('n=14 K=4: flags / output entries / core terms / max slot allocation',
          len(flags),whole,sum(core.values()),len(holes)*base)
    print('per core y: singleton rank sum / grouped rank', K*60,60)
    print('conditional rank of final response (sum, grouped)',
          sum(len({x for x,y in flags if y==v})*16 for v in {y for x,y in flags}),
          sum(len({x for x,y in flags if (y&J)==v})*16 for v in {y&J for x,y in flags}))
    print('freeze A or B bit: wrong coordinates including amplitude errors',
          *(sum(30*4*recovery(K,0 if freeze==0 else i,0 if freeze==1 else j,i,j)
                for i,j in product(range(2),repeat=2)) for freeze in (0,1)))


def group_test():
    # Count neighborhood unions after forgetting g positions.
    tests=0
    for n in range(4,11):
        for m in range(1,n//2+1):
            ell=n-2*m
            nodes=subsets(range(n),m)
            neighbors={x:[y for y in nodes if not x&y] for x in nodes}
            for g in range(n+1):
                G=frozenset(range(g))
                load=comb(g,min(g//2,ell))
                total=0
                for x in nodes:
                    counts=Counter(y-G for y in neighbors[x])
                    check(max(counts.values())<=load,'multiplicity')
                    total+=len(counts)
                check(total*load>=len(nodes)*comb(n-m,m),'partition rank')
                tests+=1
    print('neighborhood grouping tests',tests)


def large_case():
    # Capacity calculations only. Lower bounds on balanced binomials
    # from their mean avoid very large central factorials.
    from math import isqrt
    n=1000000
    ell=10000
    m=(n-ell)//2
    g=66000
    r=3476  # near the crossing for this block size
    a=m-g//2
    J=n-g-2*r
    D=comb(a,r)
    W=comb(J,ell-2*r)
    # R50-style coloring of the outside completions. Each trial
    # is carried on all four ports. Seed count does not multiply k.
    trials=16*n
    completions=comb(ell,r)*comb(ell-r,r)
    head=1<<((completions.bit_length()-1)//2)
    check(head**2<=completions and head<=comb(ell,r),'second moment')
    slots=trials*max(D,W)
    # Full partition register H0; number of distinct sample values
    # H=4(K-1) with K=floor(H0/4). At most 5 chunks cover H0 values.
    H0=comb(g,g//2)
    K=H0//4
    H=4*(K-1)
    check(H>=H0//2 and 5*K>=H0,'chunks')
    # F raw slots for a fixed header, 4*S0+{0,1} stores the control bit.
    L=1<<(n+1)
    F=L//slots
    b=F.bit_length()-4
    numdigits=isqrt(2*b)
    maxbits=(b+numdigits-1)//numdigits
    layer=(1<<(b-numdigits))//(1+numdigits*(1<<(2*maxbits)))
    V=2*(1<<(layer.bit_length()-1))
    check(not L%V and 2*(1<<(g+(J+1)//2))+(1<<(b+2))<=F,'AP packing')
    # M0 is the number of free core words of length a in a J-set.
    # C(J,a) >= 2^J/(J+1)*[a/(J-a+1)]^(J/2-a)
    shift=J//2-a
    M0=((1<<J)*a**shift)//((J+1)*(J-a+1)**shift)
    f=K*H*M0*D//(1<<n)
    check(L%(head*V)==0,'exact intervals')
    ratio=f//(L//(head*V))
    # Cover probability H0*C(J,ell)*C(2(a-r),a-r)/[C(n,ell) C(2m,m)]
    num=(2*n+1)*comb(n,ell)*(1<<(2*m))*(2*(a-r)+1)
    den=H0*comb(J,ell)*(1<<(2*(a-r)))
    P=(num+den-1)//den
    k=5*P*(L//(head*V))**2
    degree=comb(n-m,ell)
    check(ratio>1 and k<degree,'capacity comparison')
    print('capacity only n / g / log head / log V / floor lower log(F_B/sqrt(rho)) / upper log k / floor log d',
          n,g,head.bit_length()-1,V.bit_length()-1,ratio.bit_length()-1,k.bit_length(),degree.bit_length()-1)


if __name__=='__main__':
    tensor_cut_audit()
    audit_counts()
    test_interpolation()
    small_cell()
    group_test()
    large_case()
    audit_rate()
    print('PASS')
