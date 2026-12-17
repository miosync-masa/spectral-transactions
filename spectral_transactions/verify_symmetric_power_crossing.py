#!/usr/bin/env python3
"""SGTT R63. Exact small contractions and rigorous real bounds (python-flint).
Run python3 -B verify_symmetric_power_crossing.py. No R61/62 code imports.
The search over h is exploratory. All reported comparison certificates use Arb.
"""
from collections import defaultdict
from itertools import combinations, product
from math import comb, factorial, prod
from flint import arb as R, ctx

ctx.prec = 220


def check(ok, *data):
    if not ok:
        raise ArithmeticError(data)


def size(h, m):
    return comb(h + m - 1, m)


def words(h, n):
    if h == 1:
        yield (n,)
    else:
        for k in range(n + 1):
            for rest in words(h - 1, n - k):
                yield (k,) + rest


def multi(x):
    return factorial(sum(x)) // prod(map(factorial, x))


def add(a, b):
    return tuple(i+j for i, j in zip(a, b))


def coefficients(p):
    # T^p = sum c[u] S^(p-u) times central polarizations of degree 2u.
    c = [0]*(p+1)
    for u in range(p, -1, -1):
        c[u] = int(u == p) - sum(c[v]*comb(v, u)**2 for v in range(u+1, p+1))
    for j in range(p+1):
        check(sum(c[u]*comb(u,j)**2 for u in range(j,p+1)) == int(j == p))
    return c


def forms(k):
    n = sum(k)
    return [tuple(n*int(i == j) - t for j in range(len(k)))
            for i, count in enumerate(k) for t in range(count)]


def product_linear(fs, h):
    poly = {(0,)*h: 1}
    for f in fs:
        new = defaultdict(int)
        for key, coeff in poly.items():
            for i, ci in enumerate(f):
                if ci:
                    new[key[:i]+(key[i]+1,)+key[i+1:]] += ci*coeff
        poly = new
    return poly


def de_switch(k):
    # Each u-subset is ONE common control value at D and E.
    fs = forms(k)
    h, u = len(k), len(fs)//2
    de = defaultdict(int)
    for which in combinations(range(2*u), u):
        dp = product_linear((v for i,v in enumerate(fs) if i in which), h)
        ep = product_linear((v for i,v in enumerate(fs) if i not in which), h)
        for d,e in product(dp,ep):
            de[d,e] += dp[d]*ep[e]
    return de


def de_by_dp(k):
    # Compute the same sum without listing all switches, e.g. for u=10.
    h, u = len(k), sum(k)//2
    poly = {((0,)*h, (0,)*h): 1}
    for f in forms(k):
        out = defaultdict(int)
        for (d,e), value in poly.items():
            for i, c in enumerate(f):
                if c and sum(d) < u:
                    out[d[:i]+(d[i]+1,)+d[i+1:],e] += c*value
                if c and sum(e) < u:
                    out[d,e[:i]+(e[i]+1,)+e[i+1:]] += c*value
        poly = out
    return poly


def tensor_check(h, p):
    # Basis on each port = degree-p monomials. The target has multinomial
    # weights at A and B. Dividing their output coordinates removes them.
    full = defaultdict(int)
    for u, c in enumerate(coefficients(p)):
        n = 2*u
        denom = n**n * factorial(n)
        kernel = defaultdict(int)
        for k in words(h,n):
            ab = {a: multi(a)*prod(w**i for w,i in zip(k,a)) for a in words(h,u)}
            de = de_by_dp(k)
            if u <= 3:
                sep = de_switch(k)
                check({k:v for k,v in sep.items() if v} == {k:v for k,v in de.items() if v})
            for a,b in product(ab, repeat=2):
                factor = ab[a]*ab[b]*multi(k)
                if factor:
                    for (d,e), v in de.items():
                        kernel[a,b,d,e] += factor*v
        hist = list(words(h,p-u))
        for (a,b,d,e), v in kernel.items():
            check(v % denom == 0)
            if not v:
                continue
            # Two independent histories. Multiply at A,D and at B,E.
            for l,r in product(hist, repeat=2):
                entry = add(a,l), add(b,r), add(d,l), add(e,r)
                full[entry] += (v//denom)*multi(l)*multi(r)*c
    goal = {(a,b,b,a): multi(a)*multi(b) for a,b in product(words(h,p), repeat=2)}
    check({k:v for k,v in full.items() if v} == goal, h, p)
    print("exact coefficients h,p,entries,nonzeros:",h,p,size(h,p)**4,len(goal))


def log(x):
    return R(x).log()/R(2).log()


def H(x):
    return -x*log(x)-(1-x)*log(1-x)


def J(x,y):
    return x*H(y/x)


def law(h,p):
    H0 = size(h,p)
    check(h >= 4*p)
    out = []
    for u in range(p+1):
        M, hist, rank = size(h,2*u), size(h,p-u), comb(2*u,u)
        check(rank*hist <= H0)
        out.append((M*hist,log(H0**3)-log(hist*rank),log(hist)))
    return out


def mass(rows, alpha, beta=0):
    return sum(n * R(2)**(beta*q-alpha*w) for n,w,q in rows)


def root(rows):
    # 2^-115 absolute bracket. All branching decisions are interval-certified.
    den = 1 << 115
    l, u = 0, den
    check(mass(rows,0)>1 and mass(rows,1)<1)
    while u-l > 1:
        mid = (u+l)//2
        v = mass(rows,R(mid)/den)
        if v > 1:
            l = mid
        else:
            check(v < 1)
            u = mid
    return R(l)/den, R(u)/den


def root_tests():
    for h,p in [(8192,1),(7381,1),(46325,2),(127918,3),(261243,4),(1805016,9),(2282018,10),(2807865,11)]:
        lo,hi = root(law(h,p))
        print("root h,p",h,p,lo.str(20),hi.str(20))
    h=25840
    # One-sided cubic, paired with its reverse. Product of widths h*S_2.
    D=log(h*size(h,2))*R('1.5')
    rows=[(size(h,3),D-log(3),0),(h*h,D-log(h),log(h))]
    lo,hi=root(rows)
    print("one-sided cubic balanced over two digits",lo.str(20),hi.str(20))
    check(lo>R("0.660081544368"))
    hh=2282018
    print("p=10 coefficients:",coefficients(10))
    print("S_10=",size(hh,10)," S_20=",size(hh,20))
    check(all(coefficients(10)))
    rows=law(hh,10)
    lo,hi=root(rows)
    check(R("0.658352970700")<lo<hi<R("0.658352970701"))
    check(mass(rows,R("0.658352970701"))<1)
    return rows,lo,hi


def finite_rate(rows, lo, hi):
    # B>=16. All constants are decimals parsed as balls, or integer ratios.
    # The four columns of a certificate are upper bounds on the tilt mass and
    # the extra price, and lower margins in the rho and history capacity tests.
    slabs = [
        (".2",".32",".18",".393",".27",".028"),
        (".32",".4",".4",".437",".39",".059"),
        (".4",".454",".57",".465",".48",".092"),
        (".454",".5",".75","0",".53",".112"),
    ]
    t0=R(2)**-16
    small=R(1)/256
    e=R(1).exp()
    a0=1+H(R(2)/3)/2
    check(R("1.5")>a0)
    check(log(e)*(1-t0)-a0>R("-0.017") and log(e)<a0)
    check(log(e*(1-small)*3/4)>0)  # delta=t^.4, t/delta<=sqrt(t)<=1/256
    check(log(e)/(2*(R(1)/4)*(R(3)/4))<4)  # Taylor remainder for H near 1/2
    for i, row in enumerate(slabs):
        c,d,delta,r,beta,eps = map(R,row)
        tiltmass=mass(rows,lo+eps,beta)
        check(tiltmass<1)
        G=1-delta-small
        loss=-log(G-t0)+small
        gain=(beta*c-eps)*R("15.98")
        check(beta*c>eps and loss<gain)
        if i<3:
            check(3*r-1<c and r>d)
            z=1-2*r
            # f-w upper via log bounds, Q lower via the integral lower bound.
            C=r*log(e*(1-delta)/(2*r))-z*log(e*(G-t0)/z)
            margin=(c-3*r+1)*16-C-R("0.017")*c
            cap=(r-d)*16+r*log(e*(delta-t0)/(4*r))
        else:
            # Q(rho)>=f(rho) at every rho. At rho=1/2 even the case
            # history+switch > J(g,t)/2 fits since Q >= t*B/2.
            margin=delta/4-(1-delta)/2
            cap=log(e*(delta-t0)/2)/2
        check(cap>0 and margin>0)
        print("tail",i+1, "mass, price slack, rho slack, cap slack:",
              *(x.str(7) for x in (tiltmass,gain-loss,margin,cap)))
    def cover(t):
        return -log(1-t**(R(2)/5)-t.sqrt()-t)+t.sqrt()
    # Uniform comparison with the entire R59 envelope, not just a sampled split.
    gap=(R(2)/3-hi)*(16+log(e)*(1-t0))+lo*a0-log(9)/3-cover(t0)
    check(gap>R("0.022"))
    print("R59 formula minus R63 certificate, in units t, B>=16: >",gap.lower().str(8))
    for b in (16,20,24,32,48,64,96,128):
        t=R(2)**(-b)
        target=H(t)/t-a0
        mine=hi*target+cover(t)
        floor=R(2)/3*H(t)/t-log(9)/3
        check(mine<floor)
        print("B, R63/t upper formula, R59/t floor:",b,mine.str(14),floor.str(14))
    print("R63 linear coefficient:", ((log(e)-a0)*hi).str(18))
    # The comparison 51 vs the linear term is heuristic, not a crossover certificate.
    old=(2*log(e)-H(R(2)/3)-2)/3
    print("crude 51 crossover estimate:",((51-old)/(R(2)/3-R("0.660081544367"))).str(10))


def interpolation_check():
    # One half of the external coordinates on a fixed output flag.
    # The second half just exchanges the roles. Test rational moments.
    from fractions import Fraction as Q
    V = list(combinations(range(6), 2))
    def central(nodes, x, k):
        poly = [Q(1)]
        for y in nodes:
            if y == x:
                continue
            nxt = [Q(0)]*(len(poly)+1)
            for j,c in enumerate(poly):
                nxt[j] -= y*c/(x-y)
                nxt[j+1] += c/(x-y)
            poly = nxt
        return poly[k]
    xs = list(range(1,len(V)+1))
    terms = []
    for a,x in zip(V,xs):
        ys = [17+i for i,b in enumerate(V) if not set(a)&set(b)]
        check(len(ys)==6)
        for y in ys:
            terms.append((x,y,central(xs,x,7)*central(ys,y,2)))
    for u,v in product(range(15),range(5)):
        value=sum(c*x**u*y**v for x,y,c in terms)
        check(value == ((u,v)==(7,2)))
    check(len(terms)==90)
    print("external interpolation: 90 completions, 75 moments exact, 24x24 balanced heads")


def pool_check():
    # Two same-colour history anchors, and an independent q=1 padding
    # pool on four points (inverse J/3-I). Test before/after tag reading.
    anchor = [frozenset(v) for v in [(0,1,2),(3,4,5)]]
    words3 = [frozenset(v) for v in combinations(range(8),3)]
    table = {}
    for a in (0,1):
        private = [v for v in words3 if not v & anchor[a] and v & anchor[1-a]]
        check(len(private)>=3)
        for i,v in enumerate(private[:3]):
            table[v] = (a,i)
    S=(0,1,3)
    aliases=0
    for a,t in product((0,1),range(4)):
        result=defaultdict(int)
        for v in table:
            if v & anchor[a]:
                continue
            guess,i=table[v]
            for p,pred in product(range(4),repeat=2):
                if p == t:    # true nonedge in the q=1 padding pool
                    continue
                weight=1-3*int(pred==p)  # three times the inverse
                for left,right in product(S,repeat=2):
                    ac=4*guess+pred+left
                    ce=4*a+t+max(S)-right
                    s=ac+ce-max(S)
                    if s%2 or ac-s//2 not in S or not 0<=s//2<8:
                        continue
                    if pred!=t:
                        aliases+=1
                    result[i,pred,left,right,s//2] += weight
        wanted={(i,t,s,s,4*a+t):3 for i,s in product(range(3),S)}
        check({k:v for k,v in result.items() if v}==wanted)
    check(aliases>0)
    print("history + inverse + AP: cancelled padding aliases",aliases)


def padded_tree():
    # Non-dyadic digit and unequal depths. h=5,p=1. Threshold 5.
    # X stops (5^3/2 > 2^5), Y continues (5^2 < 2^5).
    h, width=5, 32
    h2=h*h
    padded=((width+h2-1)//h2)*h2
    swap={(a,b,b,a):1 for a,b in product(range(h),repeat=2)}
    y={(a,b,a,b):-1 for a,b in product(range(h),repeat=2)}
    x=defaultdict(int,swap)
    for key,c in y.items():
        x[key]-=c
    net=defaultdict(int)
    def append(first,second=None):
        for front,c in first.items():
            for back,d in (second.items() if second else [((0,)*4,1)]):
                head=tuple(h*i+j for i,j in zip(front,back)) if second else front
                block=padded//(h2 if second else h)
                for a,b in product(range(block),repeat=2):
                    idx=tuple(w*block+t for w,t in zip(head,(a,b,b,a)))
                    if max(idx)<width:
                        net[idx]+=c*d
    append(x)
    append(y,x)
    append(y,y)
    check({k:v for k,v in net.items() if v}=={(a,b,b,a):1 for a,b in product(range(width),repeat=2)})
    print("adaptive padding: 32 -> 50 -> 32 exact")


if __name__=="__main__":
    interpolation_check()
    pool_check()
    padded_tree()
    for h,p in [(2,2),(3,2),(3,3),(4,2),(2,10)]:
        tensor_check(h,p)
    rows,lo,hi=root_tests()
    finite_rate(rows,lo,hi)
    print("PASS R63")
