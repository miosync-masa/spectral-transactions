"""Independent reconstruction of S223 controlled restrictions and constants.

python3 -O spectral_transactions/audit_s223_extraction.py
Standard library only. Exact coefficient comparison, no spectral value oracle.
Each input copy has A,C-controlled index i; B sees a word and round only.
A round is a separate 3-way direct summand; folding rounds is local.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, combinations
from math import isqrt
from functools import lru_cache
from random import Random

def check(cond):
    if not cond:
        raise ArithmeticError("audit failed")

# Columns are in the order 000,011,102,110. Negative entries at C mean
# the symbol 2 in the original tensor. No cancellation is used.
letters=((0,0,0),(0,1,1),(1,0,-1),(1,1,0))
@lru_cache(None)
def levels(n):
    out=defaultdict(list)
    for w in product(range(4),repeat=n):
        sig=tuple(w.count(i) for i in range(4))
        out[sig].append(tuple(zip(*(letters[i] for i in w))))
    return out

def legset(t,j):
    return {v[j] for v in t}

def transforms(n,split):
    if not split:
        for flips in product((0,1),repeat=n):
            def g(j,x,flips=flips):
                if j==2:
                    return tuple(-v if m else v for v,m in zip(x,flips))
                return tuple(v^m for v,m in zip(x,flips))
            yield g
    else:
        for subset in combinations(range(n),split):
            idx=subset+tuple(i for i in range(n) if i not in subset)
            yield lambda j,x,idx=idx: tuple(x[i] for i in idx)

rng=Random(20261214)
stats=Counter()
def replay(n,split,Y,T,tag,divisor):
    # This simulates actual basis tensors in Y, not just the count identities.
    A,B,C=(legset(T,j) for j in range(3))
    by=legset(Y,1)
    maps=list(transforms(n,split))
    slots=max(1,len(by)//(divisor*len(B)))
    check(slots>=1)
    # M is the EPR dimension, chosen before sampling.
    wanted={(i,b) for i in range(slots) for b in B}
    expected=Counter(((i,a),(i,b),(i,c)) for i in range(slots) for a,b,c in T)
    result=Counter()
    rounds=0
    while wanted:
        rounds+=1
        check(rounds<=64)
        scheme=rng.choices(maps,k=slots)
        candidates=defaultdict(list)
        for i,g in enumerate(scheme):
            for b in by:
                target=g(1,b)
                if target in B:
                    candidates[b].append((i,target))
        # B map is one fixed function, independent of actual A,C labels.
        decoder={b:L[0] for b,L in candidates.items() if len(L)==1 and L[0] in wanted}
        stats['collisions']+=sum(len(L)>1 for L in candidates.values())
        for i,g in enumerate(scheme):
            for a,b,c in Y:
                if b not in decoder:
                    continue
                aa,cc=g(0,a),g(2,c)
                if aa in A and cc in C:
                    result[((i,aa),decoder[b],(i,cc))]+=1
        wanted.difference_update(decoder.values())
    check(result==expected)
    stats[tag]+=1
    stats['nontrivial '+tag]+=slots>1
    stats['rounds']=max(stats['rounds'],rounds)
    stats['output coefficients']+=len(result)

def restriction_suite(divisor):
    for n in range(1,6):
        allterms=sum(levels(n).values(),[])
        for T in levels(n).values():
            replay(n,0,allterms,T,'A',divisor)
    for n in range(2,6):
        for split in range(1,n):
            for v,V in levels(split).items():
                for w,W in levels(n-split).items():
                    Y=levels(n)[tuple(i+j for i,j in zip(v,w))]
                    T=[tuple(a+b for a,b in zip(z,u)) for z in V for u in W]
                    replay(n,split,Y,T,'B',divisor)
    # Test the actual full direct sum on a larger balanced vs S pair.
    v,w=(2,2,2,0),(1,2,2,1)
    V,W=levels(6)[v],levels(6)[w]
    # Construct the single mixed type without allocating 4^12 words.
    def words(sig,prefix=()):
        if not sum(sig):
            yield tuple(zip(*prefix))
        for i,x in enumerate(sig):
            if x:
                yield from words(sig[:i]+(x-1,)+sig[i+1:],prefix+(letters[i],))
    Y=list(words(tuple(i+j for i,j in zip(v,w))))
    replay(12,6,Y,[tuple(a+b for a,b in zip(z,u)) for z in V for u in W],'B',divisor)
    # Exercise several slots at length 12 with a larger weight difference.
    v,w=(4,1,1,0),(1,2,2,1)
    V,W=levels(6)[v],levels(6)[w]
    Y=list(words(tuple(i+j for i,j in zip(v,w))))
    replay(12,6,Y,[tuple(a+b for a,b in zip(z,u)) for z in V for u in W],'B',divisor)

def negative_tests():
    # With b=1 at n=3 the word 100 matches masks 000 and 110. Keeping
    # only the first owner at B is unsafe. The second AC label survives!
    b=(1,0,0)
    i,j=0,6
    ops=list(transforms(3,0))
    Y=sum(levels(3).values(),[])
    T=levels(3)[(2,1,0,0)]
    A,B,C=(legset(T,z) for z in range(3))
    check(ops[i](1,b) in B and ops[j](1,b) in B)
    check(any(x==b and ops[j](0,a) in A and ops[j](2,c) in C for a,x,c in Y))
    # Fixing just k and |A| need not force |B| in P^n.
    check({sum(b) for a,b,c in Y if sum(a)==1 and c.count(0)==2}=={0,2})
    print("negative controls: first-owner collision, C zero count alone: detected")

# Rational endpoints for log2 by reducing to [1,2) and summing the
# positive atanh series. This is independent of Arb and mpmath.
@lru_cache(None)
def ln12(x):
    check(1<=x<=2)
    z=(x-1)/(x+1)
    terms=32
    y=2*sum(z**(2*i+1)/(2*i+1) for i in range(terms))
    return y,y+2*z**(2*terms+1)/((2*terms+1)*(1-z*z))

@lru_cache(None)
def l(x):
    x=F(x)
    k=x.numerator.bit_length()-x.denominator.bit_length()
    if x< F(2)**k:
        k-=1
    a,b=ln12(x/(F(2)**k))
    u,v=ln12(F(2))
    return (k+a/v,k+b/u)

def h(x,j):
    return -x*l(x)[1-j]-(1-x)*l(1-x)[1-j]

def cert():
    c=l(12)[0]/3
    den=10**24
    root=lambda n:F(isqrt(n*den**2),den)
    s=5*l((1+root(5))/2)[0]/3
    for t,d,lo in [(F('0.06'),F('.004'),s),(F('.0866'),F('.009'),c)]:
        u,w=d*(1-t),(1-d)*(1-t)
        up=(1-t)*(1-h(d,0))+2*(h(u,1)+h(w,1))/3
        # Concavity plus positive lower derivative at t bounds all smaller t.
        der=h(d,0)-1-2*(d*l((1-u)/u)[1]+(1-d)*l((1-w)/w)[1])/3
        check(der>0 and up<lo)
        print("t, certified lower margin",t,float(lo-up))
    # Backup proof independent of the two-wire rectangle argument. Split
    # by the zero locations in C. Each part is a diagonal tensor.
    r=F('.03')
    backup=min(c-h(r,1)-1+r,(1-h((1-r)/2,1))/3)
    v=F('.025')
    check(backup>F('.0002164') and h(v,1)+1-v<s)
    j0=(2*h((2-v)/4,0)-1-h((1-v)/2,1))/3
    check(j0>F('.000075'))
    print("no-rectangle gap, Jensen lower",float(backup),float(j0))
    gap=min(c-up,(1-h((1-t)/2,1))/3)
    check(gap>F('.0018055'))
    # Direct Jensen difference at q=0.47, increasing with |q-1/2|.
    gain=(2*h(F('.485'),0)-h(F('.47'),1)-1)/3
    check(gain>F('.0004328'))
    # Lmid upper via t in [(sqrt(697)-23)/12, ...], h increasing below 1/2.
    t0=(root(697)-23)/12
    t1=t0+F(1,12*den)
    q=(1-t0)/2+F(1,12)
    check(t1<F(1,2) and q<F(1,2))
    lm=(2*h(q,1)+h(t1,1)+1-t0)/3
    e=2*lm-s-c-gain
    check(e<F('.01880202'))
    print("gap lower, Jensen lower, E upper",float(gap),float(gain),float(e))
    z=F('.0199')
    check(h(z,1)+1-2*z+2*(1-z)*h(z/(1-z),1)/3<c)
    check((1-z)>4*z and (1-2*z)**2>z*(1-z))

if __name__=="__main__":
    cert()
    negative_tests()
    for divisor in [1,2]:
        stats.clear()
        rng.seed(20261214)
        restriction_suite(divisor)
        print('slot divisor',divisor,dict(stats))
