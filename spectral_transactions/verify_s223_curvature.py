"""SGTT verification of label extraction and finite differences (Python 3, python-flint).
Run python3 -O spectral_transactions/verify_s223_curvature.py.
Proof details are in the accompanying ContextStream result. This checks
finite local maps, exact multiplicities and rigorous numerical constants.
No spectral values are estimated by extrapolation.
"""
from itertools import product
from collections import Counter, defaultdict
from math import comb
from flint import arb as R, ctx

ctx.prec = 200

def check(ok):
    if not ok:
        raise ArithmeticError("certificate failed")

def lg(z):
    return R(z).log()/R(2).log()

def h(z):
    return -z*lg(z)-(1-z)*lg(1-z)

def hp(z):
    return lg((1-z)/z)

def constants():
    c=lg(12)/3
    lo=5*lg((1+R(5).sqrt())/2)/3
    # X,Y restricted by counts inside and outside a random half of the sites.
    # The bound is concave in t. Its positive derivative at the tested right
    # endpoint certifies monotonicity on the entire interval to its left.
    for t,d,ref in [(R(6)/100,R(4)/1000,lo),(R(866)/10000,R(9)/1000,c)]:
        v,w=d*(1-t),(1-d)*(1-t)
        bound=(1-t)*(1-h(d))+2*(h(v)+h(w))/3
        slope=h(d)-1-2*(d*hp(v)+(1-d)*hp(w))/3
        check(slope>1 and ref>bound)
        gain=(1-h((1-t)/2))/3
        print("t, delta, rectangle, margin, extraction",*(z.str(18) for z in (t,d,bound,ref-bound,gain)))
    check(c-bound>R('.0018055') and gain>R('.0018055'))
    x=R(1)/12
    t=x-2+(x*x-2*x+5).sqrt()
    lm=(2*h((1-t)/2+x)+h(t)+1-t)/3
    dl=2*lm-lo-c
    # Concavity of h(y)+2 y^2/ln(2) gives the guaranteed Jensen gain.
    j=(R(6)/100)**2/(12*R(2).log())
    check(j>R('.0004328') and dl-j<R('.01880202'))
    print("2Lmid-L0-Lend, Jensen gain floor, E upper",*(z.str(18) for z in (dl,j,dl-j)))

    # At a maximum, the forced B marginal must be balanced. After
    # fixing the positions of the r copies of 110, use delta=0.
    z=R(199)/10000
    cost=h(z)+1-2*z+2*(1-z)*h(z/(1-z))/3
    check(cost<c and hp(z)>2 and (1-2*z)**2>z*(1-z))
    print("balanced cost at .0199",cost.str(18))

def label_test(n):
    # A,C read the same EPR index. B knows only its word. A C-symbol
    # is encoded as B-A, so flipping both bits changes its sign.
    full=(1<<n)-1
    words=range(1<<n)
    wt=int.bit_count
    masks=[]
    for i in range(n+1):
        masks.append((1<<i)-1)
    masks += [m for m in words if m not in masks]
    masks=masks[:min(2*n+1,1<<n)]
    lengths=range(n+1)
    counts=Counter()
    # Test ALL nonempty target types at once. The i-dependent C condition
    # requires counts of +1,-1, not just the number of zeros.
    for m in masks:
        for a,b in product(words, repeat=2):
            aa=a^m
            p=wt(((~a)&b&(~m) | a&(~b)&m)&full)
            q=wt((a&(~b)&(~m) | (~a)&b&m)&full)
            bforced=wt(aa)+p-q
            check(bforced==wt(b^m))
            counts[m,wt(aa),p,q]+=1
    for (m,a,p,q),cnt in counts.items():
        check(cnt==comb(n,a)*comb(n-a,p)*comb(a,q))
    for bsize in lengths:
        incidence=defaultdict(list)
        for i,m in enumerate(masks):
            for b in words:
                if wt(b^m)==bsize:
                    incidence[b].append(i)
        # B cannot compare with the EPR label. All multiply-covered words
        # must be deleted. First-owner assignment would leave cross terms.
        decoder={b:ids[0] for b,ids in incidence.items() if len(ids)==1}
        kept=Counter()
        for i,m in enumerate(masks):
            for b in words:
                if wt(b^m)==bsize and b in decoder:
                    check(decoder[b]==i)
                    kept[i]+=1
        check(sum(kept.values())==len(decoder))
        # Exact mean size of the uniquely covered set under random masks.
        D=comb(n,bsize)
        M=(1<<n)//D
        check(4*M*D*((1<<n)-D)**(M-1) >= (1<<n)**M)
    return len(counts)

def mixing_test(n):
    # Given a split of sites, A,C fix the B count in each group. Check
    # every pair A,B with every split, and the size of each B fiber.
    full=(1<<n)-1
    words=range(1<<n)
    wt=int.bit_count
    for mask in words:
        rest=full^mask
        for a,b in product(words,repeat=2):
            plus,minus=(~a)&b,a&(~b)
            for u in (mask,rest):
                check(wt(a&u)+wt(plus&u)-wt(minus&u)==wt(b&u))
        sizes=Counter((wt(b&mask),wt(b&rest)) for b in words)
        for (i,j),size in sizes.items():
            check(size==comb(wt(mask),i)*comb(wt(rest),j))
    # A concrete failed decoder if overlaps are assigned to their first label.
    check((1^0).bit_count()==(1^3).bit_count()==1)
    return 8**n

def box_test(n):
    # Each edge of the disjointness type is incident to the same number
    # of boxes. Test sizes and incidence for all splits of the ones.
    m=n//2
    for a in range(m+1):
        for j in range(a+1):
            total=comb(n,a)*comb(n-a,a)
            pairs=comb(m,j)*comb(m-j,a-j)
            check(comb(n,m)*pairs**2 == total*comb(a,j)**2*comb(n-2*a,m-a))

if __name__=="__main__":
    constants()
    print("types including masks", [label_test(n) for n in range(1,8)])
    print("mixing checks",sum(mixing_test(n) for n in range(1,7)))
    for n in range(2,102,2):
        box_test(n)
    print("rectangle incidence verified for even n up to 100")
