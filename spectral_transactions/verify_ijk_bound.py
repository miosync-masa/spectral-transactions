"""Certificate for the six-party overhead bound. Run with python-flint."""
from itertools import combinations, product
from math import comb
from random import Random

from flint import arb, ctx


def check(condition, note):
    if not condition:
        raise ArithmeticError(note)


def lg(v):
    return v.log() / arb(2).log()


def entropy(v):
    return -v*lg(v) - (1-v)*lg(1-v)


def certificate():
    ctx.prec = 192
    # B_r is convex in w for fixed r. The concave function of j/n
    # lies below its tangent on the entire closed interval [0,r].
    r = arb(9)/25
    nodes = [(0,105733), (36,125618), (38,127741), (39,128827),
             (40,129930), (50,141733), (100,214822)]
    check(2-entropy(r) < arb(nodes[0][1])/100000, 'w=0')
    for (wi, bi), ti in zip(nodes[1:], [222875,216121,212830,209595,180000,83446]):
        w, t = arb(wi)/100, arb(ti)/1000000
        v = (r-t)/(1-t)
        value = 2*(1-entropy(r))+entropy(t) + 2*w*(1-t)*entropy(v)
        slope = lg((1-t)/t) + 2*w*lg(v)
        for u in [arb(0),r]:
            check(value + (u-t)*slope < arb(bi)/100000, (wi,u))
    for i, qi in enumerate([1000,6131,9025,9210,11280,16444]):
        q = arb(qi)/100000
        h = entropy(q)+1-q
        c = h-entropy((1-q)/2)
        I = h-2*c
        check(0 < c < arb(1)/2 and 0 < I < 1 and 1 < h < 2, qi)
        for wi,bi in nodes[i:i+2]:
            w, B = arb(wi)/100, arb(bi)/100000
            upper = (2-h)*B+2*c*(1-w)-1
            check(upper < arb(272)/1000, (qi,wi,upper))
            print('q*10^5, w*100, bound:', qi, wi, upper.str(15))


def covering_check(n, k):
    """Construct disjoint pieces inside translates and rebuild every entry."""
    N = 1 << n
    layer = [x for x in range(N) if x.bit_count()==k]
    piece = {}
    gaps = set(range(N))
    while gaps:
        a = max(range(N), key=lambda a:sum((a^x) in gaps for x in layer))
        before = len(gaps)
        for y in layer:
            if (a^y) in gaps:
                piece[a^y] = a
                gaps.remove(a^y)
        check((before-len(gaps))*N >= before*len(layer), (n,k,a))
    for x,z in product(range(N),repeat=2):
        a,b = piece[x],piece[z]
        row,col = x^a,z^b
        sign = (-1)**((row&b).bit_count()+(col&a).bit_count()+(a&b).bit_count())
        coefficient = sum((-2)**u.bit_count() for u in range(1<<n)
                          if u & (row&col) == u)
        check(sign*coefficient == (-1)**(x&z).bit_count(), (n,k,x,z))
    for j in range(k+1):
        mask = (1<<j)-1
        check(sum(x&mask==mask for x in layer)==comb(n-j,k-j), (n,k,j))
    print('cover: n, k, pieces', n,k,len(set(piece.values())))


def finite_checks(n):
    N = 2**n
    wt = int.bit_count
    # Prefix flips balance every label for even n. Translation changes
    # a Walsh entry only by row and column factors and one common sign.
    shift = [next((1<<j)-1 for j in range(n+1)
                  if wt(x^((1<<j)-1))==n//2) for x in range(N)]
    for x,z in product(range(N),repeat=2):
        a,b = shift[x],shift[z]
        check((wt((x^a)&(z^b))+wt(x&b)+wt(z&a)+wt(a&b)-wt(x&z))%2==0, (x,z))
    for j in range(n//2+1):
        mask = (1<<j)-1
        size = sum(wt(x)==n//2 and x&mask==mask for x in range(N))
        check(size==comb(n-j,n//2-j), (n,j))
    # Enumerate a regular disjointness type. Check that each surviving
    # endpoint recovers the entire edge from its own label and remote bin.
    m = n//2-1
    labels = [sum(1<<i for i in S) for S in combinations(range(n),m)]
    adj = {x:[y for y in labels if x&y==0] for x in labels}
    D = comb(n-m,m)
    check(all(len(row)==D for row in adj.values()), n)
    rng = Random(n)
    for _ in range(100):
        f,g = [{x:rng.randrange(4*D) for x in labels} for _ in range(2)]
        left,right = {},{}
        for x,row in adj.items():
            for y in row:
                left.setdefault((x,g[y]),[]).append(y)
                right.setdefault((y,f[x]),[]).append(x)
        keep = [(x,y) for x,row in adj.items() for y in row
                if left[x,g[y]]==[y] and right[y,f[x]]==[x]]
        if 2*len(keep)>=len(labels)*D:
            break
    check(2*len(keep)>=len(labels)*D, n)
    print('n, kept, edges:', n, len(keep), len(labels)*D)


if __name__ == '__main__':
    certificate()
    for args in [(5,2),(6,2),(7,3),(8,3)]:
        covering_check(*args)
    for n in (4,6,8,10):
        finite_checks(n)
