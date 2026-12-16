"""SGTT foundation audit. Python 3.10+, python-flint==0.9.0.
Run python3 -B audit_liu_rectangles.py (also works with -O).
No external files, network or random seed. Failures raise AssertionError.
Tests polynomial certificates, actual finite tensors and combinatorial counts.
This is not an oracle for general spectral prices.
Sources: Liu hexagonmath.org/pdf/2611.00994v2 p.3, OpenAI Euclidean geometry
Thm 1.1/6.1, AvdBZ arXiv:2610.30054 Props 3.2,3.5. Notes R12,R18-R20.
"""
from collections import Counter
from itertools import combinations, product
from math import comb
from flint import arb as R, ctx, fmpz_mat, nmod_mat
ctx.prec = 192


def check(test, *where):
    if not test:
        raise AssertionError(where)


def sign(seq):
    return (-1)**sum(a > b for j, b in enumerate(seq) for a in seq[:j])


def part(sites, b, signed=True):
    # A tuple of local subsets, stored as bit masks. Sign computed by
    # concatenating sorted lists in party order, directly from the definition.
    for owners in product(sites, repeat=b):
        key = tuple(sum(1 << i for i in range(b) if owners[i] == x) for x in sites)
        seq = [i for x in sites for i in range(b) if owners[i] == x]
        yield key, sign(seq) if signed else 1


def flattenings():
    # Each cut is tested as a sparse matrix, grouped by the union of the row
    # subsets. Every block is nonempty. Interleaved signed cuts can have
    # rank greater than one in odd characteristic.
    tests = 0
    extra = 0
    for r in range(2, 6):
        sites = tuple(range(r))
        for b in range(6):
            for signed in (False, True):
                t = dict(part(sites, b, signed))
                check(len(t) == r**b, r, b)
                for mask in range(1, 1 << (r-1)):
                    blocks = {}
                    for v, a in t.items():
                        row = tuple(x for j,x in enumerate(v) if mask >> j & 1)
                        col = tuple(x for j,x in enumerate(v) if not (mask >> j & 1))
                        blocks.setdefault(sum(row), {})[row,col] = a
                    check(len(blocks) == 2**b, r,b,mask)
                    ranks=[0,0,0]
                    for block in blocks.values():
                        rows,cols={i for i,j in block},{j for i,j in block}
                        check(len(block)==len(rows)*len(cols))
                        a=[[block[i,j] for j in cols] for i in rows]
                        ranks[0]+=fmpz_mat(a).rank()
                        ranks[1]+=nmod_mat(a,2).rank()
                        ranks[2]+=nmod_mat(a,3).rank()
                    check(min(ranks)>=2**b and ranks[1]==2**b, r,b,mask)
                    if not signed or mask & (mask+1)==0:
                        check(max(ranks)==2**b,r,b,mask)
                    if (r,b,mask,signed)==(4,2,5,True):
                        print("Interleaved signed cut 13|24 at b=2 (Q,F2,F3):", ranks)
                    extra+=int(max(ranks)>2**b)
                    tests += 1
    print("Two-site placements, ranks >= 2^b:",tests,"strict in Q or F3:",extra)


def mm(a,b):
    return [[sum(x*y for x,y in zip(r,c)) for c in zip(*b)] for r in a]


def kron(a,b):
    return [[x*y for x in row for y in line] for row in a for line in b]


def plus(a,b):
    return [[x+y for x,y in zip(r,c)] for r,c in zip(a,b)]


def times(a,k):
    return [[x*k for x in row] for row in a]


def glue():
    I, N, L = [[1,0],[0,1]], [[0,1],[0,0]], [[0,0],[1,0]]
    D = [[-1,0],[0,1]]
    Q = kron(N,L)
    count = 0
    for r in range(2,8):
        # Produce slice matrices from the actual W tensor, flip the y bit.
        slices = {}
        for v,a in part(tuple(range(r)),1):
            slices.setdefault(v[2:],[[0,0],[0,0]])[v[0]][1-v[1]]=a
        for s,M in slices.items():
            check(M==(N if any(s) else I))
            for z in (0,1):
                T = kron(M,N if z else I)
                coeff = {z:T,z-1:plus(mm(Q,T),times(mm(T,Q),-1)),
                         z-2:times(mm(mm(Q,T),Q),-1)}
                check(all(not any(map(any,c)) for k,c in coeff.items() if k<0))
                check(coeff[0]==(kron(mm(N,M),D) if z else kron(M,I)))
                count+=1
    for m in (2,4,8,16,32):
        keep = set()
        for a,i,j in product(range(m),repeat=3):
            k = i+j
            exponent = i*i + a*a+2*a*j-2*a*k
            check(exponent==(i-a)**2)
            if exponent == 0:
                keep.add((i,a,k-j,j))
        check(keep=={(a,a,a,j) for a,j in product(range(m),repeat=2)})
    print("Unsigned glue slices and label correction:",count,"slices, 5 dimensions")


def wedge_merge(A,B,b):
    # Map the two slots at each common site to g and g+u*h. At A-only
    # (B-only) sites map to -u*h (+u*h). Extract coefficient u^b.
    U = tuple(sorted(set(A)|set(B)))
    C = tuple(sorted(set(A)&set(B)))
    got = Counter()
    for a,sa in part(A,b):
        for d,sd in part(B,b):
            parity = sum(x.bit_count()*y.bit_count() for i,x in zip(A,a)
                         for j,y in zip(B,d) if i>j)
            coef = sa*sd*(-1)**parity
            terms = [((),(),coef)]
            for site in U:
                x = a[A.index(site)] if site in A else 0
                y = d[B.index(site)] if site in B else 0
                if site not in C:
                    terms=[(g,h+(x|y,),v*(-1)**x.bit_count()) for g,h,v in terms]
                    continue
                results=[]
                for mask in range(1<<b):
                    if (mask & ~y) or (mask & x):
                        continue
                    seq=([i for i in range(b) if x>>i&1]+
                         [i if mask>>i&1 else b+i for i in range(b) if y>>i&1])
                    results += [(g+(x|mask,),h+(y^mask,),v*sign(seq)) for g,h,v in terms]
                terms=results
            for g,h,v in terms:
                degree=sum(j.bit_count() for j in h)
                if degree>b:
                    continue
                undo=sum(x.bit_count()*y.bit_count() for i,x in zip(C,g)
                         for j,y in zip(U,h) if i>j)
                got[degree,g,h]+=v*(-1)**undo
    want={(b,g,h):a*d for g,a in part(C,b) for h,d in part(U,b)}
    check({k:v for k,v in got.items() if v}==want,A,B,b)
    return len(want)


def exterior():
    total=cases=0
    for r in range(1,5):
        for roles in product((1,2,3),repeat=r):
            if 3 not in roles:
                continue
            A=tuple(i for i,j in enumerate(roles) if j&1)
            B=tuple(i for i,j in enumerate(roles) if j&2)
            for b in (1,2):
                total+=wedge_merge(A,B,b)
                cases+=1
    for b in (3,4):
        total+=wedge_merge((0,1),(1,2),b)
        cases+=1
    print("Signed union/intersection degeneration:",cases,"cases,",total,"output terms")
    checks=0
    for r in (2,3,4):
        for b,c in ((1,1),(2,1),(2,2),(3,2)):
            direct=dict(part(tuple(range(r)),b+c))
            for a,u in part(tuple(range(r)),b):
                for d,v in part(tuple(range(r)),c):
                    odd=sum((a[i].bit_count()&1)*(d[j].bit_count()&1)
                            for i in range(r) for j in range(i))
                    check(direct[tuple(x|(y<<b) for x,y in zip(a,d))]==u*v*(-1)**odd)
                    checks+=1
    print("Signed product parity checks:", checks)


def choose(n,m):
    return [sum(1<<i for i in s) for s in combinations(range(n),m)]


def rectangles():
    cases=hits=0
    for n in range(2,11,2):
        halves=choose(n,n//2)
        for m in range(n//2+1):
            words=choose(n,m)
            allpairs={(x,y) for x in words for y in words if not x&y}
            check(len(allpairs)==comb(n,m)*comb(n-m,m))
            for j in range(m+1):
                D=comb(n//2,j)*comb(n//2,m-j)
                k=comb(m,j)**2*comb(n-2*m,n//2-m)
                count=Counter()
                for half in halves:
                    X=[x for x in words if (x&half).bit_count()==j]
                    Y=[y for y in words if (y&half).bit_count()==m-j]
                    check(len(X)==len(Y)==D)
                    for x in X:
                        for y in Y:
                            if not x&y:
                                count[x,y]+=1
                check(set(count)==allpairs and set(count.values())=={k},n,m,j)
                hits+=sum(count.values())
                cases+=1
    print("Rectangle cases and incidences:",cases,hits)


ln2=R(2).log()
def lg(x):
    return R(x).log()/ln2


def H(x):
    return -x*lg(x)-(1-x)*lg(1-x)


def constants():
    C=lg(12)/3
    for dd,tt,lo,hi in [('0.009','0.0866','1.1931344','1.193134431'),
                         ('0.004','0.06','1.1565647','1.156564743')]:
        d,t=R(dd),R(tt)
        u,v=d*(1-t),(1-d)*(1-t)
        val=(1-t)*(1-H(d))+2*(H(u)+H(v))/3
        slope=H(d)-1-2*(d*lg((1-u)/u)+(1-d)*lg((1-v)/v))/3
        check(R(lo)<val<R(hi) and slope>0)
        check(C-val>R('0.0018055') if dd=='0.009' else val<5*lg((1+R(5).sqrt())/2)/3)
        print("R12",dd,val,"derivative",slope)
    g=(1-H(R('.4567')))/3
    J=R('.03')**2/(3*ln2)
    check(g>R('.0018055') and J>R('.0004328'))
    print("R12 mask, Jensen",g,J)
    x=R('.0199')
    U=H(x)+1-2*x+2*(1-x)*H(x/(1-x))/3
    check(U<R('1.1946092')<C)
    print("R12 U",U)
    for k in (25,26,40):
        d=R(1)/k
        A=lg(3)-1-H(d)
        K=-lg(4*d*(1-d))/2
        B=(R(1)/2-d)*lg((1-d)/d)
        if k==40:
            y=R(".194")
            low=lg(1+(-y).exp()/2)
            high=H(d)+(K+B/400)*y
            check(low-high>R('.0019167'))
            print("R19",low,high,low-high)
            continue
        limit=A*A/(64*ln2*K*K)
        W=1+R("1.01").sqrt()
        gamma=R(".01")/W**2
        c=(1-gamma)/(4*ln2)
        X=K+B*gamma
        bound=c*(2*A/(X+(X*X+4*c*A*gamma).sqrt()))**2/W**4
        if k==25:
            check(limit>R('.0014494') and R('.00141996')<bound<R('.00142'))
        else:
            check(bound>R('.00142'))
        print("R18",k,limit,bound)
    for k in (4,8,16,32):
        h=R(2)**(-k)
        a=h*h/(1+(1+h*h).sqrt())
        r=a/8
        D=((1-r)**2+(1+r)**2*h*h).sqrt()
        E=(1+h*h).sqrt()+a/2-2*r-D
        check(E/a-r>R('.34'))
    print("R20 scalar example checked at four scales (not spectral tensors)")


if __name__=="__main__":
    flattenings()
    glue()
    exterior()
    rectangles()
    constants()
    print("PASS")
