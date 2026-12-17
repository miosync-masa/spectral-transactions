"""Exact R58 audit and R59 position recovery. Python 3.11+, standard library only.
Run with python3 -B verify_padding_columns.py or add -O. Only the last
section uses high-precision numerical analysis instead of exact arithmetic.
"""
from fractions import Fraction as F
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb as C, prod, lcm
from functools import lru_cache
from decimal import Decimal as R, localcontext


def check(ok):
    if not ok:
        raise ArithmeticError("verification failed")


def subs(G,k):
    return [frozenset(t) for t in combinations(sorted(G),k)]


def mul(A,B):
    return [[sum(x*y for x,y in zip(row,col) if x and y) for col in zip(*B)] for row in A]


def rank(A):
    base={}
    for row in A:
        a=list(map(F,row))
        for i in range(len(a)):
            if not a[i]:
                continue
            if i not in base:
                base[i]=[v/a[i] for v in a]
                break
            c=a[i]
            a=[x-c*y for x,y in zip(a,base[i])]
    return len(base)


def kneser(b,q):
    # Normalize the inverse by d. K times the returned matrix is d I.
    G=frozenset(range(b))
    words=subs(G,q)
    u=b-2*q
    check(u>0)
    D=C(b-q,q)
    h=[F((-1)**j*C(u+j-1,j),C(q,j)) for j in range(q+1)]
    M=[[int(p.isdisjoint(z)) for z in words] for p in words]
    Q=[[h[len(p&z)] for z in words] for p in words]
    check(mul(Q,M)==[[D*int(i==j) for j in range(len(words))] for i in range(len(words))])
    # Construct the padding assignment by a saturating matching.
    larger=subs(G,b//2)
    match={}
    def extend(i,seen):
        for j,w in enumerate(larger):
            if j in seen or not words[i]<=w:
                continue
            seen.add(j)
            if j not in match or extend(match[j],seen):
                match[j]=i
                return True
        return False
    for i in range(len(words)):
        check(extend(i,set()))
    pad={words[i]:larger[j] for j,i in match.items()}
    check(len(pad)==len(set(pad.values()))==len(words))
    return words,M,Q,pad


def positions():
    for b,q in [(4,1),(6,1),(6,2),(8,2),(8,3)]:
        kneser(b,q)
    checks=0
    for q in range(1,19):
        for r in range(1,12):
            u=2*r
            h=[F((-1)**j*C(u+j-1,j),C(q,j)*C(q+u,q)) for j in range(q+1)]
            for k in range(q+1):
                check(sum(C(k,j)*C(q+u-k,q-j)*h[j] for j in range(k+1))==(k==0))
                checks+=1
    print("Kneser exact square tests 5, overlap classes",checks)
    # One four-site pool, including wrong tags and false residual labels.
    W,M,Q,pad=kneser(4,1)
    S=(0,1,3,4)
    good=off=0
    for actual in range(4):
        total=Counter()
        for source in range(4):
            if not M[source][actual]:
                continue
            for guess,i,j in product(range(4),S,S):
                u,e=guess+i,actual+max(S)-j
                # Common tag code at C. This table cannot use 'actual'.
                if (u+e-max(S))%2:
                    continue
                label=(u+e-max(S))//2
                if not 0<=label<4 or u-label not in S:
                    continue
                v=Q[guess][source]
                check(v!=0)
                total[guess,i,j,label]+=v
                if actual!=guess:
                    off+=1
                else:
                    good+=1
        check({k:v for k,v in total.items() if v}=={(actual,s,s,actual):3 for s in S})
    check(off>0)
    print("raw correct and false terms surviving local tag readout",good,off)
    # Check the entire 5-bit exterior prefix including carry/borrow.
    # A second run retains the erased input label in an endpoint vector.
    # Test an explicit nonzero off-diagonal in that run.
    spill=badrows=0
    for prefix,actual in product(range(32),range(4)):
        total=Counter()
        for source in range(4):
            if not M[source][actual]:
                continue
            for guess,i,j in product(range(4),S,S):
                u=4*prefix+guess+i
                e=4*prefix+actual+max(S)-j
                label,rem=divmod(u+e-max(S),2)
                if rem or not 0<=label<128 or u-label not in S:
                    continue
                total[guess,i,j,label]+=Q[guess][source]
                spill+=int(label//4!=prefix)
                badrows+=int(actual!=guess and Q[guess][source]!=0)
        check({k:v for k,v in total.items() if v}==
              {(actual,i,i,4*prefix+actual):3 for i in S})
    check(spill>0 and badrows>0)
    print("cross-prefix terms cancelled, false terms if source retained",spill,badrows)
    # For a fixed guessed label, zero on the other 3 labels determines
    # the coefficient vector up to scale. Its generator has full support.
    for guess in range(4):
        check(rank([M[z] for z in range(4) if z!=guess])==3)
        check(all(Q[guess]))
    # Fixed source. A row per actual neighboring label and common index.
    # The larger tag in the full construction also has a fixed exterior prefix.
    for p in range(4):
        T=Counter()
        for z,t,i,j in product(range(4),range(4),S,S):
            if not M[p][z] or i!=j:
                continue
            u,e=t+i,z+max(S)-j
            if (u+e-max(S))%2:
                continue
            label=(u+e-max(S))//2
            if 0<=label<4 and u-label in S:
                T[(z,j),(t,i,label)]+=Q[t][p]
        rows={r for r,c in T}
        cols={c for r,c in T}
        check(rank([[T[r,c] for c in cols] for r in rows])==12)
    # Complete product of the two inverse blocks on every disjoint input pair.
    out=Counter()
    for p,z,x,y in product(range(4),repeat=4):
        if not M[p][z]:
            continue
        for r,s in product(range(4),repeat=2):
            if M[s][r]:
                out[z,s,x,y]+=Q[x][p]*Q[y][r]
    check({k:v for k,v in out.items() if v}=={(z,s,z,s):9 for z,s in product(range(4),repeat=2)})
    print("double pool label matrix, raw terms, retained diagonal",144*16,16)


@lru_cache(None)
def weights(nodes,h):
    # Solve transposed Vandermonde by exact elimination. An independent
    # implementation from the elementary-symmetric formula of R58.
    n=len(nodes)
    A=[[F(x**k) for x in nodes]+[F(int(k==h-1))] for k in range(n)]
    for i in range(n):
        row=A[i]
        check(row[i]!=0)
        row=[x/row[i] for x in row]
        A[i]=row
        for j in range(n):
            if j!=i and A[j][i]:
                c=A[j][i]
                A[j]=[x-c*y for x,y in zip(A[j],row)]
    w=[r[-1] for r in A]
    check(all(w))
    return dict(zip(nodes,w))


def outside(n0,m0,r,full):
    T=frozenset(range(n0))
    P=subs(T,m0+r)
    X=subs(T,m0)
    tx={v:3*i+1 for i,v in enumerate(P)}
    sy={v:5*i+2 for i,v in enumerate(P)}
    ell=n0-2*m0
    V,Dlt=C(ell,r),C(ell-r,r)
    a,b=(V+1)//2,(Dlt+1)//2
    flags=nonzero=0
    Ause=defaultdict(set)
    Buse=defaultdict(set)
    for x in X:
        for y in subs(T-x,m0):
            flags+=1
            holes=T-x-y
            ps=[x|g for g in subs(holes,r)]
            us=weights(tuple(tx[p] for p in ps),a)
            pairs=[]
            diag=Counter()
            for p in ps:
                Ause[p].add(y)
                zs=[y|g for g in subs(holes-p,r)]
                vs=weights(tuple(sy[z] for z in zs),b)
                for z in zs:
                    check(not p&z)
                    c=us[tx[p]]*vs[sy[z]]
                    pairs.append((tx[p],sy[z],c))
                    diag[z]+=c*tx[p]**(a-1)*sy[z]**(b-1)
            for z,v in diag.items():
                check(v!=0)
                nonzero+=1
                Buse[z].add(x)
            check(len(pairs)==V*Dlt)
            # Rescale the entire matrix at once; validate all head offsets.
            den=lcm(*(v.denominator for t,s,v in pairs))
            rows=[(t,s,int(c*den)) for t,s,c in pairs]
            for i,j in product(range(2*a-1),range(2*b-1)):
                check(sum(t**i*s**j*w for t,s,w in rows)==den*(i==a-1 and j==b-1))
            if full and flags==1:
                M=[[t**i*s**j for t,s,_ in rows] for i,j in product(range(2*a-1),range(2*b-1))]
                check(rank(M)==(2*a-1)*(2*b-1))
                del M[len(M)//2]
                check(rank(M)==(2*a-1)*(2*b-1)-1)
    Y=C(n0-m0-r,m0)
    for z in P:
        check(len(Ause[z])==len(Buse[z])==Y)
    print("exterior n,m,r, flags, checked nonzero grouped coefficients",n0,m0,r,flags,nonzero)
    return flags


def full_cell():
    # Independent R58 check, n=9,m=2,r=1; then R59 n=17,m=6,r=2.
    check(outside(7,1,1,True)==42)
    check(outside(9,2,2,True)==756)
    n,m,r=17,6,2
    labels=4*4
    P=labels*C(9,4)
    card=labels*756
    G=10*3
    inputs=P*C(5,4)
    check(card*G==inputs*C(4,2)**2)
    check(inputs==labels*C(9,1)*C(8,4))
    S=(0,1,3,4)
    check(C(9,1)*(4*2**5+max(S))<=2**(n+1))
    # The tag is an outer half-word prefix followed by a guessed pool index.
    # Check all exterior edges with their unique agreed hole.
    T=frozenset(range(9))
    count=0
    for p in subs(T,4):
        for z in subs(T-p,4):
            for hole in T-p-z:
                check(T-z-{hole}==p and T-p-{hole}==z)
                L,R=p&set(range(5)),z&set(range(5,9))
                check(L|(set(range(5,9))-R-{hole})==p)
                check(R|(set(range(5))-L-{hole})==z)
                count+=1
    check(count==630)
    # Wrong tags from two unequal last bits of the label can also decode
    # to a different exterior prefix. Their pre-code sum is exactly zero.
    print("n=17 pool input edges, effective labels x edges, flags",inputs*9,inputs,card)
    print("both projected ranks per fixed input, residual 4x4",3*10*5*2*4*4)


def masks():
    # Independent test of the R58 minrank diagnostic using all off-diagonal
    # patterns on four indices. For each pattern, two-dimensional blocks
    # test the row-polynomial filter and the rank cost of extraction.
    labels=range(4)
    off=[(i,j) for i in labels for j in labels if i!=j]
    for subset in range(1<<len(off)):
        bad={p for k,p in enumerate(off) if (subset>>k)&1}
        out=[{j for a,j in bad if a==i} for i in labels]
        K=[[prod(j-t for t in out[i]) for j in labels] for i in labels]
        check(all(K[r][r]!=0 for r in labels))
        check(all(K[i][j]==0 for i,j in bad))
        check(rank(K)<=1+max(map(len,out)))
        if subset%31==0:
            W=[[int(i//2==j//2 or (i//2,j//2) in bad)*(1+i+j*i) for j in range(8)]
               for i in range(8)]
            V=[[W[i][j]*K[i//2][j//2] for j in range(8)] for i in range(8)]
            check(rank(V)==rank([[W[i][j]*int(i//2==j//2) for j in range(8)] for i in range(8)]))
            check(rank(V)<=rank(W)*rank(K))
    print("checked all directed four-label masks",1<<len(off))


def finite_counts():
    # Check combinatorial identities independently of entropy approximations.
    count=0
    for l1,l2 in [(2,2),(3,4),(4,4),(4,5)]:
        for r1,r2 in product(range(1,l1),range(1,l2)):
            r=r1+r2
            for m0 in [1,2,4,7]:
                for ell in [2*r+1,2*r+2,3*r,3*r+1]:
                    b=2*(l1+l2)
                    n0=2*m0+ell
                    n,m=n0+b,m0+l1+l2
                    N,d=C(n,m),C(n-m,m)
                    P=C(2*l1,l1-r1)*C(2*l2,l2-r2)
                    W=C(n0,ell-2*r)
                    D=C(m0+r,r)
                    V,Delta=C(ell,r),C(ell-r,r)
                    Y=C(m0+ell-r,m0)
                    nout=C(n0,m0+r)
                    dout=C(m0+ell-r,m0+r)
                    out=P*C(n0,m0)*C(m0+ell,m0)
                    effective=P*nout*dout
                    check(out*V*Delta==effective*D**2)
                    check(Y*Delta==dout*D)
                    check(effective==P*W*C(2*(m0+r),m0+r))
                    check(P*C(2*(m0+r),m0+r)<=N)
                    check(N*d==C(n,ell)*C(2*m,m) and out<=N*d)
                    # Sum of ranks per output flag, relaxing P to 2**b.
                    width=max(D,W)
                    bound=F(N*d*width**2,out*V*Delta)
                    check(bound==F(N*d,effective)*max(F(W,D),1)**2)
                    check(bound>=F(N*d*width**2,2**b*(out//P)*V*Delta))
                    count+=1
    print("finite counts",count)


def rates():
    # Solve f=w in the limiting entropy equations, n->infinity FIRST.
    # Column lambda is for each of two equally sized pools. Use delta=B^-2.
    with localcontext() as ctx:
        ctx.prec=205
        ln2=R(2).ln()
        def log(x):
            return x.ln()/ln2
        def vol(x,y):
            return -y*log(y/x)-(x-y)*log(1-y/x)
        c50=(2/ln2-vol(R(1),R(2)/3))/3
        c59=c50-R(2)/3
        print("C50,C59",round(c50,14),round(c59,14))
        print("B   r/ell    (U-2tB/3)/t   next coeff    log2(lambda)/(ntB)")
        for B in (12,24,48,96,192,384):
            t=R(2)**(-B)
            delta=1/R(B)**2
            base=1-delta
            a=(base-t)/2
            H=vol(R(1),t)
            s=R(1)/3
            for _ in range(13):
                r=s*t
                u=t-2*r
                f=vol(a+r,r)
                w=vol(base,u)
                der=log((a+r)/r)+2*log((base-u)/u)
                s-=(f-w)/(t*der)
            r=s*t
            u=t-2*r
            f=vol(a+r,r)
            w=vol(base,u)
            check(abs((f-w)/t)<R("1e-68"))
            pool=vol(delta,delta/2-r)
            G=vol(t,r)+vol(t-r,r)
            omega=pool+vol(base,a)+vol(base-a,a)
            cost=H+1-t-omega+2*max(f,w)-G
            lower=H+1-t-pool-w-(base-u)
            check(abs((cost-lower)/t)<R("1e-66"))
            check(abs((2*f+w-vol(base,t)-vol(t,2*r))/t)<R("1e-66"))
            # Optimize the relaxed lower bound at g=1 and compare at
            # other g, plus points on either side of the balance root.
            def relaxed(g,ratio):
                rp=t*ratio
                wp=vol(g,t-2*rp)
                fp=vol((g-t)/2+rp,rp)
                return H-wp-2*rp+2*max(R(0),wp-fp)
            def root(g):
                x=R(1)/3
                for _ in range(15):
                    rp=x*t
                    up=t-2*rp
                    fp=vol((g-up)/2,rp)
                    wp=vol(g,up)
                    slope=log((g-up)/(2*rp))+2*log((g-up)/up)
                    x-=(fp-wp)/(t*slope)
                check(abs((fp-wp)/t)<R("1e-65"))
                return x
            prev=relaxed(R(1),root(R(1)))
            check(cost>=prev)
            for g in (base,R("0.5"),R(4)*t):
                x=root(g)
                cur=relaxed(g,x)
                check(cur>prev and cur<relaxed(g,x/2) and cur<relaxed(g,(x+R("0.5"))/2))
                prev=cur
            norm=vol(R(1),(1-t)/2)
            di=vol(delta/4+r/2,r)
            # Direct count and its simplified expression.
            lam=pool+vol(base,a+r)+di+vol(base-a-r,a)+G-2*max(f,w)-norm
            check(abs((lam-(di+pool+base-u-norm+vol(t,r)-abs(f-w)))/t)<R("1e-66"))
            oldlam=1-t-norm+vol(t,r)
            if B>=48:
                check(oldlam<0 and lam>0)
            residual=cost/t-2*R(B)/3
            print(B, *(round(x,10) for x in (s,residual,(residual-c59)*B,lam/(B*t))))
        check(abs((residual-c59)*B+R(4)/27)<R("0.01"))


if __name__=="__main__":
    positions()
    full_cell()
    masks()
    finite_counts()
    rates()
    print("PASS")
