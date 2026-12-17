"""Independent R59 audit and a two-history central contraction (R60).
Standard library, Python 3.11+. Run with python3 -B verify_history_coupling.py.
Combinatorial checks are exact. The last section is a Decimal cross-check.
"""
from collections import Counter, defaultdict
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import comb as C, prod


def check(cond, desc="verification failed"):
    if not cond:
        raise ValueError(desc)


def subs(S,r):
    return [frozenset(a) for a in combinations(sorted(S), r)]


def sparse_rank(entries):
    rows=defaultdict(dict)
    for (r,c),x in entries.items():
        if x:
            rows[r][c]=F(x)
    pivots={}
    for row in rows.values():
        while row:
            p=next(iter(row))
            if p not in pivots:
                f=row[p]
                pivots[p]={j:x/f for j,x in row.items()}
                break
            f=row[p]
            for j,x in pivots[p].items():
                row[j]=row.get(j,0)-f*x
                if not row[j]:
                    del row[j]
    return len(pivots)


def central(L):
    # Diagonal contribution at node x. Multiply polynomials, no linear solve.
    h=(len(L)-1)//2
    W={}
    for x in L:
        a=[1]
        for y in L:
            if x!=y:
                a=[v-y*w for v,w in zip([0]+a,a+[0])]
        W[x]=F(a[h]*x**h,prod(x-y for y in L if y!=x))
    check(sum(W.values())==1 and all(W.values()))
    return W


def projected():
    # Asymmetric test n=17,m=6. Exterior size 7. Two inverse pools 4 and 6.
    Z=frozenset(range(7))
    words=subs(Z,3)
    tx={p:2*k+1 for k,p in enumerate(words)}
    sz={p:7*k+4 for k,p in enumerate(words)}
    left,right=defaultdict(Counter),defaultdict(Counter)
    for x,y in product(subs(Z,1),repeat=2):
        if x==y:
            continue
        ps=[p for p in words if x<=p and not p&y]
        U=central([tx[p] for p in ps])
        for p in ps:
            zs=[z for z in words if y<=z and not p&z]
            V=central([sz[z] for z in zs])
            for z in zs:
                scalar=U[tx[p]]*V[sz[z]]
                left[p][y,(x,y)]+=scalar
                right[z][x,(x,y)]+=scalar
    S=(0,1,3,4)
    for (b,q),ext in [((4,1),left),((6,2),right)]:
        W=subs(set(range(b)),q)
        d=C(b-q,q)
        # After matching residuals the low digit is the arithmetic mean.
        # Test every wrong guess too, including those decoding as another flag.
        ranks=Counter()
        off=0
        for p in W:
            M=Counter()
            for a,guess,i in product(range(len(W)),range(len(W)),S):
                if p&W[a] or (a+guess)%2:
                    continue
                mid=(a+guess)//2
                if guess+i-mid not in S:
                    continue
                j=len(p&W[guess])
                val=F((-1)**j*C(b-2*q+j-1,j),C(q,j)*d)
                M[(a,i),(guess,mid,i)]+=val
                off+=int(guess!=a)
            check(sparse_rank(M)==d*len(S))
            for block in ext.values():
                check(len(block)==12 and all(block.values()))
                # Full Kronecker matrix on words, flags and one residual.
                A={((i,r),(j,c)):v*w for (i,j),v in M.items() for (r,c),w in block.items()}
                ranks[sparse_rank(A)*5*2*len(S)]+=1
        check(ranks=={d*4*10*16:len(W)*35} and off)
        print("R59 projected rank / frequency (independent factors)",dict(ranks), "wrong paths",off)


def pools():
    # 8 positions, q=2. Fourteen two-word classes of disjoint pairs.
    W=subs(set(range(8)),2)
    classes=[]
    for k in range(7):
        pairs=[frozenset((7,k))]+[frozenset(((k-i)%7,(k+i)%7)) for i in (1,2,3)]
        classes.extend([pairs[:2],pairs[2:]])
    color={x:i for i,cl in enumerate(classes) for x in cl}
    check(len(color)==28)
    lookup={}
    for a in W:
        g=color[a]
        xs=[p for p in W if [b for b in classes[g] if not b&p]==[a]]
        check(len(xs)==9)
        for num,p in enumerate(xs[:8]):
            check((p,g) not in lookup)
            lookup[p,g]=(a,*divmod(num,4))
    return W,color,lookup


def gamma_test():
    # G_i has 8 sites. n0=69, m0=30, r=4; n=85, ell=9.
    W,color,T=pools()
    R,h,K=2,4,14
    heads=R*h*h
    hole=C(69,1)
    deletion=C(34,4)
    check(hole*K*heads<=deletion)
    F0=(2**86)//deletion
    check(2**35*28<F0//2)
    # CD symbol (class,u,s,j), CE symbol (class,v,i,t).
    # C does not know any of the history words other than these symbols.
    def sign(u,v):
        return 1-2*(u*v%2)
    center={}
    for g,u,s,j,v in product(range(K),range(R),range(h),range(h),range(R)):
        center[(g,u,s,j),(g,v,s,j)]=sign(u,v)
    check(sparse_rank(center)==448)
    # Fix the two output ports j,i, leaving a scalar kernel on histories.
    for j,i in product(range(h),repeat=2):
        M={((u,s),(v,t)):w for ((g,u,s,j0),(g2,v,i0,t)),w in center.items()
           if g==0 and j0==j and i0==i}
        check(sparse_rank(M)==R)
    # Exact raw contraction after local word selections, without postselecting
    # matching guesses. Other factors of the full branch are tested separately.
    amp=Counter()
    raw=wrong=active=paths=0
    neigh={a:[p for p in W if not p&a] for a in W}
    for a,c in product(W,repeat=2):
        for p,z in product(neigh[a],neigh[c]):
            raw+=1
            A=T.get((p,color[c]))
            B=T.get((z,color[a]))
            if A is None or B is None:
                continue
            ah,u,s=A
            ch,v,t=B
            if color[c]!=color[a]:
                # Every entry between different classes vanishes.
                wrong+=1
            else:
                check(ah==a and ch==c)
                active+=1
            for i,j in product(range(h),repeat=2):
                coeff=center.get(((color[c],u,s,j),(color[a],v,i,t)),0)
                if not coeff:
                    continue
                for w in range(R):
                    paths+=1
                    amp[(ah,c),(a,ch),u,s,t,j,w,i]+=coeff*sign(w,v)
    expected={(ac,ac,u,s,t,t,u,s):R for ac in product(W,repeat=2)
              if color[ac[0]]==color[ac[1]]
              for u,s,t in product(range(R),range(h),range(h))}
    check({k:v for k,v in amp.items() if v}==expected)
    check(raw==28**2*15**2 and active==56*64 and wrong>0)
    check(len(amp)==2*len(expected))
    print("Gamma raw, wrong colors reaching C, active, signed terms",raw,wrong,active,paths)
    print("Gamma good and cancelled entries",len(expected),len(amp)-len(expected),
          "CD slots",hole*K*heads,"AC slots",deletion,
          "relative flag-times-head count",F(56*heads,28**2))

def crossings():
    # Target T has AD and AB ranks q^2. Split it into the symmetric
    # output and the negative AD-pairing. Test the failed sum-of-min rule.
    q=3
    T,X,Y=Counter(),Counter(),Counter()
    for a,b,d,e in product(range(q),repeat=4):
        T[a,b,d,e]=int(a==e and b==d)
        Y[a,b,d,e]=-int(a==d and b==e)
        X[a,b,d,e]=T[a,b,d,e]-Y[a,b,d,e]
    def cuts(Z):
        return (sparse_rank({((a,d),(b,e)):w for (a,b,d,e),w in Z.items()}),
                sparse_rank({((a,b),(d,e)):w for (a,b,d,e),w in Z.items()}))
    check((cuts(T),cuts(X),cuts(Y))==((9,9),(9,6),(1,9)))
    check(min(cuts(X))+min(cuts(Y))<9)
    print("crossing cuts AD and DE, T X Y",cuts(T),cuts(X),cuts(Y))


def rank_tradeoff():
    # A fixed outer flag. V=G=1 here. Two subregions of four points;
    # the two central leg dimensions are U and Z, not necessarily equal.
    from random import Random
    rnd=Random(6027)
    labels=list(product(range(4),repeat=2))
    edges=[(p,a,c,z) for p,a,c,z in product(range(4),repeat=4) if p!=a and z!=c]
    trials=0
    for U,Z in ((1,1),(2,1),(1,2),(2,2)):
        for hide in (False,True):
            for dirty in (False,True):
                # Each of A,B,D,E sends one signed basis output per local input.
                # A may guess any a but must emit c; B similarly emits a.
                L=4
                def leg(qdim,restricted=False):
                    return {(w,i):(rnd.randrange(1 if restricted else L),rnd.choice((-1,1)))
                            for w,i in product(labels,range(qdim))}
                A,B=leg(U,hide),leg(U,hide)
                LD,LE=leg(Z),leg(Z)
                guesses=[{(w,i):rnd.randrange(4) for w,i in product(labels,range(U))}
                         for _ in range(2)]
                center={idx:(rnd.choice(labels),rnd.choice((-1,1)))
                        for idx in product(range(U),range(U),range(Z),range(Z))}
                vals=Counter()
                for p,a,c,z in edges:
                    for (i,j,f,e),(label,sign) in center.items():
                        ax,sa=A[(p,c),i]
                        by,sb=B[(a,z),j]
                        dj,sd=LD[(p,c),f]
                        ei,se=LE[(a,z),e]
                        x=(guesses[0][(p,c),i] if dirty else i,c)
                        y=(a,guesses[1][(a,z),j] if dirty else j)
                        vals[x,y,label if dirty else (i%4,j%4),ax,by,dj,ei]+=sa*sb*sd*se*sign
                # The global rank bounds before masking concern the original tensor.
                X={((x,i),(y,l,j,d,e)):v for (x,y,l,i,j,d,e),v in vals.items()}
                Y={((y,j),(x,l,i,d,e)):v for (x,y,l,i,j,d,e),v in vals.items()}
                check(max(sparse_rank(X),sparse_rank(Y))<=16*U)
                # Use the row-polynomial filter bound from actual mismatches.
                def mask_bound(side):
                    forbidden=defaultdict(set)
                    for (x,y,l,i,j,d,e),v in vals.items():
                        a=(x,y)[side]
                        if v and a!=l:
                            forbidden[a].add(l)
                    return 1+max(map(len,forbidden.values()),default=0)
                ma,mb=mask_bound(0),mask_bound(1)
                totals=[0,0,0]
                nu=F(1)
                for label in labels:
                    loc={(i,j,d,e):v for (x,y,l,i,j,d,e),v in vals.items()
                         if v and x==y==l==label}
                    ar=sparse_rank({(i,(j,d,e)):v for (i,j,d,e),v in loc.items()})
                    br=sparse_rank({(j,(i,d,e)):v for (i,j,d,e),v in loc.items()})
                    r=sparse_rank({((i,d),(j,e)):v for (i,j,d,e),v in loc.items()})
                    check(r<=U*Z)
                    if ar*br:
                        nu=max(nu,F(r,ar*br))
                    totals=[x+y for x,y in zip(totals,[ar,br,r])]
                check(totals[0]<=16*U*ma and totals[1]<=16*U*mb)
                check(totals[2]**3<=16**3*U**4*Z**2*nu*ma*mb)
                trials+=1
    print("local rank and mask inequalities, random exact trials",trials)


def counts():
    # Exact finite inequalities. Each test uses 2**b in place of P.
    tests=0
    for b,m0,ell in product((0,4,8,14),range(1,10),range(3,21)):
        n0=2*m0+ell
        m=m0+b//2
        n=n0+b
        all_flags=C(n,ell)*C(2*m,m)
        ext=C(n0,ell)*C(2*m0,m0)
        for r in range(1,(ell+1)//2):
            V=C(ell,r)
            G=V*C(ell-r,r)
            W=C(n0,ell-2*r)
            slots=C(m0+r,r)
            center=C(2*m0+2*r,m0+r)
            check(ext*G==slots**2*W*center)
            flags=ext*(2**b)
            old=F(all_flags*max(slots,W)**2,flags*G)
            base=F(all_flags*slots*W,flags*G)
            check(old>=base)
            # k^3 after combining AD capacity and the A/B bound.
            cubed=F(all_flags**3*slots**4*W**2,flags**3*G**2*V**2)
            check(cubed==F(all_flags**3,(2**b)**3*ext*center**2*V**2))
            check(cubed*V**2*2**(4*r)*(2*m+1)**3>=C(n,ell)**2)
            check(base**2*G*2**(2*r)*(2*m+1)**2>=C(n,ell))
            tests+=1
    print("finite bound checks",tests)


def rates():
    # Independent root via entropy chain: 3w = J(g,t)+t H(2 rho).
    # Log-volume = v log v - k log k - (v-k) log(v-k).
    # Lambda is evaluated directly from the counts on each type.
    with localcontext() as ctx:
        ctx.prec=190
        one=D(1)
        two=D(2)
        ln2=two.ln()
        def L(x):
            return (x*x.ln())/ln2 if x else D(0)
        def J(v,k):
            return L(v)-L(k)-L(v-k)
        def H(k):
            return J(one,k)
        c=(2/ln2-H(two/3)-2)/3
        print("B rho linear next log2(lambda)/(ntB) old_linear_c")
        for B in (12,24,48,96,192,384):
            t=two**(-B)
            delta=one/B**2
            g=one-delta
            a=(g-t)/2
            lo,hi=D("0.30"),D("0.40")
            Jgt=J(g,t)
            for _ in range(160):
                x=(lo+hi)/2
                if 3*J(g,t*(1-2*x))>Jgt+t*H(2*x):
                    lo=x
                else:
                    hi=x
            rho=(lo+hi)/2
            s=t*rho
            w=J(g,t-2*s)
            f=J(a+s,s)
            check(abs(w-f)<t*D("1e-43"))
            pool=2*J(delta/2,delta/4-s/2)
            degree=J(delta/4+s/2,delta/4-s/2)
            no=J(g,a+s)
            Y=J(g-a-s,a)
            v=J(t,s)
            G=v+J(t-s,s)
            U=H(t)+1-t-pool-J(g,a)-J(g-a,a)+2*max(f,w)-G
            lam=pool+no+degree+Y+G-2*max(f,w)-H((1-t)/2)
            check(abs(lam-(degree+pool+g-t+2*s-H((1-t)/2)+v-abs(w-f)))<t*D("1e-42"))
            lin=U/t-2*D(B)/3
            print(B,*(round(y,10) for y in (rho,lin,(lin-c)*B,lam/(t*B),c+two/3)))
        check(abs((lin-c)*B+D(4)/27)<D(".003"))


if __name__=="__main__":
    projected()
    gamma_test()
    crossings()
    rank_tradeoff()
    counts()
    rates()
    print("PASS")
