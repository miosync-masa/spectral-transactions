"""R58. Exact verification, Python 3.10+ standard library. No assert statements."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, prod, gcd, lcm, log2
from random import Random


def check(ok):
    if not ok:
        raise ArithmeticError("check failed")


def sets(G, k):
    return [frozenset(c) for c in combinations(sorted(G), k)]


def rank(M):
    # Fraction-free row elimination, primitive integer rows.
    basis = {}
    for row in M:
        r = list(row)
        for i in range(len(r)):
            if not r[i]:
                continue
            if i not in basis:
                basis[i] = r
                break
            s = basis[i]
            r = [s[i]*x-r[i]*y for x,y in zip(r,s)]
            g = gcd(*r)
            if g > 1:
                r = [k//g for k in r]
    return len(basis)


def det(M):
    A = [list(map(Q,row)) for row in M]
    ans = 1
    for i in range(len(A)):
        k = next((j for j in range(i,len(A)) if A[j][i]),None)
        if k is None:
            return 0
        if i!=k:
            A[k],A[i]=A[i],A[k]
            ans=-ans
        ans*=A[i][i]
        for j in range(i+1,len(A)):
            v=A[j][i]/A[i][i]
            A[j]=[x-v*y for x,y in zip(A[j],A[i])]
    return ans


def r57():
    count=scalar=0
    for q,c in [(1,1),(2,1),(1,2),(2,2),(3,1),(3,2),(2,3)]:
        G=frozenset(range(1,2*q+c+1))
        P=sets(G,q)
        holes=sets(G,c)
        K,W=comb(q+c,c),len(holes)
        # Normalize the determinant with internal Vandermondes removed.
        M=[]
        for p in P:
            row=[]
            for h in holes:
                seq=sorted(p)+sorted(h)
                v=det([[x**j for x in seq] for j in range(q+c)])
                w=prod(y-x for x,y in combinations(seq,2))
                check(v==w and bool(v)==p.isdisjoint(h))
                row.append(prod(y-x for x in p for y in h))
                count+=1
            M.append(row)
        check(rank(M)==K)
        # Bijection: H -> split G-H, first q entries z and last q entries p.
        witnesses=[]
        for h in holes:
            z=frozenset(sorted(G-h)[:q])
            p=G-h-z
            witnesses.append((max(z),z,p))
        witnesses.sort(key=lambda t:(t[0],sorted(t[1])))
        for j,(_,z,p) in enumerate(witnesses):
            check(all(p.isdisjoint(y) for _,y,_ in witnesses[:j+1]))
        check(len(set(witnesses))==W)
        # No individual hole output required: scalar dual evaluation in K coordinates.
        # For every fixed neighbor set, cross-evaluation is diagonal and nonsingular.
        for z in P:
            Ns=sets(G-z,q)
            check(len(Ns)==K)
            for p,x in product(Ns,repeat=2):
                check(bool(M[P.index(p)][holes.index(G-z-x)])==(p==x))
                scalar+=1
        if q+c<=4:
            # D witness vectors consist of K exterior coordinates times W hole flags.
            indices=sets(range(q+c),q)
            def vec(p):
                return [int(det([[x**i for x in sorted(p)] for i in sorted(I)]))
                        for I in indices]
            left=sets(G-P[0],q)
            V=[vec(p) for p in left]
            # Direct check on the whole Kronecker basis, with triangular order.
            D=[[val*int(h==G-y-z) for h in holes for val in v]
               for _,z,y in witnesses for v in V]
            check(rank(D)==K*W)
        print("q,c,K^2,KW,W^2",q,c,K*K,K*W,W*W)
    print("exact determinant and scalar-selector tests",count,scalar)


def center_weights(nodes,h):
    # Direct extraction of [X^(h-1)] from the full Lagrange polynomials.
    w={}
    for x in nodes:
        coeff=[1]
        den=1
        for y in nodes:
            if x==y:
                continue
            den*=x-y
            coeff=[a-y*b for a,b in zip([0]+coeff,coeff+[0])]
        w[x]=Q(coeff[h-1],den)
    check(all(w.values()))
    check(all(sum(t**i*w[t] for t in nodes)==(i==h-1) for i in range(2*h-1)))
    return w


def rectangular():
    # One balanced test cell. X={7}, Y={8}, external x,y each a singleton.
    n,m=9,2
    L=2**(n+1)
    G=frozenset(range(7))
    V=sets(G,m)
    tag=lambda p: sum(1<<u for u in p if u<4)
    tag2=lambda z: sum(1<<(u-4) for u in z if u>=4)
    S0=(0,1,3,4)
    S1=(0,1,3,4,9,10,12,13)
    # Use shifts tau+s with an AP-free equalizer; old tag doubling not needed.
    for tags,S in [(16,S0),(8,S1)]:
        check(comb(7,3)*(tags+max(S))<=L)
        for tau,s,t in product(range(tags),S,S):
            u,e=tau+s,tau+max(S)-t
            cand=[(w,v) for w,v in product(range(tags),S)
                  if (u,e)==(w+v,w+max(S)-v)]
            check(cand==([(tau,s)] if s==t else []))
    A={p:2*i+1 for i,p in enumerate(V)}
    B={p:3*i+2 for i,p in enumerate(V)}
    edges=[(p,z) for p in V for z in sets(G-p,m)]
    # AC/BC tags used only after both inputs certify the same hole.
    for p,z in edges:
        holes=G-p-z
        check(tag(G-z-holes)==tag(p) and tag2(G-p-holes)==tag2(z))
        left={u for u in range(4) if tag(p)>>u&1}
        right={u for u in range(4,7) if tag2(z)>>(u-4)&1}
        check(left|(set(range(4,7))-holes-right)==p)
        check(right|(set(range(4))-holes-left)==z)
    # All p,z, both deletion slot choices; C reads the resulting flag.
    groups={}
    for p,z in edges:
        for i,j in product(range(2),repeat=2):
            x,y=sorted(p)[i],sorted(z)[j]
            groups.setdefault((x,y),[]).append((p,z))
    h,k=3,2
    check(len(groups)==42 and len(edges)==210)
    total=0
    errors=0
    byP={p:Counter() for p in V}
    byZ={z:Counter() for z in V}
    for index,((x,y),pairs) in enumerate(groups.items()):
        by_p={p:[z for a,z in pairs if a==p] for p,_ in pairs}
        check(len(by_p)==5 and all(len(zs)==4 for zs in by_p.values()))
        U=center_weights([A[p] for p in by_p],h)
        coeff={}
        for p,Z in by_p.items():
            Y=center_weights([B[z] for z in Z],k)
            for z in Z:
                coeff[p,z]=U[A[p]]*Y[B[z]]
        check(len(coeff)==20 and all(coeff.values()))
        M=[[A[p]**i*B[z]**j for p,z in pairs] for i,j in product(range(5),range(3))]
        check(rank(M)==15 and rank(M[:7]+M[8:])==14)
        # Contract all heads: A_i, B_j, D_s, E_t. No prefilter on equality.
        for i,j,s,t in product(range(h),range(k),range(k),range(h)):
            raw=[A[p]**i * B[z]**j * B[z]**(k-1-s) * A[p]**(h-1-t)
                 for p,z in pairs]
            check(all(raw) and sum(v*coeff[e] for v,e in zip(raw,pairs))==int(i==t and j==s))
            key=((x,i),(y,j),(x,y),s,t)
            for w,(p,z) in zip(raw,pairs):
                byP[p][key]+=w*coeff[p,z]
                byZ[z][key]+=w*coeff[p,z]
            total+=1
            errors+=int(i!=t or j!=s)
        if index==0:
            # A nonzero perturbation in a single p fiber. Its four z nodes
            # barycentric weights annihilate the degrees 0,1,2.
            p=next(iter(by_p))
            Z=by_p[p]
            w=[Q(1,prod(B[z]-B[v] for v in Z if v!=z)) for z in Z]
            check(all(w))
            for row in M:
                check(sum(row[pairs.index((p,z))]*v for z,v in zip(Z,w))==0)
            # Check every one of 2^20 supports, using the exact decoupling
            # implied by the nonsingular 5 by 5 outer Vandermonde.
            check(rank([[A[p]**i for p in by_p] for i in range(5)])==5)
            allowed=[]
            for zs in by_p.values():
                masks=[]
                for mask in range(16):
                    R=[[B[z]**j for i,z in enumerate(zs) if mask>>i&1] for j in range(3)]
                    good=rank(R)==rank([row+[int(j==1)] for j,row in enumerate(R)])
                    masks.append(good)
                allowed.append(masks)
            hist=Counter()
            for masks in product(range(16),repeat=5):
                if all(r[m] for r,m in zip(allowed,masks)):
                    hist[sum(m.bit_count() for m in masks)]+=1
            check(min(hist)==15 and sum(hist.values())==5**5)
            print("feasible support sets by size",dict(sorted(hist.items())))
    print("all flags, head checks, wrong heads cancelled, terms",len(groups),total,errors,total*20)
    print("available residual widths and total output widths",len(S0),len(S1),h*len(S0),k*len(S1))
    for tables,side in [(byP,(1,4)),(byZ,(0,3))]:
        stats=Counter()
        for table in tables.values():
            # Clear denominators before fraction-free rank computation.
            den=lcm(*(a.denominator for a in table.values()))
            U={key:int(den*a) for key,a in table.items() if a}
            pat={((aa[1],d),(e,bb[1])) for aa,bb,_,d,e in U}
            if side==(1,4):
                check(pat=={((i,j),(t,j)) for i,t,j in product(range(h),range(h),range(k))})
            else:
                check(len(pat)==(h*k)**2)
            stats[flatten(U,side),flatten(aligned(U),side),len(pat)]+=1
        print("cut, before/after head projection and mask cells per input",side,stats)


def flatten(T,side):
    rows={tuple(idx[i] for i in side) for idx in T}
    cols={tuple(idx[i] for i in range(5) if i not in side) for idx in T}
    rr={k:i for i,k in enumerate(rows)}
    cc={k:i for i,k in enumerate(cols)}
    Z=[[0]*len(cols) for _ in rows]
    for idx,v in T.items():
        Z[rr[tuple(idx[i] for i in side)]][cc[tuple(idx[i] for i in range(5) if i not in side)]]=v
    return rank(Z)


def aligned(T):
    return {k:v for k,v in T.items() if k[0][1]==k[4] and k[1][1]==k[3] and v}


def mask_check(T,side,L):
    # Labels both written in the order (A/E index,B/D index).
    def wires(k):
        a,b,_,d,e=k
        return ((a[1],d),(e,b[1])) if side==(0,3) else ((e,b[1]),(a[1],d))
    pairs=set(wires(k) for k,v in T.items() if v)
    labels=sorted(set(i for p in pairs for i in p))
    point={x:i+1 for i,x in enumerate(labels)}
    mask={}
    degree=0
    for x in labels:
        bad={y for a,y in pairs if a==x and x!=y}
        degree=max(degree,len(bad))
        for y in labels:
            mask[x,y]=prod(point[y]-point[z] for z in bad)
    r=rank([[mask[x,y] for y in labels] for x in labels])
    check(all(mask[x,y]==0 if x!=y else mask[x,y]!=0 for x,y in pairs))
    before=flatten(T,side)
    after=flatten(aligned(T),side)
    check(before<=L*L and r<=1+degree and after<=r*before)
    return after


def random_local():
    # Reduced physical line length L=2, n=3,m=1. The inequalities
    # being tested are dimension-free and hold for arbitrary L.
    N,L=3,2
    cols=list(range(L))
    X=list(range(N))
    E=list(permutations(X,2))
    rnd=Random(5801)
    checked=0
    for trial in range(32):
        def draw():
            return rnd.choice([0,0,1,-1])
        def site():
            return [[[[draw() for _ in X] for _ in cols] for _ in cols] for _ in X]
        A,B=site(),site()
        D,F=[[[[draw() for _ in cols] for _ in cols] for _ in X] for _ in range(2)]
        C={a:[draw() for _ in E] for a in product(cols,repeat=4)}
        T=Counter()
        byp=[Counter() for _ in X]
        byz=[Counter() for _ in X]
        for p,z in E:
            for u,v,f,e in product(cols,repeat=4):
                aa=[((x,i),a) for i in cols for x,a in enumerate(A[p][u][i]) if a]
                bb=[((y,j),b) for j in cols for y,b in enumerate(B[z][v][j]) if b]
                dd=[(d,r) for d,r in enumerate(D[p][f]) if r]
                ee=[(h,r) for h,r in enumerate(F[z][e]) if r]
                cc=[(g,r) for g,r in enumerate(C[u,v,f,e]) if r]
                for aa0,bb0,cc0,dd0,ee0 in product(aa,bb,cc,dd,ee):
                    k=tuple(i for i,r in (aa0,bb0,cc0,dd0,ee0))
                    w=prod(r for i,r in (aa0,bb0,cc0,dd0,ee0))
                    T[k]+=w
                    byp[p][k]+=w
                    byz[z][k]+=w
        def beta(U):
            dims=[[rank([U[x][l][i] for l in cols]) for i in cols] for x in X]
            return Q(sum(any(r[i] for r in dims) for i in cols)*max(map(max,dims)),L)
        lamA=Q(sum(mask_check(t,(1,4),L) for t in byp),N*L**2)
        lamB=Q(sum(mask_check(t,(0,3),L) for t in byz),N*L**2)
        a=Q(flatten(aligned(T),(0,1)),N*L**2)
        e=Q(flatten(aligned(T),(3,4)),L**2)
        check(a*a*e<=beta(A)*beta(B)*lamA*lamB)
        checked+=1
    print("signed local tensor products, fixed-input cuts",checked,checked*2*N)


def mask_examples():
    # A common two-coloring of wrong transitions costs rank two
    # even with arbitrarily many bad neighbors.
    for m in [2,4,8,16]:
        Z=[[int((i<m)==(j<m)) for i in range(2*m)] for j in range(2*m)]
        check(rank(Z)==2)
        # A fully supported off-diagonal pattern forces the identity.
        D=[[int(i==j) for i in range(2*m)] for j in range(2*m)]
        check(rank(D)==2*m)
    print("two-color and fully coupled masks",4)


def dilution():
    # Upper bound for the physical normalized lambdas, dropping the
    # AP loss and replacing H/G and min(D/W,W/D) by 1.
    for ell in (30,120,480,1920):
        n=ell**2
        r=ell//3
        m=(n-ell)//2
        D=comb(m,r)
        V=comb(ell,r)
        delta=comb(ell-r,r)
        W=comb(n-2*r,ell-2*r)
        Y=comb(m+ell-2*r,m-r)
        d0=comb(m+ell-2*r,m)
        check(Y*delta==d0*D)
        if ell<=120:
            check(comb(n-2*r,m)*d0==W*comb(2*m,m))
        # A finite sanity check. The iterated limit follows analytically.
        log_ratio=log2(V)+sum(log2((m+i)/(2*m+i)) for i in range(1,ell+1))
        print("ell, log2 lambda upper / ell",ell,round(log_ratio/ell,8))


if __name__=="__main__":
    r57()
    rectangular()
    random_local()
    mask_examples()
    dilution()
    print("PASS")
