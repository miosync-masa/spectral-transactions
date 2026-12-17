"""R61. Asymmetric crossing for the five-site recovery problem.
Run with python3 -B verify_asymmetric_crossing.py (standard library only).
All identities and the exponent certificate use integers or fractions.
The decimals printed at the end are informational.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb as C
from fractions import Fraction as F


def check(ok, msg="failed"):
    if not ok:
        raise ArithmeticError(msg)


def outer(u,v):
    return [[a*b for b in v] for a in u]


def rank(rows):
    rows=[list(map(F,x)) for x in rows]
    r=0
    for j in range(len(rows[0])):
        k=next((i for i in range(r,len(rows)) if rows[i][j]),None)
        if k is None:
            continue
        rows[r],rows[k]=rows[k],rows[r]
        for i in range(r+1,len(rows)):
            f=rows[i][j]/rows[r][j]
            if f:
                rows[i]=[x-f*y for x,y in zip(rows[i],rows[r])]
        r+=1
    return r


def unit(h,i):
    return [int(i==j) for j in range(h)]


def terms(h):
    # X: one vector on each of A and B, two columns on D and E.
    # The single Y term is indicated by None. Its coefficient is -1.
    for i in range(h):
        e=unit(h,i)
        v=[1 if i==j else -1 for j in range(h)]
        yield e,e,v
        for j in range(i+1,h):
            f=unit(h,j)
            yield [a+b for a,b in zip(e,f)],e,f
    yield None


def nonzero(v):
    return [(i,a) for i,a in enumerate(v) if a]


def polarization():
    # ABC notation uses order A B D E after fixing the flag at C.
    for h in range(2,13):
        total=Counter()
        X=list(terms(h))[:-1]
        check(len(X)==h*(h+1)//2)
        for v,p,q in X:
            U=outer(v,v)
            V=[[p[i]*q[j]+q[i]*p[j] for j in range(h)] for i in range(h)]
            check(rank(U)==1 and rank(V)==2)
            for (a,c),(b,d) in product(nonzero(v),repeat=2):
                for i,j in product(range(h),repeat=2):
                    total[a,b,i,j]+=c*d*V[i][j]
        for a,b in product(range(h),repeat=2):
            total[a,b,a,b]-=1
        check({k:v for k,v in total.items() if v}==
              {(a,b,b,a):1 for a,b in product(range(h),repeat=2)})
    print("crossing, full entries and individual X ranks h=2..12 PASS")


def subsets(S,k):
    return [frozenset(t) for t in combinations(sorted(S),k)]


def injection(words,g):
    # Saturating matching into containing g-subsets.
    lids=subsets(range(2*g),g)
    parent={}
    def add(w,seen):
        for z in lids:
            if w<=z and z not in seen:
                seen.add(z)
                if z not in parent or add(parent[z],seen):
                    parent[z]=w
                    return True
        return False
    for w in words:
        check(add(w,set()))
    return {w:k for k,w in parent.items()}


def build_pool():
    # Two identical 6-position pools, g=3, z=1.
    W=subsets(range(6),2)
    emb=injection(W,3)
    check(len(emb)==len(W) and all(w<=emb[w] for w in W))
    remaining=list(W)
    classes=[]
    while remaining:
        w=remaining.pop()
        v=next((a for a in remaining if not w&a),None)
        if v is not None:
            remaining.remove(v)
        classes.append([w,v] if v is not None else [w])
    color={w:i for i,cl in enumerate(classes) for w in cl}
    tab={}
    for a in W:
        j=color[a]
        private=[p for p in W if [b for b in classes[j] if not p&b]==[a]]
        check(len(private)>=4)
        for s,p in enumerate(private[:4]):
            check((p,j) not in tab)
            tab[p,j]=a,s
    return W,emb,color,tab


def history_layer():
    W,emb,color,tab=build_pool()
    N={a:[p for p in W if not a&p] for a in W}
    flags=[(a,c) for a in W for c in W if color[a]==color[c]]
    mask=frozenset(range(6))
    X={(mask-emb[a],emb[c]) for a,c in flags}
    Y={(emb[a],mask-emb[c]) for a,c in flags}
    check(len(X)==len(Y)==len(flags))
    # A,D see only p,c. B,E see only z,a. C compares the two colors.
    raw=wrong=0
    for H in (1,2,4):
        counts=Counter()
        for a,c in product(W,repeat=2):
            for p,z in product(N[a],N[c]):
                raw+=1
                l=tab.get((p,color[c]))
                r=tab.get((z,color[a]))
                if l is None or r is None or max(l[1],r[1])>=H:
                    continue
                if color[c]!=color[a]:
                    wrong+=1
                    continue
                check(l[0]==a and r[0]==c)
                counts[(a,c),l[1],r[1]]+=1
        check(counts=={(f,s,t):1 for f in flags for s,t in product(range(H),repeat=2)})
    check(wrong>0)
    print("local color layer, tested routes, wrong-color terms removed, flags",raw,wrong,len(flags))
    return W,flags,len(set(color.values()))


def tag_layer(W,flags,K):
    # n0=9 and ell=7 for r=3, so n=23,m=8.
    # 2*3+1 = 7 holes in this exterior. The two fixed positions are
    # present only in the output.
    n0,m0,r=9,1,3
    n=n0+12+2
    check(n==23 and 2*(m0+3+3+1)+7==n)
    L=2**(n+1)
    D=C(m0+r,r)
    holes=C(n0,7-2*r)
    width=L//max(D,holes*K*4)
    tagcount=(2**5)*len(W)
    S=(0,1,3,4)
    check(tagcount+max(S)<=width)
    # The residual test covers all possible common tags, independently
    # of deletion/hole choices. An accepted shifted position pair is unique.
    for tag in range(tagcount):
        accepted=[]
        for x,y in product(S,repeat=2):
            u=tag+x
            e=tag+max(S)-y
            read,parity=divmod(u+e-max(S),2)
            if not parity and 0<=read<tagcount and u-read in S:
                accepted.append((x,y,read))
        check(accepted==[(i,i,tag) for i in S])
    Z=frozenset(range(n0))
    Lhalf=frozenset(range(5))
    Rhalf=Z-Lhalf
    slots=Counter()
    pairs=0
    for p in subsets(Z,m0+r):
        for z in subsets(Z-p,m0+r):
            # Equality of the hole symbols accepted by D and E.
            joint={v for v in Z if v not in p}&{v for v in Z if v not in z}
            check(len(joint)==1)
            ap=p&Lhalf
            bz=z&Rhalf
            rp=ap|(Rhalf-bz-joint)
            rz=bz|(Lhalf-ap-joint)
            check(rp==p and rz==z)
            for l,d in product(subsets(rp,r),subsets(rz,r)):
                pairs+=1
                x=p-l
                y=z-d
                spare=sorted(Z-x-y)
                if l==frozenset(spare[:r]) and d==frozenset(spare[r:2*r]):
                    slots[x,y]+=1
    check(slots=={(x,y):1 for x in subsets(Z,1) for y in subsets(Z-x,1)})
    print("n=23 canonical exterior completion, tested slot pairs, full cell flags",pairs,len(slots)*len(flags))


def head_layer():
    # h=2, maximum depth two. The residual suffix of a short leaf is
    # supplied as an ordinary aligned pair of wire indices. All outputs
    # use the same ordered alphabet of size four.
    X=list(terms(2))
    for first in ("fixed","stop-X","stop-Y"):
        leaves=[]
        for u in X:
            if (first=="stop-X" and u is not None) or (first=="stop-Y" and u is None):
                leaves.append([u])
            else:
                leaves.extend([u,v] for v in X)
        total=Counter()
        for leaf in leaves:
            y=leaf.count(None)
            x=len(leaf)-y
            suffix=2**(2-len(leaf))
            for left,right in product(product(range(2),repeat=y),repeat=2):
                for bits in product(range(2),repeat=x):
                    # One common D/E port per X bit, two independent
                    # private-neighbor coordinates per Y digit.
                    k=l=0
                    rows=[(0,0,0,0,(-1)**y)]
                    for item in leaf:
                        if item is None:
                            add=[(left[k],right[k],left[k],right[k],1)]
                            k+=1
                        else:
                            v,p,q=item
                            if bits[l]:
                                p,q=q,p
                            l+=1
                            add=[(a,b,d,e,A*B*D*E) for (a,A),(b,B),(d,D),(e,E)
                                 in product(nonzero(v),nonzero(v),nonzero(p),nonzero(q))]
                        rows=[(2*a+i,2*b+j,2*d+u,2*e+v,r*t)
                              for a,b,d,e,r in rows for i,j,u,v,t in add]
                    for a,b,d,e,r in rows:
                        for i,j in product(range(suffix),repeat=2):
                            total[a*suffix+i,b*suffix+j,d*suffix+j,e*suffix+i]+=r
        check({k:v for k,v in total.items() if v}==
              {(a,b,b,a):1 for a,b in product(range(4),repeat=2)})
        print("head recovery",first,"leaves",len(leaves),"entries remaining",16)


def ceildiv(a,b):
    return -(-a//b)


def all_flags():
    # Small boundary case. n=12, m=4, g=2, z=1, r=2, m0=0.
    # The sole external completion is picked at C after decoding both tags.
    # Four orientations in a local template. Each of the four summands
    # gets an independent cover, discarded flags have zero coefficient at C.
    h=2
    alphabet=range(4)
    S=(0,1)
    G=frozenset(alphabet)
    halves={i:frozenset((i,(i+1)%4)) for i in G}
    # Singletons as color classes. Two private neighbors suffice.
    neighbors={i:sorted(G-{i})[:2] for i in G}
    def tag(p,anchor):
        return sum(1<<i for i in p if i<2)*4+anchor
    def read(u,e):
        x,r=divmod(u+e-1,2)
        return x if not r and u-x in S else None
    def act(p,c):
        return neighbors[c].index(p) if p in neighbors[c] else None
    # Record (projected region flag, all four residual indices, head indices).
    def template(term):
        obs=Counter()
        for p0 in subsets(G,2):
            z0=G-p0
            for a,c in product(G,repeat=2):
                for p,z in product(G-{a},G-{c}):
                    s=act(p,c)  # left lookup predicts c
                    t=act(z,a)  # right lookup predicts a
                    if s is None or t is None or (term is not None and (s or t)):
                        continue
                    for i,j,k,l in product(S,repeat=4):
                        # AC and BC use predicted tags. E and D reconstruct
                        # the exterior partner using their own word.
                        u=tag(p0,c)+i
                        v=tag(frozenset(x-2 for x in z0 if x>=2),a)+j
                        f=tag(frozenset(x-2 for x in G-p0 if x>=2),c)+1-k
                        e=tag(G-z0,a)+1-l
                        # CD also carries c and CE carries a.
                        if c!=a:
                            continue
                        tau,nu=read(u,e),read(v,f)
                        if tau is None or nu is None:
                            continue
                        guessed=frozenset(x for x in (0,1) if (tau//4)>>x&1)
                        guessed|=frozenset(x+2 for x in (0,1) if not ((nu//4)>>x&1))
                        if guessed!=frozenset((0,1)):
                            continue
                        check(tau%4==a and nu%4==c)
                        if term is None:
                            obs[c,i,j,k,l,s,t,s,t]-=1
                        else:
                            r,P,Q=term
                            for left,right in [(P,Q),(Q,P)]:
                                for (aa,A),(bb,B),(dd,D),(ee,E) in product(
                                        nonzero(r),nonzero(r),nonzero(left),nonzero(right)):
                                    obs[c,i,j,k,l,aa,bb,dd,ee]+=A*B*D*E
        # All the nonzero observable blocks of a single summand.
        out=defaultdict(Counter)
        for (c,i,j,k,l,aa,bb,dd,ee),v in obs.items():
            check(i==l and j==k)
            out[c][i,j,aa,bb,dd,ee]+=v
        return out

    world=frozenset(range(12))
    target=[(x,y) for x in subsets(world,4) for y in subsets(world-x,4)]
    check(len(target)==34650)
    def local(c):
        x=(G-halves[c])|{j+4 for j in halves[c]}
        return x,frozenset(range(8))-x
    blocks=defaultdict(Counter)
    counts=[]
    for term_id,term in enumerate(terms(h)):
        vals=template(term)
        check(len(vals)==4)
        assigned=set()
        cells=0
        # All in one orientation must give the same head coefficients.
        check(all(vals[c]==vals[0] for c in alphabet))
        for x,y in target[term_id:]+target[:term_id]:
            if (x,y) in assigned:
                continue
            origin=local((term_id+cells)%4)
            pi=dict(zip(sorted(origin[0])+sorted(origin[1])+[8,9,10,11],
                        sorted(x)+sorted(y)+sorted(world-x-y)))
            cells+=1
            for c in alphabet:
                w=tuple(frozenset(pi[i] for i in u) for u in local(c))
                if w not in assigned:
                    assigned.add(w)
                    blocks[w].update(vals[c])
        check(len(assigned)==len(target))
        counts.append(cells)
    want={(i,j,a,b,b,a):1 for i,j,a,b in product(S,repeat=4)}
    check(len(blocks)==len(target))
    for val in blocks.values():
        check({k:v for k,v in val.items() if v}==want)
    # The remaining disjoint intervals are translates of the same test.
    check((2**13)%(h*len(S))==0)
    print("n=12 all flags, independent cover sizes, entries per flag",len(blocks),counts,len(want))


def budgets():
    # Check the capacity inequalities for every stopping type for the
    # selected integer parameters, including x=0 and y=0 when present.
    count=0
    for B,ell in product((24,25,48,80,120,256),(20,35,64,127,256)):
        n=ell<<B
        if (n-ell)%2:
            n+=1
        m=(n-ell)//2
        j=B-8
        threshold=j*(ell-16)
        g=n//8
        for y in range(ceildiv(threshold,26)+1):
            x=max(0,ceildiv(threshold-26*y,38))
            stop=38*x+26*y
            if stop>=threshold+38:
                continue
            check(threshold<=stop<threshold+38)
            z=ceildiv(13*y+2,2*j)
            r=ceildiv(13*(x+y),j)+4
            f=r-2*z
            check(f>=0 and 2*r<ell and z<g)
            n0=n-4*g-2*f
            m0=m-2*g-f
            check(m0>0 and n0-2*m0==ell and 2*(m0+r)<n0)
            check(m0+r+2*(g-z)==m)
            degree=C(g+z,2*z)
            check(degree>=4*(1<<(13*y)))
            W=C(n0,ell-2*r)
            D=C(m0+r,r)
            slots=max(D,W*2*degree*(1<<x))
            # Uniform loose entropy estimate 2^O(ell+B).
            check(slots.bit_length()<=13*(x+y)+40*(ell+B))
            check(slots.bit_length()+3+n//2<n)
            count+=1
    print("integer allocation checks",count)


def certificate():
    h=2**13
    m=h*(h+1)//2
    # p=0.66009. Integer comparisons of positive numbers. q=118/125.
    num,den=66009,100000
    check((125*m)**den < (118**den << (38*num)))
    check((125*h)**den < (7**den << (26*num)))
    check(3*num<2*den)
    # Check exact adaptive tree cost independently for short horizons.
    data={}
    for T in range(-37,151):
        if T<=0:
            data[T]=1
        else:
            data[T]=m*data[T-38]+h*data[T-26]
    for T in range(1,151):
        bytype=0
        for x,y in product(range(8),repeat=2):
            value=38*x+26*y
            if value<T:
                continue
            if x and value-38<T:
                bytype+=C(x+y-1,y)*(m**x)*(h**y)
            if y and value-26<T:
                bytype+=C(x+y-1,x)*(m**x)*(h**y)
        check(bytype==data[T])
    lo,hi=0.65,2/3
    for _ in range(60):
        s=(lo+hi)/2
        if m*2**(-38*s)+h*2**(-26*s)>1:
            lo=s
        else:
            hi=s
    print("adaptive recurrence, integer certificate p=66009/100000 PASS")
    print("root (for information only)",round(hi,12))


if __name__=="__main__":
    polarization()
    tag_layer(*history_layer())
    head_layer()
    all_flags()
    budgets()
    certificate()
    print("PASS")
