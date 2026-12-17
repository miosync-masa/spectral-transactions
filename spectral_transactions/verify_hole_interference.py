"""R57. Standalone integer/rational checks. Run under Python 3.10+.
The physical ports and the inverse word bases are contracted in separate stages.
All claims except the final numerical ratios use exact arithmetic.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, prod, log2, log, log1p
from random import Random


def require(x):
    if not x:
        raise ArithmeticError("verification failed")


def sets(G, k):
    return [frozenset(s) for s in combinations(sorted(G), k)]


def mm(A, B):
    cols = list(zip(*B))
    return [[sum(x*y for x,y in zip(r,c) if x and y) for c in cols] for r in A]


def inverse(A):
    n = len(A)
    require(all(len(r)==n for r in A))
    I = [[int(i==j) for j in range(n)] for i in range(n)]
    M = [[Q(x) for x in (r+e)] for r,e in zip(A,I)]
    for i in range(n):
        k = next(k for k in range(i,n) if M[k][i])
        M[i], M[k] = M[k], M[i]
        s = M[i][i]
        M[i] = [x/s for x in M[i]]
        for j in range(n):
            if j!=i and M[j][i]:
                s = M[j][i]
                M[j] = [x-s*y for x,y in zip(M[j],M[i])]
    R = [r[n:] for r in M]
    require(mm(A,R)==I and mm(R,A)==I)
    return R


def rank(A):
    if not A:
        return 0
    M = [list(map(Q,r)) for r in A]
    k = 0
    for i in range(len(A[0])):
        j = next((j for j in range(k,len(A)) if M[j][i]),None)
        if j is None:
            continue
        M[j],M[k]=M[k],M[j]
        for j in range(k+1,len(A)):
            if M[j][i]:
                r = M[j][i]/M[k][i]
                M[j] = [x-r*y for x,y in zip(M[j],M[k])]
        k += 1
    return k


@lru_cache(None)
def alt(X, R):
    # Vandermonde subdeterminant, rows ordered by increasing exponent.
    return sum((-1)**sum(u>v for u,v in combinations(P,2))
               *prod(x**i for x,i in zip(P,R)) for P in permutations(sorted(X)))


def wedge(A,H,c):
    a = len(A)
    rows = set(range(a+c))
    values = []
    for I in combinations(range(a+c),a):
        sign = (-1)**(sum(I)-a*(a-1)//2)
        values.append(sign*alt(A,I)*alt(H,tuple(sorted(rows-set(I)))))
    return values


def full(A,H):
    return prod(y-x for x,y in combinations(sorted(A)+sorted(H),2))


def port_ranks():
    tests = 0
    for a,c in [(1,1),(1,2),(2,1),(2,2),(3,1),(3,2),(2,3)]:
        G = frozenset(range(1,2*a+c+1))
        holes = sets(G,c)
        words = sets(G,a)
        K, W = comb(a+c,c),len(holes)
        M = []
        for p in words:
            coeff = [sum(wedge(p,H,c)) for H in holes]
            require(coeff == [full(p,H) for H in holes])
            require(all(bool(v)==p.isdisjoint(H) for H,v in zip(holes,coeff)))
            M.append(coeff)
            tests += len(coeff)
        require(rank(M)==K)
        # Lower bound by triangular blocks of disjoint z2,p2.
        used = set()
        blocks = 0
        for z in sorted(words,key=lambda r:(max(r),tuple(sorted(r)))):
            used.update(z)
            blocks += len(sets(G-used,a))
        require(blocks==W)
        require(W==sum(comb(a+j-1,a-1)*comb(a+c-j,a) for j in range(c+1)))
        print("half a,c,K,W, endpoint dimensions (old,new)",a,c,K,W,W*W,K*W)
    print("Laplace contractions",tests)


def hole_layer():
    G = frozenset(range(1,6))
    edges = [(p,z) for p in sets(G,2) for z in sets(G-p,2)]
    # A and B supply tags p1 and z2. E and D predict these from their own
    # input, guessed H1 and guessed H2, respectively.
    def tag(p):
        return sum(1<<(x-1) for x in p)
    S = (0,1,3,4)
    def decode(p,q,s,t):
        u = 2*tag(p)+s
        v = 2*tag(q)+4-t
        return next(((k,c) for k in range(32) for c in S
                     if u==2*k+c and v==2*k+4-c),None)
    false = good = raw = 0
    for (p1,z1),(p2,z2) in product(edges,repeat=2):
        H = (G-p1-z1,G-p2-z2)
        for h1,h2 in product(sets(G-z1,1),sets(G-p2,1)):
            # D knows p1,p2,h2 and a wedge index. E knows z1,z2,h1
            # and a wedge index. C knows h1,h2 and both indices.
            prediction1, prediction2 = G-z1-h1, G-p2-h2
            paths = [x*y for x,y in product(wedge(p1,h1,1),wedge(z2,h2,1))]
            require(len(paths)==9 and all(paths))
            raw += len(paths)
            if (h1,h2)!=H:
                false += 1
                require(sum(paths)==0)
            else:
                require((prediction1,prediction2)==(p1,z2))
                require(Q(sum(paths),full(p1,h1)*full(z2,h2))==1)
                require((G-p1-h1,G-z2-h2)==(z1,p2))
                good += 1
    for p,s,t in product(sets(G,2),S,S):
        require(decode(p,p,s,t)==((tag(p),s) if s==t else None))
    # Report false guesses for which the AP readout alone can accept
    # mistagged ports (before checking geometric validity).
    leaks = sum(decode(p,q,s,t) is not None for p,q in permutations(sets(G,2),2)
                for s,t in product(S,repeat=2))
    require((good,false,raw)==(900,7200,72900) and leaks)
    require(15*9*(2*32+4)<=2**15)
    print("good, cancelled, raw, AP-only false accepts (one wire)",good,false,raw,leaks)


def word_layer():
    # One half: 5 available sites, p,z size 2, x,y size 1.
    # A has two slots, three output heads. B has one slot and one head.
    # The two halves are parallel copies. Construct the full one-half
    # synthesis matrix independently of the proposed order of elimination.
    G = frozenset(range(1,6))
    P = sets(G,2)
    rng = Random(5703)
    total = 0
    for ctrl in range(2):
        A = {(x,l,p,i):rng.randrange(1,100) for p in P for x in sorted(p)
             for l in range(3) for i in range(2)}
        B = {(y,z):rng.randrange(1,100) for z in P for y in sorted(z)}
        cols = [(p,z,i) for p in P for z in sets(G-p,2) for i in range(2)]
        rows = [(x,l,y) for x in sorted(G) for l in range(3) for y in sorted(G-{x})]
        F = [[A.get((x,l,p,i),0)*B.get((y,z),0) for p,z,i in cols] for x,l,y in rows]
        inv = inverse(F)
        BI,AI = {},{}
        for p in P:
            Y = sorted(G-p)
            Z = sets(G-p,2)
            R = inverse([[B.get((y,z),0) for z in Z] for y in Y])
            for k,z in enumerate(Z):
                for j,y in enumerate(Y):
                    BI[p,z,y]=R[k][j]
        for y in sorted(G):
            XL = list(product(sorted(G-{y}),range(3)))
            PI = list(product(sets(G-{y},2),range(2)))
            R = inverse([[A.get((x,l,p,i),0) for p,i in PI] for x,l in XL])
            for k,(p,i) in enumerate(PI):
                for j,(x,l) in enumerate(XL):
                    AI[y,p,i,x,l]=R[k][j]
        hits=0
        for k,(p,z,i) in enumerate(cols):
            for j,(x,l,y) in enumerate(rows):
                val = inv[k][j]
                require(val==BI.get((p,z,y),0)*AI.get((y,p,i,x,l),0))
                require(bool(val)==(y not in p))
                total += 1
                hits += bool(val)
        require(hits==2160)
        print("one-half total word matrix, control, nonzero inverse",len(rows),ctrl,hits)
    print("two orders of inversion compared, entries",total)
    require(len(rows)**2==400*9==len(cols)**2)


def cuts():
    # Flatten AB, DE, C as a three-way tensor identity. Rotate all legs
    # by a rational multiple of a reflection, partition into projected
    # slices on different sides, then remove a residual. No floats.
    cases=0
    for flags,w in [(2,2),(3,4),(5,4)]:
        n=flags*w
        def ref(q):
            return [[int(i==j)-Q(2,q) for j in range(q)] for i in range(q)]
        A,E,C=ref(n),ref(w),ref(flags)
        T=[[[sum(A[a][w*g+j]*E[e][j]*C[c][g] for g in range(flags)
                 for j in range(w)) for c in range(flags)] for e in range(w)] for a in range(n)]
        for x,y,z in product(range(n+1),range(w+1),range(flags+1)):
            missing=sum(T[a][e][c]**2 for a in range(x,n) for e in range(y,w)
                        for c in range(z,flags))
            require(n-missing<=x+flags*y+w*z)
            cases+=1
    print("rotated three-cut error checks",cases)


def sparse_rank(vectors):
    # Gaussian elimination over Q, row keys and column keys may be tuples.
    reduced={}
    for row in vectors.values():
        row={j:Q(v) for j,v in row.items() if v}
        while row:
            j=min(row)
            f=row[j]
            if j not in reduced:
                reduced[j]={c:v/f for c,v in row.items()}
                break
            for c,v in reduced[j].items():
                row[c]=row.get(c,0)-f*v
                if row[c]==0:
                    del row[c]
    return len(reduced)


def cross_check():
    # n=3, m=1, L=16. In each active input (p,z), p and z are distinct.
    # A keeps p and outputs i=u xor p, B keeps z and outputs j=v xor z.
    # D and E simply use f and e. C outputs (x,y)=(u xor e,v xor f)
    # only for distinct valid labels. Extracting correct wires artificially
    # gives the ENTIRE target. This extraction is not a local operation.
    L=16
    words=[1,2,4]
    edges=list(permutations(words,2))
    R=[{},{}]
    S=[{},{}]
    good=bad=0
    for p,z in edges:
        for x,y in edges:
            for i,j in product(range(L),repeat=2):
                u,v=i^p,j^z
                e,f=u^x,v^y
                match=(i==e and j==f)
                require(match==((p,z)==(x,y)))
                if match:
                    good+=1
                else:
                    bad+=1
                if z==words[0]:
                    for G in R[:1+int(match)]:
                        G.setdefault((p,i,f),{})[(z,j,x,y,e)]=1
                if p==words[0]:
                    for G in S[:1+int(match)]:
                        G.setdefault((z,j,e),{})[(p,i,x,y,f)]=1
    require(good==len(edges)*L**2 and bad==5*good)
    for G in (R,S):
        require([sparse_rank(r) for r in G]==[L**2,2*L**2])
    print("xor good,wrong, AD rank before/after equality projection",good,bad,L**2,2*L**2)


def widths():
    for c in (1,2,4,8,16,32,64):
        a=1000*c
        W,K=comb(2*a+c,c), comb(a+c,c)
        require(K<=W<=K*2**c)
        print("c, log2 saving per endpoint, per total holes",
              c,round(log2(W)-log2(K),7),round((log2(W)-log2(K))/(2*c),7))


def asymptotics():
    # For each t take the n limit first. Widths and costs are logs per n.
    # Values illustrate the series, and are not interval certificates.
    def vol(x,k):
        y = k/x
        return -k*log2(y)-(x-k)*log1p(-y)/log(2)
    H=vol(1,1/3)
    C50=(2/log(2)-H)/3
    C56=C50+2*H/3
    C57=C56-1/9
    print("linear coefficients R50,R56,R57", *(round(x,10) for x in (C50,C56,C57)))
    for B in [12,30,60,120,240,480]:
        t=2.**-B
        def terms(s):
            r=s*t
            m=(1-t)/2
            c=t-2*r
            f=vol(m,r)
            v=vol(t,r)
            delta=vol(t-r,r)
            W=vol(1-2*r,c)
            K=vol(m+c,c)
            P=vol(1,r)+vol(1-r,r)-2*f
            return f,v,delta,W,(W+K)/2,P
        vals=[]
        for mode in [50,56,57]:
            lo,hi=0.2,0.46
            for _ in range(70):
                s=(lo+hi)/2
                f,v,q,W,g,P=terms(s)
                value={50:f-W,56:f-v-W,57:f-v-g}[mode]
                if value>0:
                    hi=s
                else:
                    lo=s
            fee=vol(1,t)-W
            if mode!=50:
                R=W if mode==56 else g
                require(abs((fee-P-max(f-v,R)-max(f-q,R))/t)<1e-10)
            vals.append(fee/t-2*B/3)
        f,v,q,W,g,P=terms(1/3)
        require(f-q<g and g<W)
        print("B, fixed-s saving/t, root bounds after leading term per t",
              B,round(2*(W-g)/t,8),*(round(a,8) for a in vals))


if __name__=="__main__":
    port_ranks()
    hole_layer()
    word_layer()
    cuts()
    cross_check()
    widths()
    asymptotics()
    print("PASS")
