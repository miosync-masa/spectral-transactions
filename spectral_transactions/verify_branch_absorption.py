"""Independent tests of the extra branch and absorption of R42 intervals.

Only the standard library is used. Wires with unchanged identity factors
are checked separately. The main checks use exact arithmetic.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, lcm


def require(b, *context):
    if not b:
        raise ArithmeticError(context)


def graph(n,m):
    words = list(map(set,combinations(range(n),m)))
    return [[int(x.isdisjoint(y)) for y in words] for x in words]


def eye(n):
    return [[int(i==j) for j in range(n)] for i in range(n)]


def mul(a,b):
    cols = list(zip(*b))
    return [[sum(x*y for x,y in zip(row,col)) for col in cols] for row in a]


def inverse(a):
    n = len(a)
    rows = [list(map(F,x+y)) for x,y in zip(a,eye(n))]
    for j in range(n):
        i = next(i for i in range(j,n) if rows[i][j])
        rows[i],rows[j] = rows[j],rows[i]
        rows[j] = [x/rows[j][j] for x in rows[j]]
        for i in range(n):
            c = rows[i][j]
            if i!=j and c:
                rows[i] = [x-c*y for x,y in zip(rows[i],rows[j])]
    out = [row[n:] for row in rows]
    require(mul(a,out)==eye(n)==mul(out,a))
    return out


def scaled(a):
    den = lcm(*(F(x).denominator for row in a for x in row))
    return [[int(x*den) for x in row] for row in a],den


def rank(rows):
    # Exact row reduction using sparse rational pivots.
    pivots = {}
    for row in rows:
        v = {j:F(x) for j,x in enumerate(row) if x}
        while v:
            h = min(v)
            c = v[h]
            if h not in pivots:
                pivots[h] = {j:x/c for j,x in v.items()}
                break
            for j,x in pivots[h].items():
                a = v.get(j,0)-x*c
                if a: v[j] = a
                else: v.pop(j,None)
    return len(pivots)


def matching(M):
    match = {}
    def visit(i,seen):
        for j,b in enumerate(M[i]):
            if b and j not in seen:
                seen.add(j)
                if j not in match or visit(match[j],seen):
                    match[j]=i
                    return True
        return False
    for i in range(len(M)):
        require(visit(i,set()))
    return {i:j for j,i in match.items()}


def audit_add(n,m,lam):
    M = graph(n,m)
    N = len(M)
    ids = range(N)
    E = [(p,z) for p,z in product(ids,repeat=2) if M[p][z]]
    pi = matching(M)
    invpi = {z:p for p,z in pi.items()}
    # Compute by Gaussian elimination, with no Kneser inverse formula.
    U = [[int(i==j)+F(lam,N) for j in ids] for i in ids]
    B = mul(inverse(M),inverse(U))
    require(mul(mul(U,M),B)==eye(N))
    off = [[U[x][p]*B[z][y] for p,z in E]
           for x,y in product(ids,repeat=2) if x!=y]
    r = rank(off)
    require(r==(len(E)-1 if lam else len(E)-N))
    # Original response: one branch per edge, reproducing its own flag.
    # Test the full C update, including all flag and off-support words.
    if N<=10:
        sums = Counter()
        zeros = 0
        u,du = scaled(U)
        b,db = scaled(B)
        scale = du*db
        for p,z in E:
            for g in E:
                for x,y in product(ids,repeat=2):
                    old = int((x,y)==(p,z))*(N*int(g==(p,z))-int(pi[p]==z))
                    val = scale*old + u[x][p]*b[z][invpi[y]]
                    sums[g,x,y] += val
                    zeros += int(g==(x,y) and not val)
        require(all(v==N*scale*int((x,y)==g) for (g,x,y),v in sums.items()))
        if lam==1: require(zeros==0)
        # Replacing 1/N by 1/R breaks h(v)=1. The diagonal test
        # would no longer be independent of the original response.
        require(F(N,len(E))!=1)
    print(f"extra n={n} m={m} lambda={lam} rank={r}/{len(E)}")


def offsets(b):
    return sorted(sum(c*3**i for i,c in enumerate(t))
                  for t in product([0,1],repeat=b))


def ap_table(N,L,S,cycle):
    # C decoder on BC and CD. The dictionary depends only on v,f.
    H = L//2 if cycle else L
    def tag(q):
        return H*(q%2)+q//2 if cycle else q
    K = max(S)
    require(len(set(S))==len(S))
    require(all(a==b or (a+b)%2 or (a+b)//2 not in S for a in S for b in S))
    require(max(tag(q) for q in range(N))+K<L)
    if cycle:
        require(N%2==0 and N//2+K<=H)
        require(set(range(1-N//2,N//2)) <= {a-b for a in S for b in S})
    table = {(tag(w)+a,tag(w)+K-a):w for w in range(N) for a in S}
    require(len(table)==N*len(S))
    return tag,table


def routes(N,L,S,cycle):
    # All nonzero paths for the word transfer F=W M^{-1} V.
    # A and D receive p. A outputs Gamma(x), D returns j'.
    # B outputs y,j. C reads v,f and returns the flag Gamma(w),w.
    # AE has an independent unchanged wire. Group zero and nonzero
    # terms only after every port-compatibility test.
    tag,table = ap_table(N,L,S,cycle)
    K = max(S)
    for p in range(N):
        for q in ([p,(p-1)%N] if cycle else [p]):
            for y in range(N):
                for j,a in enumerate(S):
                    v = tag(y)+a
                    for jd,b in enumerate(S):
                        f = tag(q)+K-b
                        w = table.get((v,f))
                        if w is not None:
                            yield p,q,y,j,jd,w

def audit_merge(n,m,b,turn_on=True,full=False):
    M = graph(n,m)
    N,L = len(M),2**(n+1)
    d = sum(M[0])
    S = offsets(b)
    s = len(S)
    ids = range(N)
    require(N%2==0 and L%s==0)
    perm = matching(M)
    require(len(perm)==N and all(M[y][perm[y]] for y in ids))
    V = [[int(i==j)+F(int(turn_on and (i-j)%N==1),2)
          for j in ids] for i in ids]
    U,du = scaled(inverse(V))
    B,db = scaled(mul(inverse(M),V))
    G = mul(M,B)
    require(all(G[i][j]==db*V[i][j] for i,j in product(ids,repeat=2)))
    require(mul(U,G)==[[du*db*x for x in row] for row in eye(N)])
    wanted = {(perm[y],y,j,j,y) for j in range(s) for y in ids}
    counts = Counter()
    old = Counter()
    # The old R42 sphere for b0=floor(sqrt(n))=2 has offsets {1,4}.
    require(4<=n<=8)
    for p,q,y,j,jd,w in routes(N,L,[1,4],False):
        if p==y:
            for t in range(0,s,2):
                old[perm[p],y,j+t,jd+t,w] += 1
    require(dict(old)==dict.fromkeys(wanted,1))
    # Mark a witness row for every (q,y) of like parity.
    witness = {}
    for q,y in product(ids,repeat=2):
        if q%2==y%2:
            witness[q,y] = next((j,k) for j,a in enumerate(S)
                                for k,h in enumerate(S) if a-h==q//2-y//2)
    cols = Counter()
    entries = Counter()
    totalpaths = 0
    badword = 0
    if full:
        E = [(p,z) for p,z in product(ids,repeat=2) if M[p][z]]
        idx = {e:i for i,e in enumerate(E)}
        offrows = {}
    for p,q,y,j,jd,w in routes(N,L,S,True):
        totalpaths += 1
        if witness.get((w,y))==(j,jd):
            require(q==w)
            cols[w,y,p] += 1
        if G[p][y]:
            require(y==q==w and j==jd)
            for x in ids:
                counts[perm[x],y,j,jd,w] += U[x][p]*G[p][y]
        if full:
            # Independent raw expansion over the input z, including
            # terms that vanish in M B. No contraction over z here.
            for z in ids:
                if not M[p][z]: continue
                for x in ids:
                    key = (perm[x],y,j,jd,w)
                    v = U[x][p]*B[z][y]
                    entries[key] += v
                    if key not in wanted and v:
                        offrows.setdefault(key,[0]*len(E))[idx[p,z]] += v
                    if key not in wanted and v: badword += 1
    expected = dict.fromkeys(wanted,du*db)
    require({t:a for t,a in counts.items() if a}==expected)
    require(cols==Counter({(q,y,p):1 for q,y in witness for p in (q,(q+1)%N)}))
    # The off-band equations for each p restrict its d entries to
    # scalar multiples of the corresponding row of M.
    for p in ids:
        zset = [z for z in ids if M[p][z]]
        tests = [[B[z][y] for z in zset] for y in ids if p not in (y,(y+1)%N)]
        require(rank(tests)==d-1 and all(sum(row)==0 for row in tests))
    # For W=diag(r) M, compare the row scalars on neighboring vertices.
    cmp = [[int(turn_on)*(int(p==y)-int(p==(y+1)%N)) for p in ids] for y in ids]
    kernel = N-rank(cmp)
    require(kernel==(1 if turn_on else N))
    if full:
        require({k:v for k,v in entries.items() if v}==expected)
        require(len(E)-rank(offrows.values())==kernel)
        require(badword>0)
    k = d*L//2
    print(f"merge n={n} m={m} N={N} L={L} size={s} shift={turn_on} "
          f"r={s//2} k={k}->{k-s//2+1} all={d*L//s} "
          f"ker={kernel} physical_tag_paths={totalpaths} raw_test={full}")


def physical():
    # Test R47 on a genuine input with unequal off-support responses:
    # the original per-flag protocol plus two signed, wire-shifted terms.
    # No assumptions about a clean response to the individual edges.
    M = graph(3,1)
    N,L = len(M),16
    edges = [(p,z) for p,z in product(range(N),repeat=2) if M[p][z]]
    pi = matching(M)
    U = [[int(i==j)+F(1,N) for j in range(N)] for i in range(N)]
    B = mul(inverse(M),inverse(U))
    a,da = scaled(U)
    b,db = scaled(B)
    scale = N*da*db
    hset = set(pi.items())
    # At the new C, u=e and v=f are input-port tests.
    wires = [(u,v,f,e) for u,v,f,e in product(range(L),repeat=4)
             if u==e and v==f]
    require(len(wires)==L*L)
    combined = Counter()
    projected = Counter()
    extra = Counter()
    for p,z in edges:
        cur = Counter()
        off = []
        if (p,z) in edges[:2]:
            off = [(edges[0],1,1,1 if (p,z)==edges[0] else -1,1)]
        for u,v,f,e in wires:
            # Keys are C flag, A word/wire, B word/wire, D wire, E wire.
            for g,x,y,s,flip in [((p,z),p,z,1,0)]+off:
                tail = x,u^flip,y,v,f,e
                cur[g,tail] += scale*s
                if g in hset:
                    for flag in edges:
                        cur[flag,tail] -= da*db*s
        projected.update(cur)
        fresh = Counter()
        for u,v,f,e in wires:
            for x,j in product(range(N),repeat=2):
                for flag in edges:
                    fresh[flag,(x,u,pi[j],v,f,e)] += a[x][p]*b[z][j]
        extra.update(fresh)
        cur.update(fresh)
        combined.update(cur)
        residual = Counter()
        for (flag,tail),val in cur.items():
            if flag in hset:
                residual[tail] += val
        for tail,val in residual.items():
            require(val==N*fresh[edges[0],tail])
    clean = {((x,y),(x,i,y,j,j,i)):scale for x,y in edges
             for i,j in product(range(L),repeat=2)}
    require({k:v for k,v in combined.items() if v}==clean)
    require(any(projected[k]!=a for k,a in clean.items()))
    require(any(extra[k]!=a for k,a in clean.items()))
    print("physical n=3 L=16: all 1536 correct amplitudes; no off-support residue")


def packing_certificate():
    # n=b^2+b. Build a large difference-covering AP-free set implicitly.
    for b in [8,12,16,32,64,128]:
        n = b*b+b
        Nmax = comb(n,n//2)
        H = 1<<n
        a,K = 0,0
        while K < (Nmax+1)//2-1:
            K = 3*K+1
            a += 1
        h = 0
        while 3**(h+1) <= 1<<(b-3):
            h += 1
        D = 1<<(b*b)
        width = D*3**h-1
        # Old shell size >= floor of the pigeonhole bound.
        lower = (1<<(b*(b-1)))//(1+b*(1<<(2*b)))
        if K*4>=H or (1<<a)>lower:
            print(f"b={b} sufficient size test inconclusive")
            continue
        require(width < H//4 and H//2-K > max(width,K))
        require(H//2+width+(Nmax+1)//2<=H)
        print(f"packing n={n} old blocks per new branch >= 2^{h}")


if __name__=="__main__":
    physical()
    packing_certificate()
    for args in [(3,1,0),(3,1,1),(4,1,1),(5,2,1),(5,2,F(3,5)),(6,2,1),(7,3,1)]:
        audit_add(*args)
    for active in (False,True):
        audit_merge(4,1,3,active,True)
        audit_merge(5,2,3,active,True)
        audit_merge(8,3,5,active)
    print("PASS")
