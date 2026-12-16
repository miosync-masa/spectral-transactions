"""Five-party d-cycles. Exact checks in the standard library.
Run python3 spectral_transactions/verify_long_orbits.py
Distance measured in the full Hamming cube, positions are zero based.
"""
from collections import Counter, deque
from itertools import combinations, product
from math import comb
from random import Random


def check(ok, *why):
    if not ok:
        raise ArithmeticError(why)


def words(n, m):
    return [sum(1 << x for x in a) for a in combinations(range(n), m)]


def kneser(n, m):
    W = words(n, m)
    ids = {w:i for i,w in enumerate(W)}
    G = [[ids[sum(1 << x for x in a)]
          for a in combinations([x for x in range(n) if not w >> x & 1], m)]
         for w in W]
    return W, G


def hamilton(G, rng):
    # Finite examples only. Extend a path, rotate its tail at a dead end.
    N = len(G)
    path = [0]
    pos = {0:0}
    for _ in range(500*N):
        x = path[-1]
        if len(path) == N and 0 in G[x]:
            return path
        choices = [z for z in G[x] if z not in pos]
        if choices:
            z = rng.choice(choices)
            pos[z] = len(path)
            path.append(z)
        else:
            pivots = [pos[z]+1 for z in G[x] if z != path[-2]]
            r = rng.choice(pivots)
            path[r:] = path[r:][::-1]
            for i in range(r,len(path)):
                pos[path[i]] = i
    raise ArithmeticError("no cycle found by this heuristic")


def factor(G):
    # One perfect matching by alternating paths. Remove it on return.
    N = len(G)
    f, g = [-1]*N, [-1]*N
    for root in range(N):
        q = deque([root])
        prev = {}
        while q:
            x = q.popleft()
            for z in G[x]:
                if z in prev:
                    continue
                prev[z] = x
                if g[z] == -1:
                    while z != -1:
                        x = prev[z]
                        g[z], f[x], z = x, z, f[x]
                    q.clear()
                    break
                q.append(g[z])
        check(f[root] != -1, "no perfect matching")
    for x,z in enumerate(f):
        G[x].remove(z)
    return f


def arrange(n,m,s,seed=12):
    rng = Random(seed)
    W,G = kneser(n,m)
    N,d = len(W),len(G[0])
    path = hamilton(G,rng)
    bins = [[(p,z),(z,p)] for p,z in zip(path,path[1:]+path[:1])]
    for (p,z),_ in bins:
        G[p].remove(z)
        G[z].remove(p)
    for adj in G:
        rng.shuffle(adj)

    def good(i,p):
        z = f[p]
        for a,b in bins[i]:
            if ((s<=n-2*m and (not W[p]&W[b] or not W[z]&W[a])) or
                    (W[p]^W[a]).bit_count()<2*s or
                    (W[z]^W[b]).bit_count()<2*s):
                return False
        return True

    for level in range(2,d):
        f = factor(G)
        # Permute entries by swaps. With fewer than N/2 forbidden
        # choices per row and column, a repairing swap always exists.
        perm = list(range(N))
        rng.shuffle(perm)
        for i in range(N):
            if good(i,perm[i]):
                continue
            start = rng.randrange(N)
            for off in range(N):
                j = (start+off)%N
                if good(j,perm[i]) and good(i,perm[j]):
                    perm[i],perm[j] = perm[j],perm[i]
                    break
            else:
                raise ArithmeticError("swap failed", n,level,i)
        for i,p in enumerate(perm):
            bins[i].append((p,f[p]))
    for row in bins:
        row.insert(d//2,row.pop(1))
    return W,bins

def packets(row, i, mode):
    """For each local guess equal to row[i], program A, B and C.
    Each route has its own copy. Walsh numerators omit a factor of 1/4.
    """
    d = len(row)
    for b in range(mode):
        j = (i-b)%d
        y,x = row[j]
        _,xx = row[(j+1)%d]
        yy,_ = row[(j+2)%d]
        if mode == 4:
            a = ((x,1), (xx, 1 if b in (0,1) else -1))
            h = ((y,1), (yy, 1 if b in (0,2) else -1))
        else:
            # Two-route variant gives literal differences on A errors.
            _,xx = row[(j+2)%d]
            a = ((x, 2 if b==0 else -1), (xx, -1 if b==0 else 1))
            h = ((y,1),)
        yield a,h,(x,y)


def check_rows(n,m,s,W,rows,details=True):
    N,d = comb(n,m),comb(n-m,m)
    ell = n-2*m
    V = sum(comb(m,i)*comb(n-m,i) for i in range(s))
    check(d>=4 and m>=s>=ell>0 and len(rows)==N==len(W))
    check(len(set(W))==N and all(w.bit_count()==m and w<1<<n for w in W))
    check(len({r[0][0] for r in rows})==N)
    check(all(r[0][1]==rows[(i+1)%N][0][0] for i,r in enumerate(rows)))
    # Each layer is a pair of permutations, hence each p,z occurs d times.
    for j in range(d):
        check(len({r[j][0] for r in rows})==len({r[j][1] for r in rows})==N)
    masks = [0]*N
    # Instead of N^2 bits, record neighbors in the complement's lex index.
    # The rowwise rank is the number of earlier subsets
    # in colex order, by a sum of binomial coefficients.
    def slot(p,z):
        rest = ((1<<n)-1)^p
        q = r = 0
        while z:
            bit = z & -z
            q += 1
            r += comb((rest & (bit-1)).bit_count(),q)
            z ^= bit
        return r
    minp = minz = 2*m
    for row in rows:
        check(len(row)==d and row[d//2]==row[0][::-1])
        for p,z in row:
            check(W[p]&W[z]==0)
            masks[p] |= 1 << slot(W[p],W[z])
        for (p,z),(q,u) in combinations(row,2):
            minp = min(minp,(W[p]^W[q]).bit_count())
            minz = min(minz,(W[z]^W[u]).bit_count())
            check(W[p]&W[u] and W[q]&W[z], "unwanted cross edge")
        if details:
            check_programs(W,row)
    check(all(v==(1<<d)-1 for v in masks), "missing/duplicate edge")
    check(min(minp,minz)>=2*s)
    print(f"n={n} m={m} ell={ell} N={N} d={d} R={N*d} "
          f"min=({minp},{minz}) radius={m} induced={N} "
          f"sufficient_bound={N>4*(d-1)*(V+d*(s<=ell))} programs={details}")


def check_programs(W,row):
    d = len(row)
    for mode in (2,4):
        flags = {e[::-1]:{} for e in row}
        for i,(p,z) in enumerate(row):
            for A,B,g in packets(row,i,mode):
                # Each input word has a common full-support annihilator.
                if mode==4:
                    check(sum(c*(1 if W[p]&W[x] else -1) for x,c in A)==0)
                    check(sum(c*(1 if W[z]&W[y] else -1) for y,c in B)==0)
                else:
                    check(sum(c*(2 if W[p]&W[x] else 1) for x,c in A)==0)
                check(i not in flags[g])
                flags[g][i] = {(x,y):a*b for x,a in A for y,b in B}
                # Diagonal minor after selecting rows x~p and columns
                # with input z equal to the first C word and B=y.
                if z==g[0]:
                    minor = [(x,a*b) for x,a in A for y,b in B
                             if not W[p]&W[x] and y==g[1]]
                    check(minor==[(z,1 if mode==4 else 2)])
        for j,(p,z) in enumerate(row):
            g = z,p
            cols = flags[g]
            check(set(cols)=={(j+t)%d for t in range(mode)})
            for i,ci in cols.items():
                check(len(ci)==mode)
                for h,ch in cols.items():
                    check(ci.keys()==ch.keys())
                    gram = sum(ci[r]*ch[r] for r in ci if r!=g)
                    # Off-support Gram is a complete-graph Laplacian.
                    check(gram==mode*int(i==h)-1)
            for key in next(iter(cols.values())):
                check(sum(c[key] for c in cols.values())==
                      (4 if mode==4 else 1)*int(key==g))

def contraction(W,rows,n=9,m=4):
    """All n=9 local paths. Equal-sized intervals are translates.
    The common factor is 1/(4*M). Sum frequencies by their exponent.
    """
    N,d,L = len(W),len(rows[0]),1<<(n+1)
    R = N*d
    M = comb(n,n-2*m)
    full = (1<<n)-1
    G = [[] for _ in W]
    ids = {w:i for i,w in enumerate(words(n,n-2*m))}
    H,F = {},{}
    for row in rows:
        for i,(p,z) in enumerate(row):
            G[p].append(z)
            H[p,z] = ids[full ^ W[p] ^ W[z]]
            F[p,z] = list(packets(row,i,4))
    # For M=9 a second orthogonality check works modulo 19.
    check(M==9 and all(sum(pow(4,j*b,19) for b in range(M))%19 ==
                        M*(j==0) for j in range(M)))
    S = [sum(c*3**i for i,c in enumerate(a)) for a in product((0,1),repeat=4)]
    T,K = len(S),max(S)
    check(N+K<=L and L%T==0)
    check(all(i==j or 2*k!=i+j for i,j,k in product(S,repeat=3)))
    table = {(a+s,a+K-s):a for a in range(N) for s in S}
    check(len(table)==N*T)
    # On AC, A selects u=guess+s_i, E selects e=true+K-s_ie.
    # On BC similarly for B,D. No true/guess word is passed to C.
    wires = {}
    def traces(guess,true):
        if (guess,true) not in wires:
            path = []
            for i,s in enumerate(S):
                for j,t in enumerate(S):
                    dec = table.get((guess+s,true+K-t))
                    if dec is not None:
                        path.append((i,j,dec))
            wires[guess,true] = path
        return wires[guess,true]

    # Keep separate contributions by input edge until the last comparison.
    live = kills = hits = errors = 0
    for row in rows:
        columns = {e[::-1]:{} for e in row}
        for p,z in row:
            witnesses = [0]*4
            cols = [Counter() for _ in range(4)]
            for zz,pp in product(G[p],G[z]):
                # A receives (p,u) and guesses zz, B receives (z,v) and guesses pp.
                freq = (H[p,zz]-H[pp,z])%M
                check((freq==0)==(zz==z and pp==p))
                for i,ie,z0 in traces(zz,z):
                    for j,jd,p0 in traces(pp,p):
                        if (p0,z0) not in F:
                            continue
                        for b in range(4):
                            A = F[p,zz][b][0]
                            B = F[pp,z][b][1]
                            flag = F[p0,z0][b][2]
                            if i==ie and j==jd and flag==F[p,z][b][2]:
                                check(freq==0 and A[0]==(flag[0],1) and B[0]==(flag[1],1))
                                witnesses[b] += 1
                            if freq:
                                kills += len(A)*len(B)
                                continue
                            check(i==ie and j==jd and (p0,z0)==(p,z))
                            for x,a in A:
                                for y,h in B:
                                    cols[b][flag,x,y,i,j,jd,ie] += a*h
            check(witnesses==[T*T]*4)
            live += 4*M
            for b,c in enumerate(cols):
                check(len(c)==4*T*T)
                g = F[p,z][b][2]
                check(all(key[0]==g for key in c))
                columns[g][p,z] = c

        for g,cols in columns.items():
            check(len(cols)==4)
            base = next(iter(cols.values()))
            check(all(c.keys()==base.keys() for c in cols.values()))
            for key in base:
                flag,x,y,i,j,jd,ie = key
                check(i==ie and j==jd and flag==g)
                vals = sorted(c[key] for c in cols.values())
                if (x,y)==g:
                    check(vals==[1]*4)
                    hits += 1
                else:
                    check(vals==[-1,-1,1,1])
                    errors += 1
    mult = (L//T)**2
    k = 4*M*mult
    check(live*mult==k*R and hits*mult==R*L*L and errors==3*hits)
    print(f"physical n={n} L={L} k={k} live={live*mult}/{k*R} "
          f"hits={hits*mult} off_support_canceled={errors*mult} "
          f"nonzero_frequency_paths_per_interval_pair={kills}")



def check_cover():
    # Test the pivot argument for arbitrary overlaps. For n=3,m=1,L=1
    # there are six flags, each carrying a binary vector of length 3.
    # Each x-slice and y-slice contains two such vectors. Over Q two
    # different nonzero 0/1 vectors are always independent.
    E = [(x,y) for x in range(3) for y in range(3) if x!=y]
    slices = [[j for j,e in enumerate(E) if e[a]==q]
              for a in (0,1) for q in range(3)]
    for u,v in product(range(8),repeat=2):
        pivots = {r & -r for r in (u,v) if r}
        rank = len({u,v}-{0})
        check(len(pivots)<=rank)
    for vals in product(range(8),repeat=6):
        assigned = tuple(v & -v for v in vals)
        budget = sum(len({vals[i],vals[j]}-{0}) for i,j in slices)
        used = sum(len({assigned[i],assigned[j]}-{0}) for i,j in slices)
        check(used<=budget)
    print("cover: projected pivot counts <= rank sums for 8^6 arrays")
    # Entropy upper estimate with e < 3 and lower estimate H(p)>=p log2(1/p).
    # Test d^3 <= 2^(n H(4t)), d / D >= 2^b, without rounding logs.
    for j in (20,40,80,160):
        ell = 64
        n = ell << j
        d = comb((n+ell)//2,ell)
        a = 4*ell
        h = ell//2
        check(2*a*(n-a)>=n*ell and n%a==0)
        check(d**3 <= (n//a)**a)
        top = (9*a*(n-a))**h
        bottom = h**(2*h)
        b = (d*bottom//top).bit_length()-1
        check((top<<b)<=d*bottom)
        print(f"t=2^-{j} ell={ell} clean d-edge cover forces log2(k)>={b}")


if __name__ == "__main__":
    import sys
    for n,m,s in [(9,4,2),(11,5,2),(13,6,2),(13,6,3),(15,7,3),(14,6,2)]:
        W,rows = arrange(n,m,s)
        check_rows(n,m,s,W,rows)
        if n==9:
            print("first orbit", [tuple(tuple(i+1 for i in range(n) if W[u]>>i&1)
                                         for u in edge) for edge in rows[0]])
            contraction(W,rows)
    if "--large" in sys.argv:
        # This optional construction can take several minutes.
        check_rows(18,8,3,*arrange(18,8,3),details=False)
    check_cover()
    print("PASS")

