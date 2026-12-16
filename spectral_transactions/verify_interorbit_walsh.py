"""Two overlapping Walsh windows and the extra matching-sum branch.

Requires verify_long_orbits.py from the SGTT archive in the same directory.
The two recovered identity wires are common tensor factors in these tests.
"""
import sys
from collections import Counter
from itertools import combinations, product
from math import comb
from random import Random
from verify_long_orbits import arrange, check, check_rows, kneser


def reorder(W, rows, n, m, seed=67):
    # A forbidden pair of orbits contains an unwanted cross edge.
    N = len(rows)
    _, G = kneser(n,m)
    left, right = [[] for _ in W], [[] for _ in W]
    for r,row in enumerate(rows):
        for p,z in row:
            left[p].append(r)
            right[z].append(r)
    conflict = [set() for _ in rows]
    for p,adj in enumerate(G):
        for z in adj:
            for c in left[p]:
                for f in right[z]:
                    if f != c:
                        conflict[c].add(f)
                        conflict[f].add(c)
    delta = max(map(len,conflict))
    rng = Random(seed)
    perm = list(range(N))
    rng.shuffle(perm)
    def bad(i):
        return any(perm[(i+b)%N] in conflict[perm[i]]
                   for b in (-3,-2,-1,1,2,3))
    for i in range(N):
        if not bad(i):
            continue
        first = rng.randrange(N)
        for b in range(N):
            j = (first+b)%N
            if min((i-j)%N,(j-i)%N) <= 3:
                continue
            perm[i],perm[j] = perm[j],perm[i]
            if not bad(i) and not bad(j):
                break
            perm[i],perm[j] = perm[j],perm[i]
        else:
            raise ValueError(n,delta,i)
    check(set(perm)==set(range(N)) and not any(map(bad,range(N))))
    return [rows[c] for c in perm],delta

def chi(a,b):
    return (-1)**((a & b).bit_count())


def tensor_square(n,m,separation):
    W,rows = arrange(n,m,separation)
    check_rows(n,m,separation,W,rows,details=False)
    rows,deg = reorder(W,rows,n,m)
    N,d = len(rows),len(rows[0])
    R = N*d
    # Each index u=(outer bit, inner bit) is coded as a two-bit integer.
    UV = list(product(range(4),repeat=2))
    offset = {(u,v):(2*(u>>1)+(v>>1),2*(u&1)+(v&1)) for u,v in UV}
    check(len(set(offset.values()))==16)
    H = [[chi(u,s)*chi(v,t) for u,v in UV] for s,t in UV]
    check(H[0]==[1]*16)
    for i,j in product(range(16),repeat=2):
        # Nonconstant rows have Gram matrix 16 I - J.
        check(sum(h[i]*h[j] for h in H[1:])==16*int(i==j)-1)
        b,a = offset[UV[i]]
        check(H[j][i]==chi(b,2*(UV[j][0]>>1)+(UV[j][1]>>1))*
              chi(a,2*(UV[j][0]&1)+(UV[j][1]&1)))
    uses = Counter()
    # Union-find for the zero-error space. No Fourier diagonalization needed.
    parent = list(range(R))
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for c in range(N):
        block = [rows[(c+b)%N] for b in range(4)]
        four = [e for row in block for e in row]
        for (p,z),(q,r) in combinations(four,2):
            check((W[p]&W[r]) and (W[q]&W[z]))
        for a in range(d):
            e = {uv:block[b][(a+j)%d] for uv,(b,j) in offset.items()}
            x = [e[0,t][1] for t in range(4)]
            y = [e[s,0][0] for s in range(4)]
            check(len(set(x))==len(set(y))==4)
            check((x[0],y[0])==rows[c][a][::-1])
            for (u,v),(p,z) in e.items():
                uses[p,z] += 1
                b,j = offset[u,v]
                parent[root(((c+b)%N)*d+(a+j)%d)]=root(c*d+a)
                # Full-support annihilators on A and B. Intersections of
                # the selected flag columns with the masked minor.
                check(sum(chi(u,s)*(1 if W[p]&W[q] else -3)
                          for s,q in enumerate(x))==0)
                check(sum(chi(v,t)*(1 if W[z]&W[q] else -3)
                          for t,q in enumerate(y))==0)
                if z==x[0]:
                    check((u,v)==(0,0) and [q for q in x if not W[p]&W[q]]==[z])
    check(len(uses)==R and set(uses.values())=={16})
    check(len({root(i) for i in range(R)})==1)
    # Integer numerators before the 1/16 factor, one translated window.
    # Input edges, individual z words and complete orbits as three groupings.
    def energy(groups):
        return sum(sum(h[j] for j in g)**2 for g in groups for h in H[1:])
    single = energy([[i] for i in range(16)])
    outer = energy([[i for i in range(16) if offset[UV[i]][0]==b] for b in range(4)])
    check((single,outer)==(240,192))
    print(f"Walsh n={n} N={N} d={d} R={R} conflict_degree={deg} ker=1 "
          f"off_rank={R-1} flags_per_edge=16 energies={single}/256,{outer}/256")


def mod_rank(A, mod=1000003):
    # Nonzero minors modulo a prime certify the rational lower bound.
    A = [[x%mod for x in r] for r in A]
    top = 0
    for col in range(len(A[0])):
        for i in range(top,len(A)):
            if A[i][col]:
                break
        else:
            continue
        A[top],A[i] = A[i],A[top]
        s = pow(A[top][col],-1,mod)
        for r in A[top+1:]:
            if r[col]:
                q = (r[col]*s)%mod
                for j in range(col,len(r)):
                    r[j] = (r[j]-q*A[top][j])%mod
        top += 1
        if top==len(A):
            break
    return top


def fwht(a):
    a = list(a)
    step = 1
    while step < len(a):
        for k in range(0,len(a),2*step):
            for i in range(k,k+step):
                x,y = a[i],a[i+step]
                a[i],a[i+step] = x+y,x-y
        step *= 2
    return a


def check_xor_factor(n,W,V):
    # Extend the radial kernel by zero at unused Hamming weights. Test
    # every column of R H diag(H f) H R^T / 2^n against the integer V.
    radial = {}
    for i,x in enumerate(W):
        for j,y in enumerate(W):
            r = (x^y).bit_count()
            check(radial.setdefault(r,V[i][j])==V[i][j])
    size = 1<<n
    spectrum = fwht(radial.get(r.bit_count(),0) for r in range(size))
    for j,y in enumerate(W):
        col = fwht(int(r==y) for r in range(size))
        out = fwht(q*b for q,b in zip(col,spectrum))
        check(all(out[x]==size*V[i][j] for i,x in enumerate(W)))


def matrices(n,m,W,G):
    # M^{-1} from the intersection formula. No inversion is assumed:
    # test the matrix product on all pairs before using the result.
    from math import lcm
    ell = n-2*m
    N,d = len(G),len(G[0])
    den = d*lcm(*(comb(m,t) for t in range(m+1)))
    coeff = [(-1)**j*comb(ell+j-1,j)*(den//(d*comb(m,j))) for j in range(m+1)]
    inv = [[coeff[(x&y).bit_count()] for y in W] for x in W]
    for p,j in product(range(N),repeat=2):
        check(sum(inv[z][j] for z in G[p])==den*(p==j))
    U = [[N*(i==j)+1 for j in range(N)] for i in range(N)]
    V = [[2*N*q-den//d for q in row] for row in inv]
    check_xor_factor(n,W,V)
    scale = 2*N*N*den
    # U = N(I+J/N), V = 2N den M^{-1}(I-J/(2N)).
    for i,j in product(range(N),repeat=2):
        check(sum(U[i][p]*sum(V[z][j] for z in G[p]) for p in range(N))
              ==scale*(i==j))
    return U,V,scale


def rank_test(n,m):
    W,G = kneser(n,m)
    N,d = len(W),len(G[0])
    U,V,scale = matrices(n,m,W,G)
    E = [(p,z) for p in range(N) for z in G[p]]
    off = [[U[i][p]*V[z][j] for p,z in E] for i,j in product(range(N),repeat=2) if i!=j]
    check(all(sum(r)==0 for r in off))
    rank = mod_rank(off)
    check(rank==N*d-1)
    print(f"matching sum n={n} m={m} off_diagonal_rank={rank}/{N*d}, kernel=1")


def dense_check():
    # Use R46's actual four-route responses (numerators over 4), before
    # the identity factor on the two returned wires. Shared inputs are
    # never reweighted separately across branches.
    from verify_long_orbits import packets
    n,m = 9,4
    W,rows = arrange(n,m,2)
    W0,G = kneser(n,m)
    check(W==W0)
    N,d = len(W),len(G[0])
    E = [(p,z) for p in range(N) for z in G[p]]
    U,V,scale = matrices(n,m,W,G)
    pi = dict(row[0] for row in rows)
    ip = {z:p for p,z in pi.items()}
    check(len(pi)==len(ip)==N and all(pi[p] in G[p] for p in pi))
    total = Counter()
    touched = Counter()
    # Phi_e(g;x,y) = Psi_e(g;x,y) +
    #   [U[x,p] V[z,pi^{-1} y] / scale - sum_{h in matching} Psi_e(h;x,y)] / N
    # Sum all coordinates using the sparse + shared-column decomposition.
    residual = Counter()
    new = [[0]*N for _ in W]
    for row in rows:
        for i,(p,z) in enumerate(row):
            old = Counter()
            contracted = Counter()
            for A,B,g in packets(row,i,4):
                for (x,a),(y,b) in product(A,B):
                    old[g,x,y] += a*b
                    total[g,x,y] += a*b
                    if pi[g[0]]==g[1]:
                        contracted[x,y] += a*b
                        residual[x,y] += a*b
            for x,y in E:
                val = (N*old[(x,y),x,y] - contracted[x,y])*scale + 4*U[x][p]*V[z][ip[y]]
                check(val!=0, "missing correct coordinate",p,z,x,y)
                touched[p,z] += 1
            for x,r in enumerate(new):
                l = U[x][p]
                for j,b in enumerate(V[z]):
                    r[j] += l*b
    R = N*d
    check(len(touched)==R and set(touched.values())=={R})
    check(all(total[g,x,y]==4*((x,y)==g) for g,x,y in total))
    check(all(total[g,g[0],g[1]]==4 for g in E))
    for x,y in product(range(N),repeat=2):
        check(residual[x,y]==4*(pi[x]==y))
        check(4*new[x][ip[y]]==scale*residual[x,y])
    print(f"R46 plus one branch n=9 all {R}x{R}={R**2} edge-to-correct-flag "
          "coefficients nonzero; full recovery exact")

if __name__=="__main__":
    tensor_square(13,6,3)
    if "--large" in sys.argv:
        tensor_square(15,7,3)
    for params in [(3,1),(4,1),(5,2),(6,2),(7,3),(8,3)]:
        rank_test(*params)
    dense_check()
    print("PASS")
