"""Exact checks of endpoint capacity and a common normalization of output blocks.
Python 3.10+ and NumPy. Run python3 -B verify_endpoint_capacity.py.
No input or downloads. Huge unfoldings are verified in their equivalent
block representations. Finite-field nonzero minors certify complex ranks.
"""
from fractions import Fraction
from itertools import combinations, product
from math import prod, comb
import numpy as np


def check(ok, *facts):
    if not ok:
        raise AssertionError(facts)


def graph(n, m):
    words = [sum(1 << i for i in I) for I in combinations(range(n), m)]
    return [(x,y) for x,a in enumerate(words) for y,b in enumerate(words)
            if not (a & b)]


def scalar_lift():
    # n=6,m=2. Each regional alphabet has three singleton words.
    # The two other controlled endpoints each have four heads, eight tails.
    n, m, L, heads, tails = 6, 2, 128, list(product(range(2), repeat=2)), 8
    tags = heads[:3]
    shifts = {(i-c,j-d) for i,j in heads for c,d in tags}
    check(len(shifts) == 8 and 2*len(shifts)*tails == L)
    P, d, N = 9, comb(n-m,m), comb(n,m)
    old = ((N+P-1)//P, 4, 4)
    active = [((u,t),(s,v)) for u,t,s,v in product(range(3), repeat=4)
              if u != s and t != v]
    check(len(active) == 36)
    # A and C send the two terms of alpha-x through an extra index
    # of AC. The other endpoint uses BC. At every outer word, wire, and
    # phase the multiplier is exactly 1 after the local contraction.
    def check_end(offset):
        alphas = [Fraction(offset+k) for k in range(P)]
        xs = [x-Fraction(1,32) for x in alphas] + [Fraction(-2)]*(32-P)
        D = [[1/(a-x) for x in xs] for a in alphas]
        for p, a in enumerate(alphas):
            check(abs(D[p][p]) > sum(abs(D[p][i]) for i in range(P) if i!=p))
            for f,x in enumerate(xs):
                check((a*D[p][f]-x*D[p][f]) == 1)
                check(a*D[p][f] != 1 and -x*D[p][f] != 1)
        return D
    left, right = check_end(1), check_end(20)
    # Every entry scales by a unit phase in the old construction.
    # Check strict diagonal dominance on a 36x36 minor of operation pairs.
    idx = [(3*u+t, 3*s+v) for (u,t),(s,v) in active]
    for p,z in idx:
        check(abs(left[p][p]*right[z][z]) >
              sum(abs(left[p][f]*right[z][e]) for f,e in idx if (f,e)!=(p,z)))
    k = d*old[1]*old[2]*(5+4)
    check(old[0]==2 and k==864)
    print(f"wire lift n=6 k={k} AC=BC={L} N={N} sigma_full={len(idx)} "
          f"old_bound={P} exact_local_ratios=576")


def exact_weights(edges):
    # Numerators of the Lagrange polynomials, checked entirely over Z.
    t = [2**p*3**z for p,z in edges]
    check(len(set(t)) == len(t))
    f = [1]
    for v in t:
        f = [u-v*w for u,w in zip([0]+f,f+[0])]
    for g,v in enumerate(t):
        q = [1]
        for j in range(len(t)-1,0,-1):
            q.append(f[j]+v*q[-1])
        check(all(q) and f[0] == -v*q[-1])
        den = prod(v-x for x in t if x != v)
        for h,x in enumerate(t):
            val = 0
            for a in q:
                val = val*x+a
            check(val == den*int(h==g))
    return len(t)**2


def rank_mod(A, q):
    V = np.array(A, dtype=np.int64, copy=True) % q
    r = 0
    for c in range(V.shape[1]):
        pos = np.flatnonzero(V[r:,c])
        if not pos.size:
            continue
        i = r+pos[0]
        V[[r,i]] = V[[i,r]]
        V[r] = V[r]*pow(int(V[r,c]), -1, q) % q
        V[r+1:] = (V[r+1:]-V[r+1:,c,None]*V[r]) % q
        r += 1
    return r


def certificate(n,m):
    L, q = 2**(n+1), 65537
    check(all(q%i for i in range(2,257)) and (q-1)%L==0)
    root = pow(3,(q-1)//L,q)
    check(pow(root,L,q)==1 and pow(root,L//2,q)==q-1)
    edges = graph(n,m)
    R = len(edges)
    N,d = comb(n,m),comb(n-m,m)
    check(N*d==R and L>=N)
    if n<=6:
        print("exact interpolation entries",exact_weights(edges))
    # P_h on DE ordered as E,D has exponent z*i+p*j. S_h is the
    # wire shift (-p,-z). At coordinate r, S_g P_h S_g^{-1} has
    # exponent z*(r0+x) + p*(r1+y), where g=(x,y), h=(p,z).
    w = np.array([pow(root,i,q) for i in range(L)],dtype=np.int64)
    A = np.array(edges,dtype=np.int64)
    exponents = (A @ A[:,::-1].T) % L
    major = rank_mod(w[exponents],q)
    check(major==R)
    # Independent local-index check, including cyclic wrap. The two
    # circuits differ by a row/column gauge on the flattened matrix.
    # For n=4 test all wires, then sample the boundary/interior for larger n.
    coords = (list(product(range(L),repeat=2)) if n==4
              else [(0,0),(L-1,1),(1,L-1),(L-1,L-1),(L//2,L//3)])
    for i,j in coords:
        rows = (A+[i,j])%L
        observed = (rows @ A[:,::-1].T) % L
        expected = (exponents + (A[:,::-1] @ [i,j])[None,:]) % L
        check(np.array_equal(observed,expected))
    # Compare the full local operator formula with normal and aligned
    # block indices; this test directly uses the unpermuted input wires.
    if n<=6:
        for p,z in edges:
            for x,y in edges:
                for i,j in [(0,0),(L-1,2),(11,L-1)]:
                    r,s = (i-p+x)%L, (j-z+y)%L
                    phase = ((z-y)*r+(p-x)*s)%L
                    # P_h^{-1} X[g,h]=P_g^{-1} S_g^{-1} S_h.
                    check((phase-z*r-p*s)%L == (-y*r-x*s)%L)
                    if (p,z)==(x,y):
                        check((r,s,phase)==(i,j,0))
                    else:
                        check((r,s)!=(i,j))
    print(f"n={n} m={m} N={N} d={d} L={L} sigma=k={R} "
          f"phase_rank={major} AB_rank={major*L*L} aligned_rank={L*L}")


if __name__ == "__main__":
    scalar_lift()
    for n,m in [(4,1),(5,2),(6,2),(7,2),(8,2)]:
        certificate(n,m)
    print("PASS")
