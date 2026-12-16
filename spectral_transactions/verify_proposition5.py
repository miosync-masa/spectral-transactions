"""Exact checks for SGTT Proposition 5, using only Python's standard library.
Run python3 spectral_transactions/verify_proposition5.py. This is not a
spectral point oracle. All identities are checked over Q or by integer inequalities.
"""
from fractions import Fraction as F
from itertools import product, permutations
from math import comb, prod


def check(condition):
    if not condition:
        raise ArithmeticError("audit failed")


def rank(rows):
    pivots = {}
    for row in rows:
        v = list(map(F, row))
        for i, w in pivots.items():
            if v[i]:
                v = [a - v[i]*b for a,b in zip(v,w)]
        j = next((j for j,t in enumerate(v) if t), None)
        if j is not None:
            pivots[j] = [x/v[j] for x in v]
    return len(pivots)


def basis(size):
    return list(product(*(range(d) for d in size)))


def tensor(words):
    return {tuple(map(int,w)): 1 for w in words.split()}


def audit(name, support, dims, expected):
    # Always use the concise format, removing all unused local dimensions.
    t = tensor(support)
    coords = basis(dims)
    check(set(t) <= set(coords))
    matrices = []
    ranks = []
    for i,d in enumerate(dims):
        def replace(c,k):
            return c[:i]+(k,)+c[i+1:]
        ranks.append(rank([[t.get(replace(c,k),0) for c in coords if c[i]==0]
                           for k in range(d)]))
        # Matrix of End(V_i) -> V_1 (x) V_2 (x) V_3, X -> X_i T.
        matrices.append([[int(c[i]==j)*t.get(replace(c,k),0)
                          for j,k in product(range(d), repeat=2)] for c in coords])
    check(tuple(ranks) == dims)
    variables = sum(d*d for d in dims)
    centroid = []
    tangent = []
    for a,b,c in zip(*matrices):
        centroid.append(a+[-x for x in b]+[0]*len(c))
        centroid.append(a+[0]*len(b)+[-x for x in c])
        tangent.append(a+b+c)
    # Restore ambient directions coming from unused dimensions in this format.
    target = (2,2,3) if dims != (2,3,3) else dims
    projective = rank(tangent)-1+sum(d*(D-d) for d,D in zip(dims,target))
    center_dim = variables-rank(centroid)
    check(projective == expected)
    print(name, dims, "projective orbit", projective, "centroid dim", center_dim)
    if name in ("S","P","T"):
        check(center_dim == (2 if name=="T" else 1))
    if name in ("S","P"):
        # The annihilator of the AB slice hyperplane has rank one or two.
        N = [[0,0],[0,1]] if name=="S" else [[0,1],[-1,0]]
        check(all(sum(N[a][b] for a,b,c in t if c==j)==0 for j in range(3)))
        check(rank(N)==(1 if name=="S" else 2))


def matrix_product(X,Y):
    return [[sum(a*b for a,b in zip(u,v)) for v in zip(*Y)] for u in X]


def centroid_check():
    # Nonscalar centroid generator for T, with square zero on every leg.
    t = tensor("000 011 022 101")
    # A: e1 -> e0. B: E12. C: E21 (one-based labels).
    outputs = []
    for slot,(target,source) in enumerate([(0,1),(0,1),(1,0)]):
        outputs.append({key[:slot]+(target,)+key[slot+1:]:val
                        for key,val in t.items() if key[slot]==source})
        check(target!=source)
    check(outputs==[{(0,0,1):1}]*3)
    print("T centroid = span(identity, square-zero generator): OK")


def pencil():
    # Coefficients at x^(3-k)y^k of det(xI + y E12).
    terms = [0]*4
    for p in permutations(range(3)):
        sign = (-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))
        for v in product(range(2), repeat=3):
            terms[sum(v)] += sign*prod((i==j if not v[i] else (i,j)==(0,1))
                                         for i,j in enumerate(p))
    check(terms==[1,0,0,0])
    # N(t) V(t)=V(t) diag(t,0,0), det V(t)=t. Test polynomial
    # identities of degree at most 2 at more than two rational values.
    for t in map(F,(-3,-1,0,1,2,5)):
        N = [[t,1,0],[0,0,0],[0,0,0]]
        V = [[1,-1,0],[0,t,0],[0,0,1]]
        check(matrix_product(N,V)==matrix_product(V,[[t,0,0],[0,0,0],[0,0,0]]))
        if t:
            check(rank(V)==3)
    # Verify coefficient extraction at t=0 on ALL monomials t^k (degree <= m).
    for m in range(1,33):
        for k in range(m+1):
            check(sum((-1)**(j-1)*comb(m+1,j)*j**k for j in range(1,m+2))
                  == (1 if k==0 else 0))
    # Exact strict separation: 2^(2/3) < 159/100 and (259/100)^3 < 18.
    check(4*100**3 < 159**3 and 259**3 < 18*100**3)
    print("pencil, interpolation m=1..32, strict price gap: OK")


def entropy():
    # Tight weights alpha_i+beta_j+gamma_k=0 on every supported triple.
    for words,weights in [("000 011 102",((0,2),(0,1),(0,-1,-2))),
                          ("000 011 101 112",((0,1),(0,1),(0,-1,-2)))]:
        check(all(len(set(w))==len(w) for w in weights))
        check(all(sum(w[i] for w,i in zip(weights,k))==0 for k in tensor(words)))
    # S: one auxiliary site at distance l=0.19092 from C, on the median.
    # The two other distances r satisfy r^2=4/9+l^2-2l/sqrt(3).
    d,R,L = 100000,51034,19092
    diff = F(4,9)+F(L*L-R*R,d*d)
    check(diff>0 and 3*diff**2 < 4*F(L,d)**2)
    # Bound empirical entropy by cross entropy, probabilities (73,52)/125
    # for A and B and (21,52,52)/125 for C. Upper bound < 1.28334.
    common = 125**(2*R+L)
    check(common < (1<<128334)*73**(2*R)*21**L)
    check(common < (1<<128334)*(52*73)**R*52**L)
    # P: output probabilities 1/3,1/3,1/3 and inputs each 1/2,1/2.
    t = tensor("000 011 101 112")
    law = dict(zip(t,[F(1,3),F(1,6),F(1,6),F(1,3)]))
    for i,s in enumerate((2,2,3)):
        for j in range(s):
            check(sum(p for w,p in law.items() if w[i]==j)==F(1,s))
    print("tight supports, marginal distributions and S upper certificate: OK")


def thin_triangle():
    # S is the graph on (A,B) pairs (00),(01),(10); C labels all three.
    # For exactly k ones at B, there are binom(n,k) B strings and
    # binom(n,k) * 2^(n-k) C strings. Check the count by explicit enumeration.
    for n in range(1,9):
        sets = [(set(),set()) for _ in range(n+1)]
        for c in product(range(3),repeat=n):
            b = tuple(int(j==1) for j in c)
            B,C = sets[sum(b)]
            B.add(b)
            C.add(c)
        for k,(B,C) in enumerate(sets):
            check(len(B)==comb(n,k) and len(C)==comb(n,k)*2**(n-k))
    # Side numerators AB=AC=101 and BC=198, denominator 200.
    # Upper F(S)^200 <= (1+sqrt(2))^202 < 2^101 * 3^99 = Crofton^200.
    check(2*101>198 and 101+101+198==400)
    a,b = 1,0
    for _ in range(202):
        a,b = a+2*b,a+b
    gap = 2**101 * 3**99 - a
    check(gap>0 and gap**2 > 2*b*b)
    print("thin triangle: word counts n=1..8 and exact strict inequality OK")


if __name__ == "__main__":
    for row in [("product","000",(1,1,1),4),
                ("AB","000 110",(2,2,1),5),
                ("AC","000 101",(2,1,2),6),
                ("BC","000 011",(1,2,2),6),
                ("W","100 010 001",(2,2,2),8),
                ("GHZ","000 111",(2,2,2),9),
                ("S","000 011 102",(2,2,3),10),
                ("P","000 011 101 112",(2,2,3),11),
                ("T","000 011 022 101",(2,3,3),13)]:
        audit(*row)
    centroid_check()
    pencil()
    entropy()
    thin_triangle()
