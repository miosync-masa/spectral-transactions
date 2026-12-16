"""SGTT, direct information proof and boundary audit. Python 3, stdlib.
Checks finite identities used in the proof, not a numerical oracle for F.
Run: python3 -O spectral_transactions/verify_information_223.py
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import log2, comb

def check(cond):
    if not cond:
        raise ArithmeticError('audit failed')

def entropy(probs):
    return sum(-float(z)*log2(z) for z in probs if z)

def h(t):
    return entropy([t,1-t])

def info(pairs):
    rows,cols=Counter(),Counter()
    for (i,y),p in pairs.items():
        rows[i]+=p
        cols[y]+=p
    check(sum(rows.values())==1)
    return sum(float(p)*log2(p/(rows[i]*cols[y])) for (i,y),p in pairs.items() if p)

def kkt(S,active):
    # Generate a rational channel with a certificate of optimality,
    # allowing zero input probabilities and unused output letters.
    n=len(S)
    alphabet=range(3)
    u=[Q(i+1,2*n*n) if i in active else Q(0) for i in range(n)]
    def load(y):
        return sum(u[i] for i,s in enumerate(S) if y in s)
    for i in active:
        u[i]+=min(1-load(y) for y in S[i])
    tight={y for y in alphabet if load(y)==1}
    check(tight and all(load(y)<=1 for y in alphabet))
    mu=[Q(int(y in tight),len(tight)) for y in alphabet]
    mass=[sum(mu[y] for y in s) for s in S]
    q=[u[i]*mass[i] for i in range(n)]
    check(sum(q)==1 and {i for i,z in enumerate(q) if z}==set(active))
    joint={(i,y):mu[y]*u[i] for i in active for y in S[i] if mu[y]}
    check(all(sum(joint.get((i,y),0) for i in active)==mu[y] for y in alphabet))
    r=info(joint)
    check(abs(r+sum(float(q[i])*log2(mass[i]) for i in active))<1e-12)
    check(abs(r-entropy(q)-sum(float(q[i])*log2(u[i]) for i in active))<1e-12)
    common=set.intersection(*(set(S[i]) for i in active))
    check((abs(r)<1e-12)==bool(common))
    maxmass=max(sum(q[i] for i in active if y in S[i]) for y in alphabet)
    check(r>=-log2(maxmass)-1e-12)

def test_info():
    allsets=[tuple(y for y in range(3) if k>>y&1) for k in range(1,8)]
    tests=0
    for S in product(allsets,repeat=3):
        for active in allsets:
            kkt(S,active)
            tests+=1
    # Distinct from the optimized information: the common letter permits
    # zero information even though a deterministic revealing channel has 1.
    check(info({(0,0):Q(1,2),(1,0):Q(1,2)})==0)
    check(info({(0,1):Q(1,2),(1,2):Q(1,2)})==1)
    print('KKT/channel tests including zero probabilities',tests)

def test_restriction(n):
    # Tuple (x,y,z) encodes a computational basis term. The two bitsets
    # in z are the +1 and -1 positions. Copy m is the AC wire slot.
    words=range(2**n)
    full=2**n-1
    wt=int.bit_count
    P=[(x,y,(y&~x,x&~y)) for x,y in product(words,repeat=2)]
    S=[term for term in P if term[0]&term[1]==0]
    targets=defaultdict(Counter)
    for x,y,z in S:
        targets[wt(x),wt(y)][x,y,z]+=1
    # The AC maps do not inspect y. Collect ALL types simultaneously.
    for m in words:
        actual=defaultdict(Counter)
        for x,y,(plus,minus) in P:
            xa=x^m
            pos=(plus&(full^m))|(minus&m)
            neg=(minus&(full^m))|(plus&m)
            if wt(xa)!=wt(neg):
                continue
            a,b=wt(xa),wt(pos)
            actual[a,b][xa,y,(pos,neg)]+=1
        for (a,b),out in actual.items():
            expected=Counter({(x,y^m,z):v for (x,y,z),v in targets[a,b].items()})
            check(out==expected)
        check(set(actual)==set(targets))
    for (a,b),T in targets.items():
        left,right=Counter(),Counter()
        for x,y,z in T:
            left[x]+=1
            right[y]+=1
            check(z==(y,x))  # C uniquely records the disjoint pair
        A,B,N=comb(n,a),comb(n,b),len(T)
        check(len(left)==A and len(right)==B)
        check(set(left.values())=={comb(n-a,b)} and set(right.values())=={comb(n-b,a)})
        # For uniform I and regular adjacency, conditional entropy reaches
        # the degree bound; this uniform-incidence channel is optimal.
        J={(y,x):Q(1,N) for x,y,z in T}
        check(abs(info(J)-log2(Q(A*B,N)))<1e-12)
        for H in set((a,b)):
            radius=[j for j in words if wt(j)==H]
            D=comb(n,H)
            counts=Counter(j^m for j in radius for m in words)
            check(len(counts)==2**n and set(counts.values())=={D})
            check(abs(n-log2(D)+log2(Q(D,2**n)))<1e-12)
    return len(targets)

def test_wires():
    # alpha,beta,gamma = 1-d_BC,1-d_AC,1-d_AB.
    for i in range(1,1000):
        g=Q(i,1000)
        t=g/4
        s=(1-float(g))*h((1-t)/2)+float(g)*(h(t)+1-float(t))
        check(s>1+float(g)**2/8)
        # A between B,C: a=0, beta=1-gamma.
        c=1-float(g)+float(g)*log2(3)
        check(log2(1+2**float(g)) < c)
        # The symmetric type a=b=1/3 reproduces c after B shift.
        from_type=float(1-g)*h(Q(1,3))+float(g)*log2(3)
        check(abs(from_type+float(1-g)*(1-h(Q(1,3)))-c)<1e-12)
    print('geometry interior/boundary samples',999)

if __name__=='__main__':
    test_info()
    print('types, n=1..7',sum(test_restriction(n) for n in range(1,8)))
    print('P entries x masks, n=1..7',sum(8**n for n in range(1,8)))
    test_wires()
    print('PASS')
