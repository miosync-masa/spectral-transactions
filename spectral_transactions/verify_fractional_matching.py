"""Finite audit of the weighted partial-sum bound, standard library only.
Run python3 -O spectral_transactions/verify_fractional_matching.py.
The tensor test checks exact coefficients, not numerical spectral values.
The duality test constructs scalar instances, not necessarily tensor prices.
"""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod,log2
from random import Random

rng=Random(103741)
alphabet=range(3)
subsets=[tuple(y for y in alphabet if mask>>y&1) for mask in range(1,8)]
stats=Counter()

def require(condition):
    if not condition:
        raise ArithmeticError("certificate failed")

def certificate(S):
    # Repeated supports are kept as distinct columns. Build a positive maximal
    # packing by saturating one row for each column, in the supplied order.
    m=len(S)
    rows=[[i for i in range(m) if y in S[i]] for y in alphabet]
    u=[Q(i+1,2*m*m) for i in range(m)]
    load=lambda y:sum((u[i] for i in rows[y]),Q())
    for i in range(m):
        u[i]+=min(1-load(y) for y in S[i])
    tight={y for y in alphabet if load(y)==1}
    require(all(load(y)<=1 for y in alphabet))
    require(min(u)>0 and tight)
    mu=[Q(int(y in tight),len(tight)) for y in alphabet]
    v=[sum(mu[y] for y in s) for s in S]
    q=[a*b for a,b in zip(u,v)]
    require(min(v)>0 and sum(q)==sum(mu)==1)
    # q_i = u_i v_i. For d=2/3 choose a_i = v_i u_i^d.
    # Cubes of the primal terms and squares of the dual terms are rational.
    a3=[v[i]**3*u[i]**2 for i in range(m)]
    require(all(a3[i]*u[i]==q[i]**3 and a3[i]/v[i]==q[i]**2 for i in range(m)))
    joint={(i,y):u[i]*mu[y] for i in range(m) for y in S[i] if y in tight}
    require(all(sum(joint.get((i,y),0) for y in alphabet)==q[i] for i in range(m)))
    require(all(sum(joint.get((i,y),0) for i in range(m))==mu[y] for y in alphabet))
    info=sum(float(p)*log2(p/(q[i]*mu[y])) for (i,y),p in joint.items())
    H=-sum(float(p)*log2(p) for p in q)
    Ku=-sum(float(p)*log2(a) for p,a in zip(q,u))
    require(abs(info+Ku-H)<1e-12)
    stats["scalar dual certificates"]+=1
    return rows,u

def type_test(S,rows,u):
    n=3
    allwords=list(product(range(len(S)),repeat=n))
    kinds={w:tuple(sorted(w)) for w in allwords}
    wt={s:prod(u[i] for i in s) for s in set(kinds.values())}
    # Slice incidences for a word of the third tensor power, grouped by type.
    for y in product(alphabet,repeat=n):
        counts=Counter(kinds[w] for w in product(*(rows[j] for j in y)))
        total=sum(val*wt[s] for s,val in counts.items())
        require(total==prod(sum(u[i] for i in rows[j]) for j in y))
        require(total<=1 and all(val*wt[s]<=1 for s,val in counts.items()))
        stats["type and shared word pairs"]+=len(counts)
    # Test the polynomial expansion, retaining all ordered slots.
    vals=[Q(i+2,7) for i in range(len(S))]
    require(sum(vals)**n==sum(k*prod(vals[i] for i in s)
                                for s,k in Counter(kinds.values()).items()))

def reconstruct(S):
    # Signed slices. Some slices at different y may be dependent.
    blocks=list(product(range(len(S)),repeat=2))
    cols=defaultdict(dict)
    for w in blocks:
        for y in product(*(S[i] for i in w)):
            cols[y][w]=prod((-1)**(i+j)*(i+2*j+1) for i,j in zip(w,y))
    # Private legs both carry w. Decoder can inspect only the round, color, y.
    expect=Counter({(w,(w,y),w):c for y,d in cols.items() for w,c in d.items()})
    remain=set((w,y) for w,(_,y),_ in expect)
    out=Counter()
    deg=max(sum(y in s for s in S) for y in alphabet)
    require(max(map(len,cols.values()))==deg**2)
    bound=(len(remain)).bit_length()
    # For the finite example, resample a full set of rounds until
    # the union-bound guarantee is met. Do not add unbudgeted rounds.
    for trial in range(64):
        seen=set()
        out.clear()
        for _ in range(bound):
            color={w:rng.randrange(2*deg**2) for w in blocks}
            for y,d in cols.items():
                labels=defaultdict(list)
                for w in d:
                    labels[color[w]].append(w)
                decode={c:L[0] for c,L in labels.items() if len(L)==1 and (L[0],y) not in seen}
                for w,coeff in d.items():
                    if color[w] in decode:
                        h=decode[color[w]]
                        out[w,(h,y),w]+=coeff
                        seen.add((h,y))
        if seen==remain:
            require(out==expect)
            stats["exact reconstructions"]+=1
            stats["signed coefficients"]+=len(expect)
            return
    raise ArithmeticError("finite color schedule not found")

def special_cases():
    # A path: d=2/3, u=(1-t,t,1-t), a_i=1.
    t=1/(1+2**1.5)
    value=2*(1-t)**(1/3)+t**(1/3)
    dual=(2*2**0.5+1)**(2/3)
    require(abs(value-dual)<1e-13 and value>3*2**(-1/3)>3**(2/3)>2)
    # Triangle: every pair of word supports intersects even after powering.
    S=[(0,1),(1,2),(2,0)]
    for s,t0 in product(S,repeat=2):
        require(set(s)&set(t0))
    # One common y, pairwise half-weights are not feasible.
    require(3*Q(1,2)>1 and 3*2**(-1/3)>3**(2/3))
    print("path, triangle, coarse:",value,3*2**(-1/3),3**(2/3))

if __name__=='__main__':
    for m in range(1,5):
        for S in product(subsets,repeat=m):
            rows,u=certificate(S)
            type_test(S,rows,u)
            if m<=3:
                reconstruct(S)
    special_cases()
    print(dict(stats))
    print("PASS")
