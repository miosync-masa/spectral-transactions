"""Finite tests for the controlled extraction theorem. Standard library only.
Run: python3 -O spectral_transactions/audit_general_extraction.py
All surviving coefficients are compared exactly. Finite tests check the
constructions, not the asymptotic theorem or independent priority.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product, combinations, chain
from random import Random

def ok(cond):
    if not cond:
        raise ArithmeticError("certificate failed")

rng = Random(9494977)

def edges(n,d):
    return list(combinations(range(n),d))

def families(n,d):
    e=edges(n,d)
    for r in range(1,len(e)+1):
        yield from combinations(e,r)

def degrees(H):
    return Counter(chain.from_iterable(H))

def palette_test(H):
    # Each color is an actual partial sum. An isolated incidence is
    # identified by its color and its shared coordinate, without inspecting
    # the two private legs. Different colors use separate input copies.
    deg=degrees(H)
    palette=2*max(deg.values())
    desired=Counter()
    for i,S in enumerate(H):
        for y in S:
            desired[(i,y)]=(-1)**(i+y)*(2+i+3*y)
    seen=Counter()
    for _ in range(100):
        colors=[rng.randrange(palette) for S in H]
        candidates=defaultdict(list)
        for i,y in desired:
            candidates[colors[i],y].append(i)
        for (c,y),I in candidates.items():
            if len(I)==1 and (I[0],y) not in seen:
                seen[I[0],y]=desired[I[0],y]
        if seen==desired:
            return
    raise ArithmeticError("palette run did not finish")

def lagrange_at(points,k,x):
    r=Q(1)
    for i,a in enumerate(points):
        if i!=k:
            r*=Q(x-a,points[k]-a)
    return r

def evaluation_test(H,t):
    # Sparse version of the evaluation step in Lü Prop 2.1.
    # For a fixed shared variable y the degree required is |I_y|-1.
    # Identity checked: interpolate L_i(z)*z^b from Delta+t-1 copies,
    # then substitute z=a_j+eps*u mod u^t. At eps=0 this separates
    # i from j. The scaled multiplication family uses inverse powers
    # of eps only in the change of basis, never in the output.
    delta=max(degrees(H).values())
    nodes=list(range(1,delta+t))
    for I in {tuple(i for i,S in enumerate(H) if y in S) for y in degrees(H)}:
        a=[2*i+1 for i in I]
        for i in range(len(I)):
            for j in range(len(I)):
                for b in range(t):
                    vals=[lagrange_at(a,i,z)*z**b for z in nodes]
                    for z in [-3,-2,-1,0,a[j],delta+t+2]:
                        exact=lagrange_at(a,i,z)*z**b
                        rec=sum(v*lagrange_at(nodes,k,z) for k,v in enumerate(vals))
                        ok(rec==exact)
                        if z==a[j]:
                            ok(rec==int(i==j)*a[j]**b)
                    # Compute the actual normalized jet by translating
                    # the degree < delta+t-1 interpolant at a[j].  The
                    # hth Taylor coefficient multiplies eps^(h-b).
                    vals=[lagrange_at(a,i,z)*(z-a[j])**b for z in nodes]
                    jets=[Q(0)]*t
                    for k,z in enumerate(nodes):
                        coeff=[Q(1)]
                        for l,x in enumerate(nodes):
                            if k==l:
                                continue
                            tmp=[Q(0)]*(len(coeff)+1)
                            for h,v in enumerate(coeff):
                                tmp[h]+=v*Q(a[j]-x,z-x)
                                tmp[h+1]+=v*Q(1,z-x)
                            coeff=tmp
                        for h in range(t):
                            jets[h]+=vals[k]*coeff[h]
                    ok(all(v==0 for v in jets[:b]))
                    ok(jets[b]==int(i==j))

def ac_fixture(H):
    # Y is built by hiding signed copies of T inside mixed private
    # coordinates. A must subtract the extra shared-leg "noise" using
    # only private coordinates. The complete C map is also slot-dependent.
    d=len(H[0])
    T={(a,b,c):(-1)**(a+b+c)*(2+3*a+7*b+c)
        for a,b,c in product(range(2),range(d),range(2))}
    Y=Counter()
    n=1+max(degrees(H))
    for i,s in enumerate(H):
        for a,b,c in product(range(2),range(n),range(2)):
            noise=(i+1)*(1+a+2*b+c)
            Y[i,a,b,c]=noise+(T[a,s.index(b),c] if b in s else 0)
            Y[i,a+2,b,c]=noise
    for i,s in enumerate(H):
        out=Counter()
        for (j,a,b,c),v in Y.items():
            if j==i:
                out[a%2,b,c]+=(1 if a<2 else -1)*v
        ok({k:v for k,v in out.items() if v}=={(a,s[b],c):v for (a,b,c),v in T.items()})
    return T

def round_test(H,n,m):
    T=ac_fixture(H)
    d=len(H[0])
    M=max(1,n**m//(2*d**m))
    target=Counter()
    for w in product(T,repeat=m):
        a,b,c=zip(*w)
        coeff=1
        for u in w:
            coeff*=T[u]
        target[a,b,c]=coeff
    words=set(b for a,b,c in target)
    want={(i,b) for i in range(M) for b in words}
    have=Counter()
    expected=Counter({((i,a),(i,b),(i,c)):v for i in range(M)
                      for (a,b,c),v in target.items()})
    for _ in range(100):
        codes=[rng.choices(H,k=m) for i in range(M)]
        def image(i,b):
            return tuple(s[y] for s,y in zip(codes[i],b))
        inv=defaultdict(list)
        for i,b in product(range(M),words):
            inv[image(i,b)].append((i,b))
        # Uniqueness is tested BEFORE consulting uncovered target slots.
        dec={raw:L[0] for raw,L in inv.items() if len(L)==1 and L[0] in want}
        for i in range(M):
            for (a,b,c),v in target.items():
                raw=image(i,b)
                if raw in dec:
                    have[(i,a),dec[raw],(i,c)]+=v
        want.difference_update(dec.values())
        if not want:
            ok(have==expected)
            return len(have)
    raise ArithmeticError("extraction run did not finish")

def tests():
    palette_count=regular=coeffs=0
    for n in range(1,6):
        for d in range(1,n+1):
            for H in families(n,d):
                palette_test(H)
                palette_count+=1
                deg=degrees(H)
                if len(deg)==n and len(set(deg.values()))==1:
                    regular+=1
                    # N=D, D=1, nonuniform intersections and slots M=1 included.
                    if n<=4:
                        coeffs+=round_test(H,n,2)
    triangle=edges(3,2)
    ok(max(degrees(triangle).values())==2)
    # All three image sets intersect: disjoint selection alone gives 1.
    ok(all(set(u)&set(v) for u,v in combinations(triangle,2)))
    coeffs+=round_test(triangle,3,4)
    # Repeated and permuted embeddings; duplicated supports, same load.
    coeffs+=round_test([(0,1),(1,0),(1,2),(2,1),(2,0),(0,2)],3,3)
    for H in [triangle,edges(4,2),[(0,),(0,),(1,)],[(0,1),(1,2),(2,3),(3,0)],[(0,),(1,)]]:
        for t in (1,2,3):
            evaluation_test(H,t)
    # Counting controls: at each tuple of slots with common histogram
    # the occurrence bound follows by expanding the product of the loads.
    H=[(0,1),(1,2),(2,3)]
    w=[Q(3,4),Q(1,4),Q(1,2)]
    for y in product(range(4),repeat=4):
        total=0
        for x in product(range(3),repeat=4):
            if all(j in H[i] for i,j in zip(x,y)):
                z=Q(1)
                for i in x:
                    z*=w[i]
                total+=z
        ok(total<=1)
    # Failure of the relaxed B-projection hypothesis: rank-one vector
    # (1,1) separately projects to e0 or e1, but private maps can only
    # produce multiples of (1,1). Also one single concentrated image
    # (1,0) has maximum load 1, not 1/2.
    source=(1,1)
    targets={(1,0),(0,1)}
    projected={tuple(v*int(i==j) for j,v in enumerate(source)) for i in range(2)}
    ok(projected==targets)
    # Over F_5 enumerate ALL private maps for one-dimensional legs.
    private={tuple(a*c*v%5 for v in source) for a,c in product(range(5),repeat=2)}
    ok(not private.intersection(targets))
    ok(max(degrees([(0,)]).values())==1)
    print(f"palettes={palette_count} regular={regular} signed_coefficients={coeffs} interpolation=15")
    print("PASS")
if __name__=='__main__':
    tests()
