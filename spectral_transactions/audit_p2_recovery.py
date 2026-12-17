#!/usr/bin/env python3
"""R67 (v0.2). Integer P=2 contraction, independent of the R61--64 programs.
No third-party dependencies. See R65 for the factorization of the finite test.
The toy cell tests the local maps. It is not a sample at asymptotically small t.
"""
from collections import Counter, defaultdict
from itertools import chain, combinations, combinations_with_replacement, product
from math import comb, factorial, prod
from functools import lru_cache


def verify(ok, *context):
    if not ok:
        raise AssertionError(context)


# Monomials are sorted tuples; repeated letters are retained.
H = 4
letters = range(H)
def mono(n):
    return list(combinations_with_replacement(letters,n))


heads = mono(2)
size = len(heads)
den = 4 * (4**4) * factorial(4)
K, R = (10,4,1), (1,2,6)


def symmetric(book):
    return factorial(len(book)) // prod(factorial(v) for v in Counter(book).values())


def multiply(vectors, history, source):
    # Product in each of the four local spaces. The A,B diagonals absorb
    # multinomial weights of the desired identity, with integer scale two.
    row = Counter()
    for ids in product(letters,repeat=len(vectors)):
        mon = tuple(sorted(ids+history))
        val = prod(v[i] for v,i in zip(vectors,ids))
        if source:
            val *= symmetric(history)*(2//symmetric(mon))
        if val:
            row[heads.index(mon)] += val
    return {i:x for i,x in row.items() if x}


def signed_maps(fault=""):
    # Sum over branches k for a given port signature, never across histories.
    by_port = defaultdict(Counter)
    terms = 0
    for u in range(3):
        n = 2*u
        coeff = (3,4 if fault=="sign" else -4,1)[u]
        hist = mono(2-u)
        verify(len(hist)==K[u])
        for book in mono(n):
            terms += 1
            node = tuple(book.count(i) for i in letters)
            scale = 4 * n**n * prod(factorial(i) for i in node)
            verify(den % scale == 0)
            central = coeff * (den//scale)
            AB = [multiply([node]*u,h,True) for h in hist]
            linear = [tuple(n*(i==a)-j for a in letters)
                      for i,m in enumerate(node) for j in range(m)]
            choices = list(combinations(range(n),u))
            verify(len(choices)==R[u])
            for switch,chosen in enumerate(choices):
                D = [multiply([linear[i] for i in chosen],h,False) for h in hist]
                other = chosen if fault=="copy" else [i for i in range(n) if i not in chosen]
                E = [multiply([linear[i] for i in other],h,False) for h in hist]
                for l,r in product(range(len(hist)),repeat=2):
                    if fault=="tie" and l!=r:
                        continue
                    M = by_port[u,switch,l,r]
                    for a,b,d,e in product(AB[l],AB[r],D[l],E[r]):
                        M[a,b,d,e] += central*AB[l][a]*AB[r][b]*D[l][d]*E[r][e]
    verify(terms==46)
    return by_port


goal = {(a,b,b,a):den for a,b in product(range(size),repeat=2)}


def errors(sum_rows):
    return sum(sum_rows.get(key,0)!=goal.get(key,0)
               for key in product(range(size),repeat=4))


def sets(n,k):
    return [sum(1 << i for i in s) for s in combinations(range(n),k)]


# n=32, m=11, ell=10; n0=12, m0=1. Per history pool g=5,z=2,q=3.
ALL = (1<<12)-1
pool = sets(10,3)
surviving = (7,56,448,21,322)  # first three use color 0, next two color 1
colors = (0,0,0,1,1)
pairs = [(a,c) for a,c in product(range(5),repeat=2) if colors[a]==colors[c]]
P = len(pool)
L = 1<<33
slots = comb(12,2)*2*comb(7,4)*max(R)
F = L//slots
verify(len(pairs)==13 and P*64+4<F and 5*F<=L)


@lru_cache(None)
def singles(w):
    return tuple(1<<i for i in range(12) if w>>i&1)


def history():
    # Eliminating an outer neighbour is a local sum on AD (respectively BE).
    # This table first tests every word against every actual anchor. No
    # inferred anchor is equated to an actual one as an input constraint.
    lookup = {}
    for a,mask in enumerate(surviving):
        valid = [v for v in pool if [j for j,t in enumerate(surviving)
                 if colors[j]==colors[a] and not t&v]==[a]]
        verify(len(valid)>=max(K))
        for j,v in enumerate(valid[:max(K)]):
            lookup[colors[a],v] = a,j
    ext = {}
    for a,mask in enumerate(surviving):
        ext[a] = next(t for t in sets(10,5) if (t&mask)==mask and t not in ext.values())
    verify(len(set((1023^ext[a],ext[c]) for a,c in pairs))==len(pairs))
    choices = {}
    for color in range(2):
        for guess,actual in product(range(5),repeat=2):
            choices[color,guess,actual] = tuple(lookup[color,v][1] for v in pool
                if (color,v) in lookup and lookup[color,v][0]==guess and not v&surviving[actual])
    return choices


def local_rows(hole,high,tail1,tail2):
    # AC and CD (or BC and CE) are indexed by two independent suffix
    # choices. No other party's real word enters these maps.
    rows = defaultdict(list)
    free = singles(ALL^hole)
    for mask in combinations(free,5):
        word=sum(mask)
        pred=ALL^hole^word
        own=P*((word>>6) if high else word%64)
        remote=P*(pred%64 if high else pred>>6)
        for guess,c in pairs:
            for i,j in product(range(len(tail1)),range(len(tail2))):
                t1=own+guess+tail1[i]
                t2=remote+c+tail2[-1]-tail2[j]
                rows[colors[c],t1,t2].append((word,guess,c,i,j))
    return rows


def c_columns(hole,ta,tb):
    # Enumerate the C map by DECODED tag, not by actual input word.
    # The two outer masks here are local guesses made by C. Both must be
    # reconstructed from the low and high halves and the received hole.
    # A valid slot pair is uniquely (tag+s, tag+max-s).
    universe=ALL^hole
    for lo,hi in product(range(64), repeat=2):
        if (lo | (hi<<6)) & hole:
            continue
        left=lo | (((universe>>6)^hi)<<6)
        if left.bit_count()!=5:
            continue
        right=universe^left
        for ia,ib in product(range(5),repeat=2):
            x,y=singles(left)[ia],singles(right)[ib]
            missing=singles(ALL^x^y)
            if left^x!=sum(missing[:4]) or right^y!=sum(missing[4:8]):
                continue
            for (a,c),i,j in product(pairs,range(len(ta)),range(len(tb))):
                t=lo*P+a
                v=hi*P+c
                col=colors[a]
                ac,ce=t+ta[i],t+ta[-1]-ta[i]
                bc,cd=v+tb[j],v+tb[-1]-tb[j]
                yield (col,ac,cd),(col,bc,ce),ia,ib,(x,y,a,c,i,j)


def route(ta,tb,lookup,negative=False):
    # Contract using the input disjointness tests at the final join.
    # Store the multiset of port signatures per C output, before signed sums.
    # Common switches and the history cutoffs are consumed in contract().
    count=0
    seen=set()
    classes=Counter()
    for hole in sets(12,2):
        col_iter=iter(c_columns(hole,ta,tb))
        first=next(col_iter,None)
        if first is None:
            continue
        AD=local_rows(hole,False,ta,tb)
        BE=local_rows(hole,True,tb,ta)
        for acd,bce,ia,ib,ref in chain((first,),col_iter):
            verify(ref not in seen)
            seen.add(ref)
            actual=Counter()
            for (p,ah,c,ai,dj),(z,ch,a,bj,ei) in product(AD[acd],BE[bce]):
                if p&z:
                    continue
                left=lookup[acd[0],ah,a]
                right=lookup[bce[0],ch,c]
                if not left or not right:
                    continue
                label=(singles(p)[ia],singles(z)[ib],a,c,ai,bj)
                if label!=ref or ah!=a or ch!=c or ai!=ei or bj!=dj:
                    if negative:
                        return 1
                    raise ArithmeticError((label,ref,ah,ch,ei,dj))
                actual.update(product(left,right))
            # Do not equate the two histories. Keep their multiplicities.
            pattern=tuple(sorted(actual.items()))
            classes[pattern]+=1
            count+=sum(actual.values())
    verify(not negative)
    verify(len(seen)==12*11*len(pairs)*len(ta)*len(tb))
    return classes,count


def contract():
    lookup=history()
    check_maps={k:signed_maps(k) for k in ("","sign","copy","tie")}
    # For the padded one-digit target the residual length has a one-point
    # last interval. Both full and partial pairs use the actual L=2^33.
    suffix=(L+size-1)//size
    verify(suffix%3==1)
    signatures=Counter()
    for a,b in product(((0,2,3),(0,)),repeat=2):
        classes,paths=route(a,b,lookup)
        signatures.update(classes)
        verify(paths==100*sum(classes.values()))
    verify(route((0,1,2),(0,),lookup,True)==1)
    totals=Counter()
    for pattern,num in signatures.items():
        rows={k:Counter() for k in check_maps}
        for (l,r),freq in pattern:
            for u in range(3):
                if max(l,r)>=K[u]:
                    continue
                for s in range(R[u]):
                    totals["routes"]+=num*freq
                    for fault,maps in check_maps.items():
                        layer=maps.get((u,s,l,r),{})
                        for key,v in layer.items():
                            rows[fault][key]+=freq*v
        failed={k:errors(v) for k,v in rows.items()}
        verify(failed[""]==0 and all(failed[k]>0 for k in ("sign","copy","tie")))
        print("P=2:",num,"flag/suffix signatures; errors per signature:",failed)
    print("pre-node routing paths",totals["routes"],"AP fault detected")
    verify(totals["routes"]==1716*16*sum(k*k*r for k,r in zip(K,R)))

def count_leaves():
    """Count formal node paths before summing by type or projecting output."""
    # Each monomial is a distinct child. Test the seven-bit threshold
    # H^(3*depth) >= 2^7 * product(K_u R_u) without using logarithms.
    nodes = [(u, book) for u in range(3) for book in mono(2*u)]
    multiplicity = Counter(u for u, _ in nodes)
    verify(len(set(nodes)) == len(nodes))
    verify(multiplicity == {u: comb(H+2*u-1, 2*u) for u in range(3)})
    stack = [((), 1, 1)]
    stopped = Counter()
    weight = 0
    while stack:
        path, k, r = stack.pop()
        if size**(3*len(path)) >= (1 << 7)*k*r:
            stopped[path] += 1
            weight += k
        else:
            verify(len(path) < 2, "tree exceeds test depth", path)
            stack.extend((path+(u,), k*K[u], r*R[u]) for u, _ in nodes)

    # Check the typed paths consumed by the grouped coefficient contraction.
    expected = {(2,): multiplicity[2]}
    expected.update({(u,v): multiplicity[u]*multiplicity[v]
                     for u in (0,1) for v in range(3)})
    verify(stopped == expected, "wrong stopped paths", stopped)
    by_depth = Counter()
    for path, count in stopped.items():
        by_depth[len(path)] += count
    verify(by_depth == {1: 35, 2: 506} and sum(by_depth.values()) == 541,
           "wrong leaf counts", by_depth)
    verify(weight == 4285, "wrong history weight", weight)
    return stopped, by_depth, weight


def two_levels():
    stopped, by_depth, weight = count_leaves()
    # signed_maps already sums the node choices within each type. Each
    # stopped type sequence therefore enters the contraction exactly once.
    a = [Counter() for _ in range(3)]
    for (u,s,l,r),row in signed_maps().items():
        a[u].update(row)
    levels=[[(idx,v) for idx,v in row.items() if v] for row in a]
    out=Counter()
    for path in stopped:
        u = path[0]
        short = len(path) == 1
        pieces = [((0,0,0,0),den)] if short else levels[path[1]]
        block = 200 // size**len(path)
        for f,c in levels[u]:
            for g,d in pieces:
                head=f if short else tuple(i*size+j for i,j in zip(f,g))
                for i,j in product(range(block),repeat=2):
                    key=tuple(x*block+y for x,y in zip(head,(i,j,j,i)))
                    if max(key)<128:
                        out[key]+=c*d
    verify({i:v for i,v in out.items() if v}==
           {(i,j,j,i):den**2 for i,j in product(range(128),repeat=2)})
    print(f"formal leaves {sum(by_depth.values())} (depth 1: {by_depth[1]}, "
          f"depth 2: {by_depth[2]}), history weight {weight}")
    print("grouped coefficient check, 128 -> 200 -> 128, exact")


def histories_and_inverse():
    # Their roles do not overlap. The padding operation does not access
    # a true opposite anchor. Keep spurious decoded words, including any
    # false tag that survives the middle test, until the end of the sum.
    # The degree-one incidence inverse on 6 points is J/5 - I.
    S=(0,2,3)
    errors=0
    for actual in range(6):
        net=Counter()
        for word in range(6):
            if actual==word:
                continue
            for guess in range(6):
                for left,right in product(S,repeat=2):
                    ac=guess+left
                    ce=actual+3-right
                    twice=ac+ce-3
                    if twice%2 or not 0<=twice//2<6 or ac-twice//2 not in S:
                        continue
                    errors += actual!=guess
                    net[guess,twice//2,left,right] += 1-5*(word==guess)
        verify({k:v for k,v in net.items() if v} ==
               {(actual,actual,i,i):5 for i in S})
    verify(errors>0)
    print("padding: cancelled wrong decoded/guessed contributions",errors)


def external():
    # Independent interpolation via integer-scaled moments, including
    # odd/even V and Delta and the endpoint ell=2r. Denominators are
    # products of node differences. Binary node codes vary with the word.
    from fractions import Fraction
    def weight(nodes,x,h):
        c=[1]
        divider=1
        for v in nodes:
            if x==v:
                continue
            divider *= (x-v)
            c=[s-v*t for s,t in zip([0]+c,c+[0])]
        return Fraction(c[h-1],divider)
    for ell,r in [(4,2),(5,2),(6,2),(7,2)]:
        masks=sets(ell,r)
        xs=[1+v for v in masks]
        V=len(xs)
        delta=comb(ell-r,r)
        A,B=(V+1)//2,(delta+1)//2
        paths=[]
        for x in xs:
            ys=[2+v for v in masks if not v&(x-1)]
            wx=weight(xs,x,A)
            for y in ys:
                paths.append((x,y,wx*weight(ys,y,B)))
        verify(len(paths)==V*delta)
        for a,b in product(range(2*A-1),range(2*B-1)):
            v=sum(s*x**a*y**b for x,y,s in paths)
            verify(v==int((a,b)==(A-1,B-1)))
        print("external ell,r,edges,heads-per-wire after mirror",ell,r,len(paths),A*B)


def independent_polarization():
    # Different test of the P=10 algebra: on two variables set one coordinate
    # to 1 at each party, then use a complete 11^4 Cartesian interpolation grid.
    # The full number of variables follows by simplex unisolvence, not testing.
    c=(528579161353,-764217765100,276225590475,-44373787200,
       4009616100,-231853104,9305100,-273600,6075,-100,1)
    for P,coeff in [(1,(-1,1)),(2,(3,-4,1)),(10,c)]:
        for i in range(P+1):
            verify(sum(coeff[u]*comb(u,i)**2 for u in range(i,P+1))==int(i==P))
    grid=range(-5,6)
    nodes=list(product(grid,repeat=2))
    result=Counter()
    for u in range(11):
        m=2*u
        div=m**m*factorial(m)
        # Use falling factorial Lagrange at the integer compositions of m.
        AB={k:[((k+(m-k)*a)*(k+(m-k)*b))**u for a,b in nodes]
            for k in range(m+1)}
        for d,e in nodes:
            # [z^u] at (1,d) + z(1,e), by multiplying scalar linear factors.
            weights=[]
            for k in range(m+1):
                poly=[1]
                for x,y,times in [(1,1,k),(d,e,m-k)]:
                    for v in range(times):
                        s,t=m*x-v*(1+d),m*y-v*(1+e)
                        poly=[s*j+t*i for i,j in zip([0]+poly,poly+[0])]
                weights.append(comb(m,k)*poly[u])
            for w,(a,b) in enumerate(nodes):
                v=sum(weights[k]*AB[k][w] for k in range(m+1))
                verify(v%div==0)
                S=(1+a*d)*(1+b*e)
                T=(1+a*e)*(1+b*d)
                x=v//div
                verify(x==sum(comb(u,i)**2*T**i*S**(u-i) for i in range(u+1)))
                result[a,b,d,e]+=c[u]*x*S**(10-u)
    for a,b,d,e in product(grid,repeat=4):
        verify(result[a,b,d,e]==((1+a*e)*(1+b*d))**10)
    print("P=10 binary interpolation grid 14641 points, all 11 polarizations exact")


def rounded():
    # r in the symmetric construction equals 2(z_h+z_i). Test the old
    # endpoint rule and the even repair for minimum, midpoint and maximum.
    previous_bad=0
    checked=0
    for ell in range(1,1025):
        previous_bad+=(ell//2)%2
        for num,denom in [(1,3),(5,12),(1,2)]:
            r=2*((ell*num)//(2*denom))
            verify(0<=num*ell-r*denom<2*denom)
            for holes in [ell//2,ell-ell//2]:
                verify(r<=holes and r%2==0)
            checked+=1
    verify(previous_bad==512)
    print("old odd endpoint counts:",previous_bad,"/ 1024; repaired cases",checked)


if __name__ == "__main__":
    rounded()
    independent_polarization()
    contract()
    two_levels()
    histories_and_inverse()
    external()
    print("PASS R67 local")
