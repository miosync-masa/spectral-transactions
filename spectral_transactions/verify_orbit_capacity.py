"""Exact finite checks for the SGTT orbit and Hamming-radius analysis.

Run alongside verify_joint_return.py with Python >= 3.10. No dependencies.
The large-n examples certify bounds using integers, not large tensor runs.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb

from verify_joint_return import at_d, at_e, branches, check, heads, rank


def matrices(lam):
    # Leave the orthogonal common flag and two residual identities implicit.
    correct = defaultdict(Counter)
    wrong = defaultdict(Counter)
    mass = F(0)
    for b, colors in branches(2):
        for p,z in product(range(4),repeat=2):
            if p == z:
                continue
            a,c = heads(2,b,p,z)
            for col in colors:
                for d,x in at_d(2,b,p,col):
                    for e,y in at_e(2,b,z,col):
                        if (a,c)==(e,d):
                            v=x*y
                            correct[a,c][p,z]+=v
                        else:
                            # Rescale the extra D or E path. Every wrong
                            # route contains exactly one such extra factor.
                            v=lam*x*y
                            wrong[a,c,e,d][p,z]+=v
                        mass+=v*v
    check(len(correct)==16 and all(sum(v.values())==1 for v in correct.values()))
    check(all(sum(v.values())==0 for v in wrong.values()))
    return list(correct.values()),list(wrong.values()),mass/16


def gram(rows, keys):
    return [[sum(row[a]*row[b] for row in rows) for b in keys] for a in keys]


def columns_and_spectrum(rows, keys, scale, expected):
    mat=gram(rows,keys)
    n=len(keys)
    check(all(sum(row)==0 for row in mat))
    if scale==0:
        check(not any(any(row) for row in mat))
        return
    # Real symmetric. Verify that each eigenspace has the claimed
    # dimension by exact rational elimination at each candidate eigenvalue.
    for eigenvalue, multiplicity in expected.items():
        shifted=[{j:v-scale*eigenvalue*(i==j) for j,v in enumerate(row)}
                 for i,row in enumerate(mat)]
        check(n-rank(shifted)==multiplicity, eigenvalue, multiplicity)
    check(sum(expected.values())==n)


def components(edges,off):
    adj={e:set() for e in edges}
    for row in off:
        nz=[e for e,v in row.items() if v]
        if nz:
            check(len(nz)==2 and row[nz[0]]==-row[nz[1]])
            u,v=nz
            adj[u].add(v)
            adj[v].add(u)
    left=set(edges)
    groups=[]
    while left:
        start=min(left)
        group={start}
        queue=[start]
        while queue:
            for v in adj[queue.pop()]:
                if v not in group:
                    group.add(v)
                    queue.append(v)
        left-=group
        groups.append(sorted(group))
    return groups


def local_signatures(edges,groups):
    # Exhaustive fourth-root controls modulo the two arbitrary overall
    # scales. They witness all four distinctions. The upper bound for
    # arbitrary nonzero complex products is proved separately.
    profiles=set()
    for ex in product(range(4),repeat=6):
        a=(0,)+ex[:3]
        b=(0,)+ex[3:]
        w={(p,z):(a[p]+b[z])%4 for p,z in edges}
        if all(len({w[e] for e in g})==1 for g in groups):
            profiles.add(tuple(w[e] for e in edges))
    cols=list(zip(*sorted(profiles)))
    for i,u in enumerate(edges):
        for j,v in enumerate(edges):
            check((cols[i]==cols[j])==((sum(u)-sum(v))%4==0))
    check(len(set(cols))==4)
    return len(profiles)


def restrict_rows(rows,allowed):
    return [{e:v for e,v in row.items() if e in allowed} for row in rows]


def local_output_union(n,edges,correct,off,axis,radius):
    # A correct coordinate can be nonzero on ker O_U iff its row does
    # not belong to the row span of O_U. No choice of signs is assumed.
    covered=set()
    memberships=0
    for center in range(1<<n):
        words={i for i in range(n) if ((1<<i)^center).bit_count()<=radius}
        memberships+=len(words)
        allowed={e for e in edges if e[axis] in words}
        left=restrict_rows(off,allowed)
        r=rank(left)
        for j,row in enumerate(restrict_rows(correct,allowed)):
            if rank(left+[row])>r:
                covered.add(j)
    check(memberships==n*sum(comb(n,i) for i in range(radius+1)))
    return len(covered)


def small():
    edges=[(p,z) for p,z in product(range(4),repeat=2) if p!=z]
    for lam in map(F,[0,1,2,-3,F(1,2)]):
        correct,off,energy=matrices(lam)
        groups=components(edges,off)
        check(energy==1+lam**2)
        check(rank(correct)==12 and rank(off)==12-len(groups))
        # Full wires require one common amplitude across all head pairs
        # for each flag. Here every flag has identical head coefficients.
        differences=[{e:row[e]-correct[0][e] for e in edges}
                     for row in correct[1:]]
        full_wires=rank(off+correct)-rank(off+differences)
        check(full_wires==1)
        columns_and_spectrum(off,edges,lam**2,{0:6,2:4,4:2})
        for axis in [0,1]:
            proj=[]
            for row in off:
                grouped=Counter()
                for e,v in row.items():
                    grouped[e[axis]]+=v
                proj.append(grouped)
            columns_and_spectrum(proj,list(range(4)),lam**2,{0:1,4:2,8:1})
            check(sum(v*v for row in proj for v in row.values())==16*lam**2)
        print("lambda",lam,"E",energy,"projected leakage",lam**2,
              "rank O",rank(off),"clean",len(groups),"full wires",full_wires)
        if lam==1:
            check(sorted(map(len,groups))==[1,1,1,1,4,4])
            print("groups",groups)
            print("normalized fourth-root assignments",local_signatures(edges,groups))
            for axis in [0,1]:
                counts=[local_output_union(4,edges,correct,off,axis,r) for r in (0,1)]
                check(counts==[8,16])
                print("axis",axis,"radius 0,1 coverage of 16 heads",counts)
    # A three-term row can have a nonconstant null direction, even with
    # all three entries in one connected component.
    row={0:1,1:1,2:-2}
    check(rank([row])==1)
    check(sum(row[j]*w for j,w in enumerate([1,-1,0]))==0)


def integer_certificate(power,ell,radius):
    # Balls in the full binary cube; their intersection with the word
    # slice can only reduce membership. G corresponds to sigma=3t.
    n=ell<<power
    m=(n-ell)//2
    d=comb(n-m,ell)
    volume=sum(comb(n,i) for i in range(radius+1))
    s=3*ell
    half=ell//2
    check(ell%2==0 and 2*s<=n and ell*n<=2*s*(n-s))
    # 2^(n H(s/n)) >= (n/s)^s. Check the size condition even at k=d.
    check(2*d*d*volume*s**s<=n**s)
    # 2^(a H(h/a)) <= (3a/h)^h since e<3.
    num=(9*s*(n-s))**half
    den=(half*half)**half
    # Upper bound for the union on either side, divided by k.
    fraction=F(2*volume*num,d*den)
    lower=(fraction.denominator+fraction.numerator-1)//fraction.numerator
    check(lower<=d)
    if power==16:
        check(lower==2197)
    if power==20:
        check((1<<20)*fraction < F(1,1<<55))
        check((1<<20)*fraction + F(1,radius+2) < F(56,1000))
    print("n",n,"m",m,"ell",ell,"radius",radius,
          "k lower if these sectors cover T",lower)


def radius_check():
    # Every connected family under single-element swaps fits in a ball
    # of radius (#words-1) in the ambient binary cube.
    words=[w for w in range(1<<5) if w.bit_count()==2]
    count=0
    for mask in range(1,1<<len(words)):
        vs={w for i,w in enumerate(words) if mask>>i & 1}
        seen={min(vs)}
        while True:
            nxt=seen|{w for w in vs if any((w^v).bit_count()==2 for v in seen)}
            if nxt==seen:
                break
            seen=nxt
        if seen!=vs:
            continue
        count+=1
        rad=min(max((w^c).bit_count() for w in vs) for c in range(1<<5))
        common=(1<<5)-1
        union=0
        for w in vs:
            common &= w
            union |= w
        check(rad<=min(2-common.bit_count(),union.bit_count()-2)<=len(vs)-1)
    print("connected fixed-weight families checked",count)


if __name__=="__main__":
    small()
    radius_check()
    for power in (16,20,24,32):
        integer_certificate(power,64,16)
    print("PASS")
