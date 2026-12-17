#!/usr/bin/env python3
"""Five-party recovery with mismatched tags (SGTT R53 candidate).

The small test implements the five maps on basis indices. No comparison of
the actual and predicted word tags is available to C. All signed sums use
integers. The large test is a port-count calculation only.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from fractions import Fraction
from math import comb, log2, prod, isqrt
from functools import lru_cache

def check(x, reason="invariant failed"):
    if not x:
        raise ArithmeticError(reason)

def subsets(x,k):
    return [sum(t) for t in combinations([1<<i for i in range(x.bit_length()) if x>>i&1],k)]

def all_subsets(x):
    return [s for k in range(x.bit_count()+1) for s in subsets(x,k)]

def parity(k):
    return 1 if k%2==0 else -1

def rank(mat):
    a=[list(map(Fraction,row)) for row in mat]
    k=0
    for c in range(len(a[0])):
        i=next((i for i in range(k,len(a)) if a[i][c]),None)
        if i is None: continue
        a[k],a[i]=a[i],a[k]
        for j in range(k+1,len(a)):
            if a[j][c]:
                s=a[j][c]/a[k][c]
                a[j]=[x-s*y for x,y in zip(a[j],a[k])]
        k+=1
    return k

def basic():
    for a in range(1,8):
        for b in range(1,7):
            for i,j in product(range(a+1),range(b+1)):
                s=sum(comb(i,k)*comb(j,l)*parity(k+l)
                      for k in range(i+1) for l in range(j+1))
                check(2*s-1==parity(bool(i+j)))
    for n,p,h in [(5,1,1),(6,2,1),(7,3,2),(8,3,3)]:
        ps=subsets((1<<n)-1,p); hs=subsets((1<<n)-1,h)
        mat=[[int((x&y)==0) for y in hs] for x in ps]
        r=rank(mat); check(r==comb(n,h))
        print("disjointness rank",n,p,h,r)

# One asymmetric cell, n=15, m=5, q=1 seed point chosen in Y.
# J1 and J2 carry (2,3) and (3,1) input points respectively.
# A retains its word. B deletes the three points of J1 and the seed,
# and fills Y. The two residual wires have width 2 in this computation.
J1=63
J2=31<<6
Y=15<<11
P1=subsets(J1,2); P2=subsets(J2,3)
Z1=subsets(J1,3); Z2=subsets(J2,1)
seeds=subsets(Y,1)
indices=range(2)
unit=((1,0,0,0),(0,1,0,0))
marker=(31,31<<5) # legal flag outside this cell
def tag(i):
    return tuple(i>>a&1 for a in range(4))
def send(t,i,right):
    return tuple(x+1-y if right else x+y for x,y in zip(tag(t),unit[i]))

@lru_cache(None)
def read(u,v):
    # Return a public score and a decoded label, including invalid ones.
    score=4-sum((a-b+1)**2 for a,b in zip(u,v))
    twice=[a+b-1 for a,b in zip(u,v)]
    t=sum((a//2)<<i for i,a in enumerate(twice)) if all(a in (0,2) for a in twice) else -1
    return score,t

def A(p,i):
    return (p,i),send(P1.index(p&J1),i,False)
def B(z,j):
    return ((z&J2)|Y,j),send(Z2.index(z&J2),j,False)

@lru_cache(None)
def D(p,jd):
    ports=[]
    for h2 in subsets(J2^ (p&J2),1):
        pred=J2^((p&J2)|h2)
        v=send(Z2.index(pred),jd,True)
        for r1 in [0]+subsets(p&J1,1):
            ports.append((h2,r1,v))
    return ports

@lru_cache(None)
def E(z,ie):
    ports=[]
    seed=seeds.index(z&Y)
    for h1 in subsets(J1^(z&J1),1):
        pred=J1^((z&J1)|h1)
        v=send(P1.index(pred),ie,True)
        for r2 in [0]+subsets(z&J2,1):
            ports.append((h1,r2,v,seed))
    return ports

@lru_cache(None)
def central(ac,bc,cd,ce):
    h2,r1,vd=cd
    h1,r2,ve,seed=ce
    # Incidence in the expansion, never an equality test on tags.
    if r1&~h1 or r2&~h2: return None
    a,b=seed//2,seed%2
    score1,t1=read(ac,ve)
    score2,t2=read(bc,vd)
    wrong_wire=int(score1+score2!=0)
    degree=r1.bit_count()+r2.bit_count()
    weight=(1 if not degree else 2*a*parity(degree))*parity(b*wrong_wire)
    flag=marker
    if 0<=t1<len(P1) and 0<=t2<len(Z2) and not (P1[t1]&h1 or Z2[t2]&h2):
        flag=(P1[t1]|(J2^(Z2[t2]|h2)),Y|Z2[t2])
    return flag,weight,wrong_wire

def norm2(table):
    return sum(a*a for a in table.values())
def compact(table):
    return {k:v for k,v in table.items() if v}
def visible_entropy(rows,key):
    freq=Counter(key(v) for v in rows)
    return sum(c*log2(c) for c in freq.values())/len(rows),max(freq.values())

@lru_cache(None)
def dense_end(universe,word,bound):
    # End D or E. Knows the word only. Use a common integer denominator.
    idx=[s for k in range(bound+1) for s in subsets(universe,k)]
    support=[int(not (s&~word)) for s in idx]
    den=1+2*len(idx)
    num=[den*v-2*sum(support) for v in support]
    check(all(num))
    return den,tuple(zip(idx,num))

@lru_cache(None)
def dense_center(h1,h2,r1,r2,lam):
    # Knows both holes, neither word. No rejection, even off incidence.
    base=(2+int(r1==0))*(2+int(r2==0))
    incl=int(not (r1&~h1 or r2&~h2))*parity(r1.bit_count()+r2.bit_count())
    return base if not lam else 2*incl-base

@lru_cache(None)
def dense_sign(p1,z2,h1,h2,lam):
    den1,Dtab=dense_end(J1,p1,1)
    den2,Etab=dense_end(J2,z2,1)
    num=0
    for (r1,u),(r2,v) in product(Dtab,Etab):
        term=u*v*dense_center(h1,h2,r1,r2,lam)
        check(term!=0)
        num+=term
    den=den1*den2
    check(abs(num)==den)
    return num//den,len(Dtab)*len(Etab)

@lru_cache(None)
def layer_end(universe,word,holes):
    # Only the top layer. Every local coefficient is positive, 1 or 2.
    coeffs=tuple((r,1+int(not (word&r))) for r in subsets(universe,holes))
    m=universe.bit_count()
    Z=comb(m,holes)+comb(m-word.bit_count(),holes)
    check(sum(v for r,v in coeffs)==Z)
    return Z,coeffs

def layer_center(Z1,Z2,h1,h2,r1,r2,lam):
    # Integer numerator. Only the public sizes and four received labels.
    return 2*(Z1*int(r1==h1)-1)*(Z2*int(r2==h2)-1)-1 if lam else 1

@lru_cache(None)
def layer_sign(p1,z2,h1,h2,lam):
    c,ds=layer_end(J1,p1,1)
    d,es=layer_end(J2,z2,1)
    num=0
    for (r1,u),(r2,v) in product(ds,es):
        term=u*v*layer_center(c,d,h1,h2,r1,r2,lam)
        check(term!=0)
        num+=term
    check(abs(num)==c*d)
    return num//(c*d),len(ds)*len(es)

def dense_general_test():
    # Exhaust the two one-sided identities also for holes larger than 1.
    for n in range(3,9):
        J=(1<<n)-1
        for s in range(1,min(n//2,3)+1):
            for p in subsets(J,n//2):
                den,tab=dense_end(J,p,s)
                check(sum(x*(2+int(r==0)) for r,x in tab)==den)
                c,layer=layer_end(J,p,s)
                for h in subsets(J,s):
                    value=sum(x*parity(r.bit_count()) for r,x in tab if not (r&~h))
                    check(value==den*int(not (p&h)))
                    value=sum(x*(c*int(r==h)-1) for r,x in layer)
                    check(value==c*int(not (p&h)))

def small():
    L=2**16
    check(J1|J2|Y==2**15-1)
    # Rectangular packing includes unused slots.
    check(3**4 * max(1,5*7,6*6*4)<=L)
    flags={(p1|p2,Y|z2) for p1,p2,z2 in product(P1,P2,Z2) if not p2&z2}
    check(len(flags)==300 and marker not in flags and not marker[0]&marker[1])
    check(all(not x&y and x.bit_count()==y.bit_count()==5 for x,y in flags))
    G=4 # z1 completions per flag before selecting one of four seeds
    scale=4*G
    target={(x,i,y,j,(x,y),j,i):scale for (x,y),i,j in product(flags,indices,indices)}
    totals=[Counter() for _ in range(4)]
    by_z=defaultdict(Counter)
    wrong_terms=Counter()
    tag_only=[Counter() for _ in range(4)]
    wrong_by_z=defaultdict(Counter)
    witnesses={}
    # Keeping just the two seed bits in a mask implements a sign ablation.
    raw=wrong=diag_wrong=dense_count=dense_wrong=layer_count=layer_wrong=0
    true_ports=set()
    false_ports=Counter()
    for p1,p2,z1,z2 in product(P1,P2,Z1,Z2):
        p=p1|p2
        if p&(z1|z2): continue
        for s,seedpt in enumerate(seeds):
            z=z1|z2|seedpt
            for i,j,jd,ie in product(indices,repeat=4):
                (x,_),ac=A(p,i)
                (y,_),bc=B(z,j)
                internal=Counter()
                for cd,ce in product(D(p,jd),E(z,ie)):
                    res=central(ac,bc,cd,ce)
                    if res is None: continue
                    flag,amp,wire=res
                    h2=cd[0]; h1=ce[0]
                    mismatch=bool(p1&h1 or z2&h2)
                    check(bool(p1!=(J1^(z1|h1)) or z2!=(J2^(p2|h2)))==mismatch)
                    internal[h1,h2,flag,wire]+=amp
                    if amp and flag==(x,y) and i==ie and j==jd:
                        check(not mismatch and cd[1]==ce[1]==0)
                        true_ports.add((ac,bc,cd,ce))
                        witnesses.setdefault((x,y),(p,z,x,y,h1,h2,s))
                    if amp and mismatch and cd[1]==ce[1]==0 and flag!=marker:
                        false_ports[ac,bc,cd,ce]+=1
                check(len(internal)==6)
                for (h1,h2,flag,wire),amp in internal.items():
                    bad=int(bool(p1&h1 or z2&h2))
                    key=x,i,y,j,flag,jd,ie
                    check(abs(amp)==1)
                    check(amp==parity((s//2)*bad+(s%2)*wire))
                    signed,terms=dense_sign(p1,z2,h1,h2,s//2)
                    check(signed*parity((s%2)*wire)==amp)
                    dense_count+=terms
                    dense_wrong+=terms*bad
                    signed,terms=layer_sign(p1,z2,h1,h2,s//2)
                    check(signed*parity((s%2)*wire)==amp)
                    layer_count+=terms
                    layer_wrong+=terms*bad
                    if not bad:
                        check(wire==int(i!=ie or j!=jd))
                    if i==ie and j==jd:
                        check((flag==(x,y))==bool(not bad))
                    totals[s][key]+=amp
                    by_z[z][key]+=amp
                    raw+=1
                    if bad:
                        wrong+=1
                        diag_wrong+=int(i==ie and j==jd)
                        wrong_terms[key]+=amp
                        tag_only[s][key]+=amp
                        wrong_by_z[z][key]+=amp
    check(compact(wrong_terms)=={})
    final=Counter()
    for v in totals: final.update(v)
    check(compact(final)==target)
    check(raw==460800 and wrong==384000)
    check(len(witnesses)==len(flags))
    print("cell flags",len(flags),"target entries",len(target),"residual width",2)
    print("seed paths after internal sum",raw,"mismatched",wrong,"diagonal wire mismatches",diag_wrong)
    print("wrong paths after seed summation",len(compact(wrong_terms)))
    check(dense_count==42*raw and dense_wrong==42*wrong)
    print("dense form: all raw terms nonzero",dense_count,"mismatched",dense_wrong)
    check(layer_count==30*raw and layer_wrong==30*wrong)
    print("one layer: all raw terms nonzero",layer_count,"mismatched",layer_wrong)
    shared=true_ports.intersection(false_ports)
    check(shared)
    print("identical C inputs on correct and mismatched paths",
          len(shared),"ports,",sum(false_ports[key] for key in shared),"mismatched uses")
    check(norm2(tag_only[0])>0 and all(v for v in tag_only))
    for keep in (0,1,2,3):
        # keep bit 2 for tag sign, bit 1 for wire sign
        drop=Counter()
        for s in range(4): drop.update(totals[s&keep])
        check(all(drop[t]==scale for t in target))
        drop.subtract(target)
        print("sign mask",keep,"off-support",len(compact(drop)),"relative squared error",
              Fraction(norm2(drop),norm2(target)))
        check((norm2(drop)==0)==(keep==3))
    basis=[]
    for key in final:
        row=[v[key] for v in totals]
        if rank(basis+[row])>len(basis): basis.append(row)
        if len(basis)==4: break
    check(len(basis)==4)
    print("seed tensors jointly independent; rank 4")
    energy=Fraction(sum(norm2(v) for v in by_z.values()),norm2(target))
    err_energy=Fraction(sum(norm2(v) for v in wrong_by_z.values()),norm2(target))
    check(energy>=Fraction(6*4,4**2*4) and err_energy>0)
    print("cell energy grouped by z",energy,"mismatched part alone",err_energy)
    # Every possible witness has gamma=h2 and epsilon=(h1,s), with both
    # inclusion-exclusion indices empty. T stores z1, S stores p.
    rows=list(witnesses.values())
    values=[visible_entropy(rows,key) for key in
            (lambda v:(v[3],v[1]|v[3],v[5]),lambda v:(v[2],v[0]|v[2],v[4],v[6]))]
    print("first witness entropies and maximum fibers A*,B*",values)
    # In the single-layer realization, R1=H1 and R2=H2 also gives a
    # nonzero path. This is a choice of witness, not a local selection rule.
    for p,z,x,y,h1,h2,s in rows:
        c,ds=layer_end(J1,p&J1,1)
        d,es=layer_end(J2,z&J2,1)
        check(dict(ds)[h1]*dict(es)[h2]*layer_center(c,d,h1,h2,h1,h2,s//2)!=0)
        check(J1^((z&J1)|h1)==p&J1 and J2^((p&J2)|h2)==z&J2)
    revealed=[visible_entropy(rows,key) for key in
              (lambda v:(v[3],v[1]|v[3],v[5],v[4]),
               lambda v:(v[2],v[0]|v[2],v[4],v[5],v[6]))]
    check(revealed==[(0.0,1),(0.0,1)])
    print("one layer, witnesses with R1=H1 and R2=H2",revealed)

def shared_columns():
    # A second encoding on the same cell: one unit vector for every word.
    # For each mismatched guess, exhibit an identical input column of C
    # having nonzero weight on a correct route. R1=R2=empty on that column.
    def packet(t,u,i,e):
        # Sorted pair = sum of two one-hot vectors, second tuple = difference
        return tuple(sorted((t,i))), (u,e) if u!=e else ()
    for v,cap1,cap2 in [(15,1,144),(5,1,35)]:
        check(max(cap1*v*(v+1)//2,cap2*(v*(v-1)+1))<=65536)
    count=0
    for p1,p2,z1,z2 in product(P1,P2,Z1,Z2):
        if (p1|p2)&(z1|z2): continue
        for h1,h2 in product(subsets(J1^z1,1),subsets(J2^p2,1)):
            q1=J1^(z1|h1); q2=J2^(p2|h2)
            if q1==p1 and q2==z2: continue
            check(not (q1|p2)&(z1|q2))
            check(packet(p1,q1,q1,p1)==packet(q1,q1,p1,p1))
            check(packet(z2,q2,q2,z2)==packet(q2,q2,z2,z2))
            check((q1|p2,q2|Y)!=(p1|p2,z2|Y))
            count+=1
    check(count==6000)
    print("unit-vector version, mismatched guesses admitting an exact C-column collision",count)

def cover():
    # For each Y of size four, relabel the eleven remaining points by 0..10.
    # Cover (x,y2) with |x|=5, |y2|=1 and x,y2 disjoint.
    full=(1<<11)-1
    targets={(x,i) for x in subsets(full,5) for i in subsets(full^x,1)}
    cells=[]
    for half in subsets(full,5):
        cell={(x,i) for x,i in targets if half&i and (x&half).bit_count()==3}
        check(len(cell)==300)
        cells.append(cell)
    uncovered=set(targets)
    cover_count=Counter()
    used=0
    while uncovered:
        picked=max(cells,key=lambda c:len(c&uncovered))
        check(bool(picked&uncovered))
        uncovered-=picked
        used+=1
        cover_count.update(picked)
    # 5 choices of Y in each y. For a given choice C weights by the
    # reciprocal of 5 times local multiplicity. No need to enumerate Y.
    check(len(targets)==2772 and len(cover_count)==len(targets))
    for k in cover_count.values():
        check(5*sum((Fraction(1,5*k) for _ in range(k)), Fraction())==1)
    L=2**16
    check([2*i+j for i in range(L//2) for j in range(2)]==list(range(L)))
    count=comb(15,4)*used
    flags=comb(15,4)*len(targets)//5
    check(flags==comb(15,5)*comb(10,5))
    print("n=15 cover by symmetry, split count",used,"cells",count,
          "flags",flags,"k for width 2",count*(L//2)**2)


def capacity():
    # Symmetric family. Integers all the way through the bounds.
    n,m,r=1000000,495000,3624
    ell=n-2*m
    a=m//2; w=ell//2-r
    J=m+w
    def partial(n,k):
        v=s=1
        for i in range(k):
            v=v*(n-i)//(i+1)
            s+=v
        return s
    L=1<<(n+1)
    HA=comb(a,r); HB=comb(a-1,r-1)
    HD=comb(J,w)*partial(J,w+1)
    HE=4*comb(J,w+1)*partial(J,w)
    single=comb(J,w)*comb(J,w+1)
    check(single<=HD and 4*single<=HE)
    F=L//max(HA,HB,HD,HE)
    # Mixed radices. A digit of width q uses q-1 bits for a tag/offset.
    bits=F.bit_length()-1
    b=isqrt(2*bits)
    qmax=(bits+b-1)//b
    layer=(1<<(bits-b))//(1+b*(1<<(2*qmax)))
    V=1<<(layer.bit_length()-1)
    check((1<<bits)<=F and V>=comb(J,a) and not L%V)
    G=comb(r+w,r-1)*comb(r+w,r)
    D1=comb(a+w+1,w+1); D2=comb(a+w,w)
    # p(split)=C(m-r,a)^2 C(ell,w+r) / C(2J,J).
    # Start at the middle layer, then take r/2 consecutive ratios,
    # each at least (a-r+1)/a. Lower-bound each middle layer by its mean.
    # p(pads)=C(m,r)^2/(C(n,r) C(n-r,r)).
    check(r%2==0)
    den=comb(m,r)**2*(a-r+1)**r
    num=comb(n,r)*comb(n-r,r)*(m-r+1)**2*(ell+1)*a**r
    P=((2*n+1)*num+den-1)//den
    k=P*(L//V)**2
    d=comb(n-m,m)
    lowerA=D1//G
    lowerB=D2//(4*G)
    en=(D1*D2-1)*V**2//(16*G*P**2)
    check(min(lowerA,lowerB,en)>0 and k<d)
    print("capacity only n",n,"r",r,"log2(V)",V.bit_length()-1,
          "log2(k) upper",k.bit_length(),"floor log2 d",d.bit_length()-1)
    print("entropy lower bounds in bits",lowerA.bit_length()-1,lowerB.bit_length()-1,
          "floor lower bound on log2 mismatch energy",en.bit_length()-1)


if __name__=="__main__":
    basic()
    dense_general_test()
    small()
    shared_columns()
    cover()
    capacity()
    print("PASS")
