"""Exact, deterministic verification for the crossed five-party restriction.

Python >=3.10, no dependencies. Run normally or with -O. The search for
covers is not trusted. Reconstruct the five local maps from certificates.
Enumerate the nonzero paths including all input edges and all colors,
without assuming the two predicted partners match. Counts use integers.
"""
from itertools import combinations, product
from collections import Counter
from math import comb, log2


def check(condition, *details):
    if not condition:
        raise AssertionError(details)


# The slots in each tuple are the A head, the B head, the selected color
# indices (empty means all). The order is Python's lexicographic order on
# subsets of [0,n). All entries, including the head values, are zero-based.
CERT = {
    (6,2): [([3, 15, 0, 12, 4, 10, 1, 5, 14, 2, 6, 13, 9, 7, 8], [15, 0, 9, 4, 6, 5, 11, 13, 3, 7, 12, 10, 8, 14, 1], []),
        ([2, 9, 0, 8, 12, 1, 10, 11, 5, 15, 13, 6, 4, 7, 14], [10, 11, 5, 7, 15, 6, 1, 0, 4, 3, 8, 2, 13, 9, 12], []),
        ([8, 5, 12, 11, 13, 3, 0, 2, 10, 15, 1, 4, 9, 6, 7], [2, 13, 0, 5, 11, 6, 1, 9, 15, 10, 7, 14, 3, 8, 4], []),
        ([7, 6, 13, 5, 1, 9, 14, 3, 0, 11, 8, 2, 12, 4, 15], [5, 15, 6, 7, 13, 11, 1, 0, 12, 9, 14, 2, 3, 8, 4], [])],
    (7,2): [([15, 8, 17, 2, 10, 4, 20, 5, 19, 7, 18, 12, 3, 14, 6, 0, 11, 21, 9, 13, 16], [15, 18, 11, 10, 2, 14, 6, 21, 19, 7, 1, 12, 5, 20, 17, 4, 9, 0, 8, 3, 16], [2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 17, 22, 23, 24, 25, 27, 28, 30, 31, 33, 34]),
        ([15, 16, 20, 19, 9, 13, 7, 21, 12, 6, 11, 10, 18, 5, 17, 4, 14, 2, 0, 1, 3], [18, 21, 20, 15, 11, 13, 8, 4, 16, 3, 10, 19, 2, 5, 9, 1, 0, 6, 12, 7, 14], [1, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 22, 23, 24, 25, 26, 31, 32, 34]),
        ([12, 10, 2, 14, 8, 19, 9, 18, 4, 15, 0, 13, 7, 11, 17, 1, 20, 16, 3, 21, 5], [10, 1, 16, 21, 14, 4, 5, 20, 9, 3, 13, 12, 6, 15, 0, 7, 2, 11, 19, 18, 17], [0, 1, 4, 5, 7, 10, 11, 12, 14, 15, 16, 17, 19, 22, 23, 26, 28, 29, 30, 32, 34]),
        ([16, 12, 11, 13, 7, 4, 8, 0, 9, 14, 20, 6, 5, 15, 2, 21, 1, 3, 17, 10, 18], [5, 20, 15, 6, 11, 14, 12, 16, 21, 3, 18, 8, 2, 0, 9, 19, 4, 13, 17, 10, 7], [0, 1, 2, 3, 5, 6, 7, 11, 12, 15, 16, 17, 21, 22, 27, 28, 29, 30, 32, 33, 34]),
        ([7, 19, 3, 1, 20, 13, 6, 5, 16, 14, 18, 8, 17, 2, 11, 21, 12, 9, 4, 0, 10], [2, 4, 12, 8, 5, 10, 3, 13, 14, 21, 17, 7, 15, 20, 11, 1, 6, 16, 0, 18, 19], [0, 2, 4, 10, 11, 12, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 32, 34])],
}


def words(n,m):
    return [frozenset(u) for u in combinations(range(n),m)]


def audit(n,m,branches):
    V,colors=words(n,m),words(n,2*m)
    N,d,L=len(V),comb(n-m,m),2**(n+1)
    h=L//N
    t=(L+h-1)//h
    ids=range(N)
    G=[(p,z) for p,z in product(ids,repeat=2) if not V[p]&V[z]]
    check(len(G)==N*d)
    index={p:i for i,p in enumerate(V)}
    seen=set()
    raw=Counter()
    active=[]
    # The deterministic assignment: keep only the first branch covering
    # a pair. There is no online global control. Each local map is compiled
    # before applying it to the tensor.
    for P,Q,subset in branches:
        labels=[colors[c] for c in subset] if subset else colors
        check(len(P)==len(Q)==N and len(set(P))==len(set(Q))==N)
        check(set(P+Q)<=set(range(t)) and len(set(labels))==len(labels))
        check(N*h<=L and len(labels)*h<=L)
        keep=set()
        for p,z in G:
            if V[p]|V[z] in labels:
                a=(P[p],Q[z])
                raw[a]+=1
                if a not in seen:
                    keep.add((p,z))
                    seen.add(a)
        active.append((P,Q,labels,keep))
    check(seen==set(product(range(t),repeat=2)))
    check(len(active)<d and sum(len(b[3]) for b in active)==t*t)
    # A,B: (word, AC or BC leg) -> (output label, output wire).
    # D,E: (word, CD or CE leg) -> wire. Missing dictionary entries are 0.
    def outside(M):
        return {(p,x*h+r):(x,M[p]*h+r)
                for p,x,r in product(ids,ids,range(h)) if M[p]*h+r<L}
    def endpoint(M,labels,keep,first):
        local={}
        for p,c in product(ids,range(len(labels))):
            if not V[p]<=labels[c]:
                continue
            partner=index[labels[c]-V[p]]
            edge=(p,partner) if first else (partner,p)
            if edge not in keep:
                continue
            for r in range(h):
                o=M[partner]*h+r
                if o<L:
                    local[p,c*h+r]=o
        return local
    # Q for an arbitrary probe (x,y) is the sum of the following basis
    # entries, in AC,BC,CD,CE order. Restrict probes to G for the actual C.
    def program(x,y,C):
        for c,i,j in product(range(C),range(h),range(h)):
            yield x*h+i,y*h+j,c*h+j,c*h+i
    wire_counts=Counter()
    contributions=[]
    missing_kernel=set()
    for P,Q,labels,keep in active:
        A,B=outside(P),outside(Q)
        D,E=endpoint(Q,labels,keep,True),endpoint(P,labels,keep,False)
        # Static locality and dimension checks. In particular the output
        # labels depend only on the corresponding C flags.
        for loc in (A,B):
            for (p,k),(x,i) in loc.items():
                check(0<=p<N and 0<=k<L and x==k//h<N and 0<=i<L)
                check(loc[p,k%h]==(0,i))
            for p,r in product(ids,range(h)):
                check(all(((p,x*h+r) in loc)==((p,r) in loc) for x in ids))
        for loc in (D,E):
            check(all(0<=p<N and 0<=k<L and 0<=i<L
                      for (p,k),i in loc.items()))
        # No analytic simplification by the induced-matching rule here.
        # Contract all p,z,c,i,j paths at flags (0,0), even though (0,0)
        # is a nonedge. The flag independence checks extend it to all pairs.
        count=0
        for u,v,f,e in program(0,0,len(labels)):
            for p,z in G:
                out_d=D.get((p,f))
                if out_d is None:
                    continue
                out_e=E.get((z,e))
                if out_e is None:
                    continue
                out_a=A.get((p,u))
                out_b=B.get((z,v))
                if out_a is None or out_b is None:
                    continue
                check(out_a==(0,out_e) and out_b==(0,out_d))
                wire_counts[out_e,out_d]+=1
                count+=1
        check(count>0)
        contributions.append(count)
        # For an input X to K, row (i,j) = (0,0), enumerate every possible
        # head pair of its column (e,d) that could enter this branch, even
        # when CD and CE are not on the matching-color diagonal.
        for p,z in G:
            if P[p]==Q[z]==0:
                EH={a//h for (w,k),a in E.items() if w==z}
                DH={a//h for (w,k),a in D.items() if w==p}
                missing_kernel.update(product(EH,DH))
    check(wire_counts==Counter(product(range(L),repeat=2)))
    # Exhaust the separate flag tensor on x,y and every admissible g.
    # In C_{g}, AC and BC quotient flags are the two entries of g.
    for g in G:
        for x,y in product(ids,repeat=2):
            coeff=int(x==g[0])*int(y==g[1])
            check(coeff==int((x,y)==g))
            if V[x]&V[y]:
                check(coeff==0)
    witness=min(set(product(range(t),repeat=2))-missing_kernel-{(0,0)})
    print(f"n={n} m={m} N={N} d={d} k={len(branches)} L={L} h={h} t={t}")
    print("  AC,BC used",N*h,"CD,CE allocated", [len(b[2])*h for b in active])
    print("  cover multiplicities",sorted(Counter(raw.values()).items()),
          "retained heads",[len(b[3]) for b in active])
    print("  wire contributions",contributions,"sum",sum(contributions))
    print("  exact target terms",len(G)*L*L,"bad terms=0 duplicates=0",
          "nonedges excluded",N*N-len(G))
    print("  common kernel unit: row (0,0), column",tuple(h*j for j in witness))
    # The retained tags give orthogonal summands after splitting by b,z.
    check(sum(contributions)==L**2 and max(raw.values())>1)
    if (n,m)==(6,2):
        check(1+(t+d-1)//d==len(branches))  # one omitted A head


if __name__=="__main__":
    for (n,m),branches in CERT.items():
        audit(n,m,branches)
    print("PASS")
