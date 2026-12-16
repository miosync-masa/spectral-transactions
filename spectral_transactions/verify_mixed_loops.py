"""A second construction using every overlapping route, including cancellations.
Run from the directory containing verify_mixed_trace.py, Python >=3.10.
All small matrices are exact integer matrices in SL(2). Control amplitudes
are rational. Loop checks are on the common 2 by 2 residual sectors only.
"""
from collections import defaultdict, deque
from fractions import Fraction
from itertools import product, combinations
from math import comb
from verify_mixed_trace import CERT, check, words

I=(1,0,0,1)


def mul(A,B):
    a,b,c,d=A
    e,f,g,h=B
    return (a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h)


def inv(A):
    a,b,c,d=A
    check(a*d-b*c==1)
    return d,-b,-c,a


def product4(M,N):
    # (G,H,R,S) acts by X -> (G x H) X (R x S), up to a scalar.
    return (mul(M[0],N[0]),mul(M[1],N[1]),mul(N[2],M[2]),mul(N[3],M[3]))


def reverse(M):
    return tuple(inv(A) for A in M)


def test_projective(A,B):
    # Proportional determinant-one integer matrices can differ only by a sign.
    U,V=mul(A,B),mul(B,A)
    return U!=V and U!=tuple(-x for x in V)


def gates(b,w):
    a,c=1+(2*b+3*w+b*w)%11,1+(3*b+2*w*w)%13
    return (1+a*c,a,c,1)


def loops(edges):
    graph=defaultdict(list)
    for i,(x,y,M) in enumerate(edges):
        graph[x].append((y,M,i))
        graph[y].append((x,reverse(M),i))
    seen=set()
    allcycles=0
    certificate=None
    for start in sorted(graph):
        if start in seen:
            continue
        seen.add(start)
        path={start:(I,)*4}
        queue=deque([start])
        taken=set()
        closed=[]
        while queue:
            x=queue.popleft()
            for y,M,i in graph[x]:
                if i in taken:
                    continue
                taken.add(i)
                P=product4(M,path[x])
                if y not in path:
                    path[y]=P
                    seen.add(y)
                    queue.append(y)
                else:
                    closed.append((i,product4(reverse(path[y]),P)))
        allcycles+=len(closed)
        for (i,M),(j,N) in combinations(closed,2):
            if all(test_projective(A,B) for A,B in zip(M,N)):
                if certificate is None:
                    certificate=(start,i,j)
                break
    check(certificate is not None)
    print("  independent graph cycles",allcycles,
          "common root and chord indices",certificate)
    print("  projectively noncommuting in all four SL(2) factors")


def audit(n,m,branches):
    V=words(n,m)
    colors=words(n,2*m)
    index={p:i for i,p in enumerate(V)}
    L=2**(n+1)
    h=L//len(V)
    T=(L+h-1)//h
    check(L-(T-1)*h>=2)
    routes=defaultdict(list)
    for b,(P,Q,ids) in enumerate(branches):
        for c in (ids or range(len(colors))):
            U=colors[c]
            for p,z in product(range(len(V)),repeat=2):
                if V[p]&V[z] or not (V[p]<=U and V[z]<=U):
                    continue
                check(index[U-V[p]]==z and index[U-V[z]]==p)
                routes[P[p],Q[z]].append((b,c,p,z))
    check(len(routes)==T*T)
    network=[]
    singles=set()
    fixed=set()
    distorted=set()
    fixed_full=set()
    off_pairs=0
    for (a,d),paths in sorted(routes.items()):
        mult=len(paths)
        if mult==1:
            singles.add(paths[0][0])
        weight=Fraction(1,mult)
        ra,rd=min(h,L-a*h),min(h,L-d*h)
        # In residual coordinates entries >=2 are acted on by identity.
        # Enumerate the local C->(E,A) and C->(D,B) products including
        # all off-diagonal positions in each output block.
        aggregate=defaultdict(Fraction)
        def entry(G,i,j):
            return G[2*i+j] if i<2 and j<2 else int(i==j)
        for rank,(b,c,p,z) in enumerate(paths):
            delta=2*rank-(mult-1)
            if mult==1:
                fixed.add((b,c))
                if ra==h and rd==h:
                    fixed_full.add((b,c))
            elif delta:
                distorted.add((b,c))
            G,H=gates(b,p),gates(b+2,z)
            W=(1,delta,0,1)
            E=mul(W,inv(G))   # actual E also carries weight
            D=inv(H)
            check(mul(E,G)==W and mul(D,H)==I)
            network.append(((0,a,d),(1,b,c),(G,H,E,D)))
            # A=G^T, B=H^T, each truncated only after the active 2 rows.
            left=[(e,i,sum(entry(E,e,k)*entry(G,k,i) for k in range(h)))
                  for e,i in product(range(ra),repeat=2)]
            right=[(f,j,sum(entry(D,f,k)*entry(H,k,j) for k in range(h)))
                   for f,j in product(range(rd),repeat=2)]
            for e,i,v in left:
                if not v:
                    continue
                for f,j,u in right:
                    if not u:
                        continue
                    aggregate[e,f,i,j]+=weight*v*u
                    if e!=i or f!=j:
                        off_pairs+=1
        check(all(v==int((e,f)==(i,j)) for (e,f,i,j),v in aggregate.items()))
        check(sum(aggregate.values())==ra*rd)
    check(singles==set(range(len(branches))) and off_pairs>0)
    check(fixed_full & distorted)
    witness=min(fixed_full & distorted)
    print("  forced color nodes",len(fixed),"full",len(fixed_full),
          "full with forced error",len(fixed_full & distorted))
    print("  witness (b,color)",witness, "heads and multiplicities",
          [(pair,len(paths),2*i-(len(paths)-1)) for pair,paths in sorted(routes.items())
           for i,(b,c,p,z) in enumerate(paths) if (b,c)==witness])
    print("n,m",n,m,"live routes",len(network),"common-sector size",4,
          "off-diagonal contributions before cancellation",off_pairs)
    loops(network)


if __name__=="__main__":
    for (n,m),branches in CERT.items():
        audit(n,m,branches)
    print("PASS")
