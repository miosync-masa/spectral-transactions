"""Two-edge interference for the five-site restriction. Python >=3.10.

All checks use integers and exact arithmetic. A path with Fourier
exponent f contributes sum_b exp(2*pi*i*b*f/M), evaluated as M or 0.
The final factor 1/(2M) is suppressed so that the recorded coefficients
after summing b are twice the actual output coefficients.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import comb, prod


def check(test, *why):
    if not test:
        raise ArithmeticError(why)


def words(n, m):
    return [sum(1 << i for i in c) for c in combinations(range(n), m)]


def greedy(hi):
    # Small tests only. For the asymptotic bound take a Behrend sphere.
    a, seen = [], set()
    for x in range(hi+1):
        if not any(2*y-x in seen for y in a):
            a.append(x)
            seen.add(x)
    check(all(u == v or 2*w != u+v for u,v,w in product(a,repeat=3)))
    return tuple(a)


def intervals(L, ports, N):
    v=greedy(ports-N)
    # Intervals of the same length differ only by the output offset.
    return Counter(v[:min(len(v),L-i)] for i in range(0,L,len(v)))


@lru_cache(None)
def traces(N, ports, offsets, guess, true):
    # C's table is indexed by the two physical wire ends alone.
    top=max(offsets)
    programs={(y+w, y+top-w):y for y in range(N) for w in offsets}
    check(len(programs)==N*len(offsets))
    out=[]
    for i,s in enumerate(offsets):
        u=guess+s
        for j,t in enumerate(offsets):
            e=true+top-t
            check(0<=u<ports and 0<=e<ports)
            if (u,e) in programs:
                out.append((i,j,programs[u,e]))
    return out


def local(q, partner, is_a, route=0):
    # q is p on A, z on B. Both compute the ordering (p,z) locally.
    p,z=(q,partner) if is_a else (partner,q)
    lo,hi=sorted((p,z))
    sign=1 if p==lo else -1
    if is_a:
        return ((lo,1),(hi,sign))
    return (lo,sign) if route else (hi,1)


def fourier_sum(freq, M):
    return M if freq%M == 0 else 0


def check_root_phases(M):
    # Independent exact character sum in a finite field for the small M.
    prime=next(r for r in range(1+M,50000,M)
               if all(r%a for a in range(2,int(r**0.5)+1)))
    root=next(g for g in range(2,prime)
              if pow(g,M,prime)==1 and all(pow(g,s,prime)!=1 for s in range(1,M)))
    for f in range(M):
        check(sum(pow(root,b*f,prime) for b in range(M))%prime==fourier_sum(f,M))


def contraction(n,m):
    W=words(n,m)
    N=len(W)
    L=2**(n+1)
    U=intervals(L,L,N)
    V=intervals(L,L//2,N)
    ell=n-2*m
    holes={h:i for i,h in enumerate(words(n,ell))}
    M=len(holes)
    check_root_phases(M)
    full=(1<<n)-1
    G={p:[z for z in range(N) if not W[p]&W[z]] for p in range(N)}
    label={(p,z):holes[full^W[p]^W[z]] for p in G for z in G[p]}
    d=comb(n-m,m)
    R=N*d
    check(len(label)==R)
    k=M*sum(U.values())*sum(V.values())
    hits=errors=removed=witnesses=0
    for us,nu in U.items():
        for vs,nv in V.items():
            mult=nu*nv
            pairs=len(us)*len(vs)
            def one(p,z):
                out=Counter()
                kills=0
                direct=0
                for zz,pp in product(G[p],G[z]):
                    # AC and CE are joined at C, and so are BC and CD.
                    # The high BC bit is the route bit.
                    ae=traces(N,L,us,zz,z)
                    bd=traces(N,L//2,vs,pp,p)
                    f=label[p,zz]-label[pp,z]
                    bsum=fourier_sum(f,M)
                    check(bool(bsum)==(zz==z and pp==p),"hole equality")
                    for i,ie,z0 in ae:
                        for j,jd,p0 in bd:
                            if W[p0]&W[z0]:
                                continue
                            flag=tuple(sorted((p0,z0)))
                            for route in (0,1):
                                g=flag[::-1] if route else flag
                                y,bb=local(z,pp,False,route)
                                for x,aa in local(p,zz,True):
                                    # The crossed hit forces both guesses
                                    # even in one unsummed frequency copy.
                                    if (x,y)==g==(z,p) and i==ie and j==jd:
                                        check(aa*bb==1 and f==0)
                                        direct+=1
                                    if bsum:
                                        out[x,y,g,i,j,jd,ie]+=aa*bb
                                    else:
                                        kills+=1
                check(direct==pairs,"missing branch witness")
                return out,kills

            for p,z in combinations(range(N),2):
                if z not in G[p]:
                    continue
                left,k0=one(p,z)
                right,k1=one(z,p)
                check(len(left)==len(right)==4*pairs)
                check(left.keys()==right.keys())
                removed+=mult*(k0+k1)
                witnesses+=mult*M*2
                for key,v in left.items():
                    x,y,g,i,j,jd,ie=key
                    check(i==ie and j==jd and g in ((p,z),(z,p)))
                    if (x,y)==g:
                        check(v==right[key]==1)
                        hits+=mult
                    else:
                        check(x==y==g[1] and v==1 and right[key]==-1)
                        errors+=mult
    check(hits==errors==R*L*L)
    check(witnesses==k*R)
    print(f"n={n} m={m} R={R} L={L} M={M} blocks={sum(U.values())}x{sum(V.values())} "
          f"k={k} live={witnesses}/{k*R} hits={hits} errors canceled={errors} "
          f"other paths killed by character sum={removed} J={R//2} radius={m}")
    traces.cache_clear()


def mod_rank(a,prime=1000003):
    a=[[x%prime for x in row] for row in a]
    r=0
    for j in range(len(a[0])):
        found=next((t for t in range(r,len(a)) if a[t][j]),None)
        if found is None:
            continue
        a[found],a[r]=a[r],a[found]
        inv=pow(a[r][j],-1,prime)
        for i in range(r+1,len(a)):
            if a[i][j]:
                c=a[i][j]*inv%prime
                a[i]=[(x-c*y)%prime for x,y in zip(a[i],a[r])]
        r+=1
        if r==len(a):
            break
    return r


def mask_and_ranks(n,m):
    sets=list(combinations(range(n),m))
    N=len(sets)
    mask=[[prod(y-x for x,y in combinations(p+z,2)) for z in sets] for p in sets]
    edges=[(p,z) for p,z in product(range(N),repeat=2) if mask[p][z]]
    R=len(edges)
    M=comb(n,n-2*m)
    dim=comb(2*m,m)
    check(mod_rank(mask)==dim and R==M*dim)
    # Submatrix in the masked (input p, A, D) vs (input z, B, E, C)
    # cut, after leaving off the common invertible L^2 wire factor.
    rows={}
    edge_set=set(edges)
    # Reverse cut: the column (p,A,D,flag) singles out z through
    # the unordered pair. Track one nonzero entry in every (z,B) row.
    reverse_columns={}
    for p,z in edges:
        lo,hi=sorted((p,z))
        for route in (0,1):
            g=(hi,lo) if route else (lo,hi)
            y,bb=local(z,p,False,route)
            col=(p,lo,g)
            check(col not in reverse_columns)
            reverse_columns[col]=(z,y,mask[p][z]*bb)
            for x,aa in local(p,z,True):
                if (p,x) in edge_set and g==(z,y):
                    rows.setdefault((p,x),Counter())[z,y]+=mask[p][z]*aa*bb
    check(len(rows)==R)
    for p,x in edges:
        check(rows[p,x]=={(x,p):mask[p][x]})
    rev={(z,y) for z,y,v in reverse_columns.values() if v}
    check(rev==edge_set|{(z,z) for z in range(N)})
    kmin=(len(rev)+dim-1)//dim
    check(kmin==M+(M+R//N-1)//(R//N))
    # At fixed p, every output A lies in a coordinate-free hyperplane
    # on {p} union its neighbors. Its normal has all coefficients nonzero.
    for p in range(N):
        normal={p:1}
        for x in range(N):
            if (p,x) in edge_set:
                normal[x]=-1 if p<x else 1
        for x in normal:
            if p!=x:
                check(sum(normal[u]*v for u,v in local(p,x,True))==0)
    # +/-1 local controls: all +, flipping p, z or both isolates each
    # unordered edge with weight four. Verify the formula numerically.
    unord=[(p,z) for p,z in edges if p<z]
    check(len(unord)==R//2)
    for p,z in unord:
        for x,y in unord:
            sx=1-2*int(p in (x,y))
            sy=1-2*int(z in (x,y))
            check(1-sx-sy+sx*sy==4*int((p,z)==(x,y)))
    inc=[[int(p==u)-int(z==u) for u in range(N)] for p,z in unord]
    check(mod_rank(inc)==N-1)
    print(f"mask n={n} m={m}: rank={dim} two ranks/L^2={R},{len(rev)} k>={kmin} "
          f"one-side rank={N-1}, paired span={R//2}")


if __name__=="__main__":
    for case in [(3,1),(4,1),(5,2),(6,2)]:
        contraction(*case)
    for case in [(4,1),(5,2),(6,2),(7,3),(8,3),(9,4),(10,4)]:
        mask_and_ranks(*case)
    print("PASS")
