"""Exact checks for paired diagonal controls in the five-party restriction.

Python >= 3.10, standard library only.  For n=4 contract every wire path.
For larger alphabets check the head identity, with the two residual
identity wires and the common flag factor left symbolic.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product


def check(ok, *info):
    if not ok:
        raise ArithmeticError(info)


def rank(rows):
    # Sparse exact rational elimination. Rows are maps column -> coefficient.
    basis = {}
    for row in rows:
        r = {k: F(v) for k,v in row.items() if v}
        while r:
            i = min(r)
            if i not in basis:
                d = r[i]
                basis[i] = {k: v/d for k,v in r.items()}
                break
            d = r[i]
            for k, v in basis[i].items():
                r[k] = r.get(k, 0) - d*v
                if not r[k]:
                    del r[k]
    return len(basis)


def branches(q):
    # n=2q a power of 2. Each CD or CE port holds n colors times L/n.
    n = 2*q
    colors = list(product(range(q), repeat=2))
    for b in range(2):
        for i in range(0, q*q, n):
            yield b, colors[i:i+n]


def heads(q,b,p,z):
    n=2*q
    return (p-b)%n, (z-b*(q+1))%n


def at_d(q,b,p,c):
    # c is the ordered pair of low digits in the two physical halves.
    h,i=divmod((p-b)%(2*q),q)
    if c[h]==i:
        yield q*(1-h if b==0 else h)+c[1-h], 1
    if b==1 and c[0]==c[1]!=i:
        yield q*(1-h)+i, -1


def at_e(q,b,z,c):
    h,j=divmod((z-b*(q+1))%(2*q),q)
    side=h^b
    if c[side]==j:
        yield q*(1-side)+c[1-side], 1
    if b==0 and c[0]==c[1]!=j:
        yield q*h+j, 1


def contract(q, full=False):
    n=2*q
    edges=[(p,z) for p,z in product(range(n),repeat=2) if p!=z]
    rows=defaultdict(Counter)
    active=Counter()
    hits=Counter()
    errors=Counter()
    raw=Counter()
    prog=defaultdict(Counter)
    for bno,(b,colors) in enumerate(branches(q)):
        check(len(colors)==n)
        for p,z in edges:
            a,c=heads(q,b,p,z)
            for i,cd in enumerate(colors):
                for j,ce in (enumerate(colors) if q==2 else [(i,cd)]):
                    for d,sd in at_d(q,b,p,cd):
                        for e,se in at_e(q,b,z,ce):
                            key=(a,c,e,d)
                            if q==2:
                                prog[key][(bno,i,j)] += sd*se
                            if i!=j:
                                continue
                            rows[key][p,z]+=sd*se
                            active[bno,p,z]+=1
                            raw[bno,p,z,key]+=sd*se
                            if (a,c)==(e,d):
                                hits[p,z]+=1
                            else:
                                errors[p,z]+=1
    diag,off={},{}
    for a,c in product(range(n),repeat=2):
        diag[a,c]=rows[a,c,a,c]
        check(sum(diag[a,c].values())==1 and len(diag[a,c])==1,"target",a,c)
    for (a,c,e,d),v in rows.items():
        if (a,c)!=(e,d):
            off[a,c,e,d]=v
            check(sum(v.values())==0 and len(v)==2,"error",v)
    check(len(off)==n*(n-2))
    check(all(hits[p,z]+errors[p,z]>0 for p,z in edges))
    # An input label alone is shared by both branches. Check projection
    # ranks for controls on p, on z, and on independent ordered edges.
    def group(row,axis):
        g=Counter()
        for pair,v in row.items():
            g[pair[axis]]+=v
        return g
    rp,rz=[rank(group(row,axis) for row in off.values()) for axis in range(2)]
    ro=rank(off.values())
    rt=rank(list(diag.values())+list(off.values()))
    clean=rt-ro
    check((rp,rz,ro,rt,clean)==(n-1,n-1,n*(n-1)-(2*n-2),n*(n-1),2*n-2))
    # Compare exponents modulo n for every character, no floating point.
    charge=lambda p,z:(p-(q+1)*z)%n
    counts=Counter()
    for key,row in rows.items():
        a,c,e,d=key
        for p,z in row:
            check(charge(p,z)==charge(a,c),"charge",key,p,z)
        if (a,c)==(e,d):
            counts[charge(a,c)]+=1
    check(counts==Counter({i:n for i in range(n)}))
    if q==2:
        check(len(active)==24 and len(raw)==32)
        check(Counter(hits.values())=={1:8,2:4})
        check(Counter(errors.values())=={2:8})
        check(rank(prog.values())==32,"arbitrary C-program uniqueness")
        # All dense characters and both sparse differences. Their outputs
        # are orthogonal. Powers of i are Gaussian integers of modulus one.
        vectors=[]
        for a,b in [(tuple((1j)**(w*p%4) for p in range(4)),)*2 for w in range(4)]+[
                ((1,0,-1,0),(1,0,1,0)), ((0,1,0,-1),(0,1,0,1))]:
            def val(row):
                return sum(v*a[p]*b[z] for (p,z),v in row.items())
            check(all(val(row)==0 for row in off.values()),"modulation")
            vectors.append([val(row) for row in diag.values()])
        gram=[[sum(a.conjugate()*b for a,b in zip(u,v)) for v in vectors] for u in vectors]
        check(all(gram[i][j]==(16 if i<4 else 4)*int(i==j)
                  for i,j in product(range(6),repeat=2)),gram)
        # Removing the extra signed terms is a different construction.
        # Its coverage proves that k=2 alone does not need interference.
        plain=Counter()
        for b,colors in branches(q):
            for p,z in edges:
                a,c=heads(q,b,p,z)
                for color in colors:
                    for d,sd in at_d(q,b,p,color):
                        for e,se in at_e(q,b,z,color):
                            if (b==0 and e==c) or (b==1 and sd==-1):
                                continue
                            check((a,c)==(e,d) and sd*se==1)
                            plain[a,c]+=1
        check(plain==Counter({(a,c):1 for a,c in product(range(4),repeat=2)}))
        print("n=4 branches=2 active=24/24 C-program rank=32/32",
              "head Gram diagonal=", [gram[i][i].real for i in range(6)])
        if full:
            expanded(q,edges)
    print(f"n={n} m=1 k={q} d={n-1} rP={rp} rZ={rz} rank(O)={ro} "
          f"clean={clean} phase_modes={len(counts)}")
    # Verify transfer of every phase exponent, modulo every subgroup.
    for s in (2**j for j in range(n.bit_length())):
        for x,y in edges:
            A=[a for a in range(n) if (a-x)%s==0]
            B=[c for c in range(n) if (c-y)%s==0]
            check({a//s for a in A}=={c//s for c in B}==set(range(n//s)))
            check(all((charge(a,c)-charge(x,y))%s==0 for a in A for c in B))
        check(len({charge(x,y)%s for x,y in edges})==s)


def expanded(q,edges):
    # Independent expansion at n=4 over the nonzero columns of C.
    n,L=2*q,2**(2*q+1)
    h=L//n
    coeff=Counter()
    by_charge=Counter()
    hit_flags=defaultdict(set)
    all_flags=defaultdict(set)
    paths=0
    for bno,(b,colors) in enumerate(branches(q)):
        for p,z in edges:
            for x,y in edges:
                for ci,cd in enumerate(colors):
                    for r,s in product(range(h),repeat=2):
                        # C retains AC, BC, CD, CE columns in this order.
                        u,v,f,e=x*h+r,y*h+s,ci*h+s,ci*h+r
                        out_a=(u//h,((p-b)%n)*h+u%h)
                        out_b=(v//h,((z-b*(q+1))%n)*h+v%h)
                        for j,dv in at_d(q,b,p,colors[f//h]):
                            for i,ev in at_e(q,b,z,colors[e//h]):
                                di,ei=j*h+f%h,i*h+e%h
                                key=(out_a,out_b,(x,y),di,ei)
                                coeff[key]+=dv*ev
                                by_charge[key,(p+z)%4]+=dv*ev
                                paths+=1
                                all_flags[bno,p,z].add((x,y))
                                if out_a[1]==ei and out_b[1]==di:
                                    hit_flags[p,z].add((x,y))
    expected={( (x,i),(y,j),(x,y),j,i):1
              for x,y in edges for i,j in product(range(L),repeat=2)}
    check({k:v for k,v in coeff.items() if v}==expected)
    check(len(hit_flags)==12 and all(v==set(edges) for v in hit_flags.values()))
    check(len(all_flags)==24 and all(v==set(edges) for v in all_flags.values()))
    check(paths==24576 and len(expected)==12288)
    print("full contraction:",paths,"paths,",len(expected),"target coordinates,",
          sum(v==0 for v in coeff.values()),"off coordinates canceled")
    for s in (1,2,4):
        post=Counter()
        for (key,r0),v0 in by_charge.items():
            ((x,i),(y,j),flag,di,ei)=key
            if (i//h-x)%s or (j//h-y)%s:
                continue
            def shrink(i0):
                return i0//(s*h)*h+i0%h
            post[x,y,flag,shrink(i),shrink(j),shrink(di),shrink(ei),r0%s]+=v0
        equal={(x,y,(x,y),i,j,j,i,(x+y)%s):1 for x,y in edges
               for i,j in product(range(L//s),repeat=2)}
        check({k:v for k,v in post.items() if v}==equal,"readout",s)
        print("readout",s,"modes, each wire",L//s,"target entries",len(equal))


if __name__=="__main__":
    for q in (2,4,8,16):
        contract(q,full=(q==2))
    print("PASS")
