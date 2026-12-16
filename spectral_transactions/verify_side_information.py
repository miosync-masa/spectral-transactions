"""The two separate color messages. Integer certificates and small model.
The finite test checks a full balanced cell of the code. The covering of
all cells and the asymptotic claims use the proofs, not finite extrapolation.
No third-party dependencies.
"""
from itertools import combinations,product
from collections import Counter
from math import comb,log2,gcd
from fractions import Fraction


def check(cond,*msg):
    if not cond:
        raise ArithmeticError(msg)


def sub(S,r):
    return tuple(map(frozenset,combinations(sorted(S),r)))


def small():
    n,m,r,u=10,3,1,1
    J1,J2=frozenset(range(4)),frozenset(range(4,8))
    J=J1|J2
    V=sub(J,m)
    balanced=[x|y for x,y in product(sub(J1,1),sub(J2,1))]
    targets={(x,y) for x,y in product(balanced,repeat=2) if not x&y}
    w=(n-2*m-2*r)//2
    batches=list(product(sub(J2,u+w),sub(J1,u+w)))
    def hits(G,g):
        A,B=G
        x,y=g
        return not (A&y or B&x) and len(x&A)==len(y&B)==u
    orders={G:{g for g in targets if hits(G,g)} for G in batches}
    full=comb(4,2)**2
    prob=Fraction(comb(1,u)*comb(2,w),comb(4,u+w))**2
    for g in targets:
        check(sum(g in orders[G] for G in batches)==prob*full)
    remaining=set(targets)
    assign={}
    while remaining:
        G=max(batches,key=lambda b:len(orders[b]&remaining))
        selected=orders[G]&remaining
        check(selected)
        assign[G]=selected
        remaining-=selected
    M=comb(w+u,u)
    H=1<<(max(len(assign)*M,comb(m,r))-1).bit_length()
    L=1<<(n+1)
    F=L//H
    check(H*F==L and F>=32)
    # Check the equality gadget over every tag and both offsets,
    # not assuming correct diagonal residuals.
    def ternary(s):
        while s:
            if s%3==2:
                return False
            s//=3
        return True
    top=F//2-1
    S=[j for j in range(top+1) if ternary(j)]
    code={(a+j,a+top-j):(a,j) for a,j in product(range(16),S)}
    for a,i,j in product(range(16),S,S):
        check(code.get((a+i,a+top-j))==((a,i) if i==j else None))
    blocks=[range(i,min(F,i+len(S))) for i in range(0,F,len(S))]
    check([i for b in blocks for i in b]==list(range(F)))
    # Encode C's acceptance rule solely by the four flags and two recovered tags.
    # No access at C to the actual input words p and z.
    seen=Counter()
    local=0
    for batch,((A,B),chosen) in enumerate(assign.items()):
        K=J-A-B
        As,Bs=sub(A,u),sub(B,u)
        program={}
        for x,y in chosen:
            free=sorted(K-x-y)
            check(len(free)==2*r)
            p=x|frozenset(free[:r])
            z=y|frozenset(free[r:])
            i=batch*M+As.index(p&A)
            j=batch*M+Bs.index(z&B)
            a=sub(p,r).index(p-x)
            b=sub(z,r).index(z-y)
            key=(i,j,p&J1,z&J2,a,b)
            check(key not in program and max(i,j,a,b)<H)
            program[key]=(x,y)
        # Independent tests D(p,i), E(z,j).
        for p,z in product(V,repeat=2):
            if p&z:
                continue
            for dx in range(M):
                if p&A!=As[dx] or p&B:
                    continue
                tagD=(K&J2)-p
                for ey in range(M):
                    if z&B!=Bs[ey] or z&A:
                        continue
                    tagE=(K&J1)-z
                    check(tagD==z&J2 and tagE==p&J1)
                    check(p|z==K|As[dx]|Bs[ey])
                    check(p==tagE|((K&J2)-tagD)|As[dx])
                    check(z==tagD|((K&J1)-tagE)|Bs[ey])
                    for a,b in product(range(comb(m,r)),repeat=2):
                        local+=1
                        key=(batch*M+dx,batch*M+ey,tagE,tagD,a,b)
                        if key in program:
                            actual=(p-sub(p,r)[a],z-sub(z,r)[b])
                            check(actual==program[key])
                            seen[actual]+=1
    check(seen==Counter(targets))
    print("balanced cell targets",len(targets),"batches",len(assign),"M",M,
          "H",H,"F",F,"local flag paths",local,"AP size",len(S))


def exact_gain():
    # A comparison of sums of log2 of integers via products of integers.
    # entropy(n,k) = n*h2(k/n) represented by its list of factors.
    def ent(n,k):
        check(0<k<n)
        return [(n,n),(k,-k),(n-k,k-n)]
    def scale(X,m):
        return [(b,p*m) for b,p in X]
    def positive(X):
        # Remove shared small primes before raising to large powers.
        terms=Counter()
        for a,b in X:
            k=2
            while k*k<=a:
                while a%k==0:
                    a//=k
                    terms[k]+=b
                k+=1
            if a>1:
                terms[a]+=b
        # Remove a common power without taking a numerical root.
        root=gcd(*terms.values())
        if not root:
            return False
        x,y=1,1
        for k,p in terms.items():
            p//=root
            if p>0:
                x*=k**p
            elif p<0:
                y*=k**(-p)
        return x>y
    # Denominator only, not a claim about the number of finite branches.
    N=600000
    m=N*495//1000
    ell=N//100
    r=1818               # s = .003030
    w=ell//2-r
    u=w//3
    check(3*u==w and (m-r)%2==0)
    gain=ent(w+u,u)+scale(ent((m-r)//2,u),2)+scale(ent(m,u),-2)
    balance=ent(m,r)+ent(N,2*r)+scale(ent(N,ell),-1)
    check(positive(gain) and positive(balance+gain))
    check(positive(scale(balance,-1)))
    old=1836             # .003060, strictly left of the old root
    oldgap=ent(N,ell)+scale(ent(N,2*old)+ent(m,old),-1)
    check(positive(oldgap))
    # Strict rational brackets, via monotonicity for the old optimum.
    check(positive([(2,5942*N//100000-2*r)]+scale(ent(N,2*r),-1)))
    check(positive(ent(N,2*old)+[(2,2*old-5991*N//100000)]))
    print("integer powers: t=.01, new feasible bound < .05942 < .05991 < old bound")


def exact_counts():
    trials=0
    for m in range(3,43):
        for r in range(1,m,2):
            if (m-r)%2:
                continue
            for w in range(1,13):
                for u in range(1,min((m-r)//2,w)+1):
                    k=m+w
                    M=comb(w+u,u)
                    p=Fraction(comb((m-r)//2,u)*comb(w+r,w),comb(k,u+w))
                    p0=Fraction(comb(w+r,w),comb(k,w))
                    check(p**2/(p0**2*M)==M*Fraction(comb((m-r)//2,u),comb(m,u))**2)
                    trials+=1
    print("exact coverage ratios",trials)


def numeric():
    def F(x,y):
        return x*log2(x)-y*log2(y)-(x-y)*log2(x-y)
    for t in (.01,.001,.0001,1e-6,1e-10):
        a=(1-t)/2
        U=[]
        for use in (False,True):
            lo,hi=0,t/2
            for _ in range(48):
                s=(lo+hi)/2
                w=t/2-s
                u=w/3
                gain=F(u+w,u)+2*F((a-s)/2,u)-2*F(a,u) if use else 0.
                if F(a,s)+F(1,2*s)+gain<F(1,t):
                    lo=s
                else:
                    hi=s
            check(0<u<(a-s)/2 and F(a,s)+(1-2*s)/2<1)
            U.append(F(1,2*s)+2*s)
        print(f"t={t:g} old={U[0]:.11g} separate={U[1]:.11g}")
    print("linear term, separate =",2*(1+1/0.6931471805599453)/3-log2(4/3)/9)


if __name__=="__main__":
    small()
    exact_counts()
    exact_gain()
    numeric()
    print("PASS")
