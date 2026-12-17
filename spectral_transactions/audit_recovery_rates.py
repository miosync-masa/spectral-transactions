#!/usr/bin/env python3
"""R65 independent certificates. Only standard-library integers and fractions.
No floating-point functions or interval libraries enter a comparison.
Log: range reduction + a nonnegative atanh series with geometric tail.
Exp: range reduction + a nonnegative Taylor series with an explicit tail.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial
from decimal import Decimal, localcontext

S=2**150


def check(cond,*why):
    if not cond:
        raise ArithmeticError(why)


def floor(x):
    return x.numerator//x.denominator


def out(lo,hi):
    return Box(F(floor(lo*S),S), F(-floor(-hi*S),S))


def fmt(x,n=16):
    # Display only. All inequalities below use rational endpoints.
    with localcontext() as ctx:
        ctx.prec=n
        return str(Decimal(x.numerator)/Decimal(x.denominator))


class Box:
    def __init__(self,a,b=None):
        self.l,self.h=F(a),F(a if b is None else b)
        check(self.l<=self.h)

    def __add__(self,b):
        b=box(b)
        return Box(self.l+b.l,self.h+b.h)

    __radd__=__add__

    def __neg__(self):
        return Box(-self.h,-self.l)

    def __sub__(self,b):
        return self+-box(b)

    def __rsub__(self,b):
        return box(b)+-self

    def __mul__(self,b):
        b=box(b)
        v=[x*y for x in (self.l,self.h) for y in (b.l,b.h)]
        return out(min(v),max(v))

    __rmul__=__mul__

    def __truediv__(self,b):
        b=box(b)
        check(b.l>0)
        return self*out(1/b.h,1/b.l)

    def __rtruediv__(self,b):
        return box(b)/self

    def __repr__(self):
        return '['+fmt(self.l)+', '+fmt(self.h)+']'


def box(x):
    return x if isinstance(x,Box) else Box(x)


@lru_cache(None)
def ln_small(x):
    # 1 <= x <= 2; bound all omitted terms by a geometric progression.
    check(1<=x<=2)
    w=(x-1)/(x+1)
    z=Box(w)
    u=Box(0)
    for i in range(46):
        u+=2*z/(2*i+1)
        z=z*w*w
    return u+Box(0, (2*z/(93*(1-w*w))).h)


LN2=ln_small(F(2))
LOGE=1/LN2


@lru_cache(None)
def exact_log(x):
    check(x>0)
    k=x.numerator.bit_length()-x.denominator.bit_length()
    if x<F(2)**k:
        k-=1
    return k+ln_small(x/F(2)**k)/LN2


def log(x):
    x=box(x)
    return Box(exact_log(x.l).l,exact_log(x.h).h)


def exp2(x):
    x=box(x)
    k=floor(x.l)
    y=(x-k)*LN2
    check(y.l>=0 and y.h<1)
    term=Box(1)
    value=term
    for j in range(1,38):
        term=term*y/j
        value+=term
    # e^xi<3 on [0,1]; preserve relative accuracy for very small powers.
    value+=Box(0,F(3,factorial(38)))
    return Box(value.l*F(2)**k, value.h*F(2)**k)


def entropy(x):
    return -x*log(x)-(1-x)*log(1-x)


def dims(h,m):
    # Rising factorial, intentionally no call to the original programs.
    c=1
    for i in range(1,m+1):
        c=c*(h+i-1)//i
    return c


def phi(h,P,a,beta=0):
    H=dims(h,P)
    terms=[]
    for j in range(P+1):
        K=dims(h,j)
        u=P-j
        X=dims(h,2*u)
        r=comb(2*u,u)
        check(K*r<=H)
        # Form the rational base FIRST. Exponentiate only the grouped mass.
        terms.append(exp2(log(K*X)+F(beta)*log(K)+F(a)*log(F(K*r,H**3))))
    return sum(terms)


def roots():
    for h,p,low,high in [
        (8192,1,'0.66008154436715309','0.66008154436715310'),
        (46325,2,'0.65913020298263211','0.65913020298263212'),
        (2282018,10,'0.65835297070040694','0.65835297070040695')]:
        left=phi(h,p,low)-1
        right=1-phi(h,p,high)
        check(left.l>0 and right.l>0)
        print("certified open interval P",p,low,high,"margins",fmt(left.l,6),fmt(right.l,6))


def tail_and_gap():
    # The loss inequalities use separate loose rational cutoffs so each check
    # is stable to the last printed decimals.
    t=F(1,65536)
    r=F(1,256)
    a0=1+entropy(F(2,3))/2
    alpha=Box("0.658352970700","0.658352970701")
    check((LOGE*(1-t)-a0).l>F("-.017") and (LOGE-a0).h<0)
    check(a0.h<F("1.5"))
    check((LOGE+log(3*(1-r)/4)).l>0)
    check((LOGE*F(8,3)).h<4)  # |H''|/2 on [1/4,3/4]
    rows=[
        (".2",".32",".18",".393",".27",".028",".720",".118",".463",".506"),
        (".32",".4",".40",".437",".39",".059",".846",".301",".209",".292"),
        (".4",".454",".57",".465",".48",".092",".766",".363",".203",".053"),
        (".454",".5",".75","0",".53",".112",".977",".028","0","0")]
    for row in rows:
        c,d,x,j,beta,eps,max_mass,price,det,capacity=map(F,row)
        g=1-x-r
        # Tilted sum decreases with alpha. Use a truncated LOWER endpoint.
        m=phi(2282018,10,alpha.l+eps,beta)
        check(m.h<max_mass)
        excess=(beta*c-eps)*F("15.98")+log(g-t)-r
        check(beta*c-eps>0 and excess.l>price)
        if j:
            y=1-2*j
            CJ=j*(LOGE+log((1-x)/(2*j)))-y*(LOGE+log((g-t)/y))
            e1=(1+c-3*j)*16-F(".017")*c-CJ
            e2=(j-d)*16+j*(LOGE+log((x-t)/(4*j)))
            check(j>d and 1+c>3*j)
        else:
            e1=Box(x/4-(1-x)/2)
            e2=(LOGE+log((x-t)/2))/2
        check(e1.l>det and e2.l>capacity)
        print("class",str(c),"mass; price, rho, capacity margins:",
              *(fmt(x,10) for x in (m.h,excess.l,e1.l,e2.l)))
    # R59 lower envelope. max(H(v)+3v)=log2(1+2^3).
    loss= -log(1-exp2(F(-32,5))-r-t)+r
    gap=(F(2,3)-alpha)*(16+(1-t)*LOGE)+a0*alpha-log(9)/3-loss
    check(gap.l>F(".02217"))
    print("uniform gap /t lower endpoint",fmt(gap.l,12),"(display rounded); certified > 0.02217")
    for b in [16,24,64]:
        t=F(1,2**b)
        r=F(1,2**(b//2))
        h=entropy(t)/t
        new=alpha*(h-a0)-log(1-r-t-exp2(F(-2*b,5)))+r
        old=(2*h-log(9))/3
        print("B",b,"U63/t",new,"R59 floor /t",old)
        check(new.h<old.l)


def counts():
    # Evaluate both sides of the finite combinatorial identity including
    # endpoints, independently of the asymptotic entropy simplification.
    cases=0
    for a in range(0,31):
        for holes in range(1,46):
            g=2*a+holes
            flags=comb(g,holes)*comb(2*a,a)
            for s in range(holes//2+1):
                W=comb(g,holes-2*s)
                D=comb(a+s,s)
                V=comb(holes,s)
                G=V*comb(holes-s,s)
                check(flags*G == W*comb(2*a+2*s,a+s)*D**2)
                cases+=1
    print("exact counting cases",cases)


if __name__=="__main__":
    roots()
    counts()
    tail_and_gap()
    print("PASS R65 rates")
