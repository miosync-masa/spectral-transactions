"""SGTT verification: S_223, P_223 and the limitation of rectangle covers.

Run with Python 3 and python-flint (tested with 0.9.0, Arb balls). Decimal parameters
are exact rationals rounded out by Arb. No spectral value is approximated.
The lower certificate constrains cover costs, NOT the actual Euclidean price.

Proof guide. Normalize semiperimeter to 1, AB=AC=l, BC=d=2-2l.
C(l)=2^l 3^(1-l) denotes the EXPONENTIAL of the Crofton price.
S has distinct labels at C for the three pairs E={00,10,01} at A,B.
The third index can independently remove, relabel or rescale any such pair.
A rectangle X times Y of binary words can supply ANY subset of E^n inside it:
form the two independent wires AC and BC, then project at C. Its assigned
cost is |X|^l |Y|^d. A cover can assign each target edge to its first rectangle
and fold the direct sum by local maps. No assumption of additivity for an
ordinary sum is needed.

Upper certificate. For j=1,2 let P_j=(x_j,1-x_j), x_1=p, x_2=t. Let
v_1=(a,h/p^L), v_2=(b,(1-h)/t^L). By the equations in cap(), on E we have
    sum_j P_j(A)^L v_j(B) = 1.
The equality becomes >= 1 when l <= L. Define r_j=||v_j||_(1/d) and let
Q_j(B)=(v_j(B)/r_j)^(1/d), a probability law. Then the majorant has terms
r_j P_j(A)^l Q_j(B)^d. Tensor this cover n times. For each word j^n,
partition each leg's strings by the number of ones at positions of each
letter j. At most (n+1)^2 classes per leg result. On a pair of such classes
X,Y the product probabilities have constant values P,Q with |X|P, |Y|Q <= 1.
Give this rectangle fractional weight (product_i r_{j_i}) P^l Q^d.
Total weight on any target edge >= 1. Total weighted cost <=
(n+1)^4 (r_1+r_2)^n. For a fractional cover of weight-cost K, include each
rectangle independently with probability min(1,(n ln 3+2)*weight).
By a union bound the chance of missing any edge is at most exp(-2);
by Markov the cost exceeds 2(n ln 3+2)K with probability at most 1/2.
Thus integral covers of this cost exist. Taking nth roots proves
F(S) <= r_1+r_2. Each log r_j is convex in d by the perspective of
log-sum-exp. So log((r_1+r_2)/C(l)) is convex in l. Check just the endpoints.

Lower certificate for the METHOD. Assign the three edge weights u,v,w in
order 00,10,01. The code verifies, for all binary probability laws P,Q,
    sum_{ij in E} w_ij P(i)^l Q(j)^d <= M = (u+v+w)/C(l).
For fixed weights, P, Q, multiplication by C(l) yields a log-convex function
of l. For words of length n this bound tensorizes to M^n by conditioning
on the first symbols and applying the bound inductively to the suffixes.
In particular, for arbitrary uniform laws on X,Y the total product edge
weight inside X times Y is at most M^n |X|^l |Y|^d. Summing any fractional
cover shows its cost >= (u+v+w)^n/M^n = C(l)^n. This concerns only the
stated coordinate rectangle costs. It cannot lower-bound F(S) itself.

For P_223 the tight support lower bound uses Strassen's asymptotic subrank
formula, CVZ arXiv:1709.07851 Thm 4.4. For N copies and m=ceil(N(log2 3-1))
AB wires the three marginal entropies are N+m,N+m,N log2 3, so
N log2 F(P_223) + m*l >= N log2 3. No monotonicity in triangle shape
and no assumption about tensor coefficient continuity is used.
"""
from flint import arb as R, ctx
from itertools import product
from math import comb
from fractions import Fraction as Fr
ctx.prec = 192


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def log2(x):
    return x.log()/R(2).log()


def crofton(l):
    return R(2)**l * R(3)**(1-l)


def test_support():
    # C marks the three (A,B) pairs. A word is an edge, labelled by C.
    edges = [(0,0),(1,0),(0,1)]
    for n in range(1,9):
        seen = {}
        for word in product(edges, repeat=n):
            a,b = zip(*word)
            seen.setdefault(sum(b),set()).add((a,b))
        for k, group in seen.items():
            require(len(group)==comb(n,k)*2**(n-k), "C count")
            require(len({b for _,b in group})==comb(n,k), "B count")
            require(len({pair for pair in group})==len(group), "edge labels")
    # P ordered 000,011,101,112, with distribution (2,1,1,2)/6.
    terms=[(0,0,0),(0,1,1),(1,0,1),(1,1,2)]
    for axis,d in enumerate([2,2,3]):
        for j in range(d):
            require(sum(m for m,t in zip([2,1,1,2],terms) if t[axis]==j)*d==6,
                    "P marginals")
    require(all(i+j-k==0 for i,j,k in terms), "tightness")
    # Independent check of the original thin-triangle inequality in Z[sqrt(2)].
    a,b=1,0
    for _ in range(202):
        a,b=a+2*b,a+b
    gap=2**101*3**99-a
    require(gap>0 and gap*gap>2*b*b,"old witness")
    print("Support checks, P tightness and exact old witness: OK")


def test_coverage():
    # Small independent check of the support and the pre-normalized expansion.
    p,t,h = Fr(9,10),Fr(2,5),Fr(2,3)
    # Use l=1 here for a rational algebra test of the linear solve only.
    a,b = (1-2*t)/(p-t), (2*p-1)/(p-t)
    data=[((p,1-p),(a,h/p)),((t,1-t),(b,(1-h)/t))]
    for n in range(1,5):
        for edge in product(((0,0),(1,0),(0,1)),repeat=n):
            result=Fr(0)
            for choice in product(data,repeat=n):
                term=Fr(1)
                for (A,B),(P,v) in zip(edge,choice):
                    term*=P[A]*v[B]
                result+=term
            require(result==1,"tensorized cover")
    print("Rational expansion test: OK")


def elementary():
    old=log2(R(3))/(2*log2(1+R(2).sqrt())+log2(R(3))-1)
    print("Old sufficient endpoint:",old.str(22))
    # Increasing difference 1+2^l - C(l).
    for s,sign in [("0.51785281481790036",-1),("0.51785281481790037",1)]:
        l=R(s)
        require(sign*(1+R(2)**l-crofton(l))>0,"direct sum root")
    print("Direct sum root in (0.51785281481790036, 0.51785281481790037)")
    l=R(101)/200
    print("Old witness new guaranteed log gap:",(log2(crofton(l)/(1+R(2)**l))).str(18))


def cap(l):
    # Each column (x^L, (1-x)^L) for x=p,t corresponds to A=0,1.
    # Solve the 2x2 system for B=0. Split B=1 between these columns.
    # Coefficients frozen at L still cover when l decreases.
    L=R("0.51785548351301781")
    p=1-R("0.000000003707364919108994412433659")
    t=R("0.499941934677097586690519293341422")
    h=R("0.999938370605672909839108960445728")
    det=p**L*(1-t)**L-t**L*(1-p)**L
    a=((1-t)**L-t**L)/det
    b=(p**L-(1-p)**L)/det
    require(0<t and t<R(1)/2 and R(1)/2<p and p<1 and 0<h and h<1
            and a>0 and b>0 and det>0,"parameters")
    d=2-2*l
    def norm(x,y):
        return (x**(1/d)+y**(1/d))**d
    return norm(a,h/p**L)+norm(b,(1-h)/t**L)


def upper():
    # log(cap(l)/C(l)) is convex in l (log-sum-exp perspectives).
    for l in [R(1)/2,R("0.51785548351301781")]:
        gap=crofton(l)-cap(l)
        require(gap>0,"two-component upper bound")
        print("Crofton minus cover at",l.str(20),gap.str(16))


def dual(l,weights):
    # For all x,y in [0,1], prove
    #   u*x^l*y^d+v*(1-x)^l*y^d+w*x^l*(1-y)^d < (u+v+w)/C(l).
    # Maximize in y by Holder. On each dyadic x interval bound the two
    # positive terms x^l and (1-x)^l by their midpoint tangents. The r-norm
    # of their affine combinations is convex, so test both endpoints.
    u,v,w=map(R,weights)
    r=1/(2*l-1)
    target=((u+v+w)/crofton(l))**r
    stack=[(R(0),R(1),0)]
    leaves=maxdepth=0
    while stack:
        x0,x1,k=stack.pop()
        m=(x0+x1)/2
        X,Y=m**l,(1-m)**l
        for x in [x0,x1]:
            A=X*(1+l*(x-m)/m)
            B=Y*(1-l*(x-m)/(1-m))
            require(A>0 and B>0, "positive tangents")
            if not ((u*A+v*B)**r+(w*A)**r < target):
                require(k<130,"dyadic subdivision inconclusive")
                stack.extend([(x0,m,k+1),(m,x1,k+1)])
                break
        else:
            leaves+=1
            maxdepth=max(k,maxdepth)
    print("dual",l.str(20),"leaves",leaves,"max depth",maxdepth)


def barrier():
    # Log convexity of C(l) times each fixed (x,y) objective on each interval.
    # Distinct edge weights are permitted on different intervals.
    z=[R("0.51785548351301782"),R("0.57"),R("0.62"),R(2)/3]
    weights=[("0.715840644482563783399470091756846","0.715982454839166702552353536425120","0.999996927073684764217577100935113"),
             ("0.8","0.8","1"),("0.6","1","1")]
    for i,ws in enumerate(weights):
        for l in z[i:i+2]:
            dual(l,ws)
    print("No rectangle cover with cost below Crofton on [0.51785548351301782,2/3].")


if __name__ == "__main__":
    test_support()
    test_coverage()
    elementary()
    upper()
    barrier()
