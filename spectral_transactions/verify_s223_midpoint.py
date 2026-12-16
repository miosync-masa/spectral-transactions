"""SGTT equilateral S/P audit. Python 3 + python-flint 0.9.0.
Run python3 spectral_transactions/verify_s223_midpoint.py
Computes certificates for bounds, not samples of the unknown Euclidean price.
"""
from itertools import product
from math import comb, log2
from flint import arb as A, ctx

ctx.prec = 200


def require(ok):
    if not ok:
        raise ArithmeticError("certificate failed")


def mul(a, b):
    return tuple(tuple(sum(a[i][l] * b[l][j] for l in range(len(b)))
                       for j in range(len(b[0]))) for i in range(len(a)))


def diag(*values):
    return tuple(tuple(v if i == j else 0 for j in range(len(values)))
                 for i, v in enumerate(values))


def matrix_test():
    # Complex entries below are Gaussian integers or small dyadic rationals.
    # Slices are columns in row-major order. Apply Z on A, giving Z,E01,-E10.
    m = ((1,0,0), (0,1,0), (0,0,-1), (-1,0,0))
    change = ((1,0,0), (0,1,-1j), (0,-1,-1j))
    pi = diag(1,0,0)
    require(mul(pi,change) == mul(change,pi))
    require(mul(m,change) == ((1,0,0),(0,1,-1j),(0,1,1j),(-1,0,0)))
    z, x, y = diag(1,-1), ((0,1),(1,0)), ((0,-1j),(1j,0))
    h, hi = ((1,1),(1,-1)), ((.5,.5),(.5,-.5))
    d, di = diag(1,1j), diag(1,-1j)
    neg = lambda t: tuple(tuple(-v for v in row) for row in t)
    for u,ui,target in [(h,hi,(x,z,neg(y))),(d,di,(z,y,neg(x)))]:
        require(mul(u,ui) == diag(1,1))
        require(tuple(mul(mul(u,s),ui) for s in [z,x,y]) == target)
    for n in range(3,301,3):
        require((n+1)*comb(n,n//3)*2**(n-n//3) >= 3**n)
    for n in range(1,9):
        for w in product(((0,0,0),(0,1,1),(1,0,2),(1,1,0)),repeat=n):
            a,b,c = zip(*w)
            require(sum(a)+sum(b)+c.count(0)-n == 2*w.count((1,1,0)))
    print("Pauli change, zero projector, conjugations, counts: OK")


def lg(z):
    return A(z).log()/A(2).log()


def h(z):
    return -z*lg(z)-(1-z)*lg(1-z)


def hp(z):
    return lg((1-z)/z)


def star(a,b):
    # Minimum of 2a sqrt(1/9+(1/sqrt(3)-z)^2) + bz on the median.
    require(b < A(3).sqrt()*a)
    return b/A(3).sqrt()+(4*a*a-b*b).sqrt()/3


def s_rectangle():
    # Average (1,R) x (1,D) with its transpose. On 00,01,10 it is 1.
    # See verify_s223_path.py for tensorization, conditional types and rounding.
    r,d = A(175045)/10**6, A(1824955)/10**6
    require(175045 + 1824955 == 2*10**6)
    return 2*lg((1+r*r.sqrt())*(1+d*d.sqrt()))/3


def mid():
    x = A(1)/12
    # Equal A,B proportions maximize the entropy expression by concavity.
    # The optimum solves t^2 + (4-2x)t - 1-2x = 0.
    t = x-2+(x*x-2*x+5).sqrt()
    q = (1-t)/2+x
    lo = (2*h(q)+h(t)+1-t)/3
    # At fixed z this star bound is concave in t. One tangent suffices
    # for the entire interval x <= t <= 1, with no mesh assumptions.
    t0 = A("0.238116155115928178")
    z = A("0.162191196803724939")
    w = (A(1)/9+(1/A(3).sqrt()-z)**2).sqrt()
    q0 = (1-t0)/2+x
    g = 2*w*h(q0)+z*(h(t0)+1-t0)
    slope = -w*hp(q0)+z*(hp(t0)-1)
    hi = g+abs(slope)
    # Sandwich the optimized star envelope too, evaluating its minimum
    # at the test type t0. This is NOT a lower bound for the actual f.
    require(hi-star(h(q0),h(t0)+1-t0) < A("1e-17"))
    print("midpoint optimizer of entropy / test type for star:",t.str(15),t0.str(15))
    return lo,hi


def finite(n,r):
    # Maximize the product of the 3 local ranks by exact integer arithmetic.
    # For given k, balanced a-r,b-r maximize each symmetric binomial product.
    def score(k):
        i=(n-k)//2
        return comb(n,i+r)*comb(n,n-k-i+r)*comb(n,k)*comb(n-k,i)
    val,k=max((score(k),k) for k in range(r,n+1))
    if n <= 24:
        require(val==max(comb(n,i+r)*comb(n,n-j-r)*comb(n,i+j)*comb(i+j,i)
                         for i in range(n-r+1) for j in range(n-r-i+1)))
    return log2(val)/(3*n),k


if __name__=="__main__":
    matrix_test()
    s0=5*lg((1+A(5).sqrt())/2)/3
    s1=s_rectangle()
    m0,m1=mid()
    p0,p1=lg(12)/3,star(A(1),lg(3))
    for label,lo,hi in (("S",s0,s1),("mid",m0,m1),("P",p0,p1)):
        print(label,"lower, upper",lo.str(21),hi.str(21))
    require(s1<A("1.263311734231356") and p1<A("1.321676043970498"))
    require(m0>A("1.185646087792953") and m1<A("1.312918974506230"))
    print("envelope differences",(p0-m0).str(19),(p1-m1).str(19))
    require(p0-m0>A("0.00934141244743") and p1-m1>A("0.00875706946426"))
    print("n, midpoint entropy bound (k), center entropy bound (k), difference")
    for n in [12,24,60,120,240,600,1200]:
        a,i=finite(n,n//12)
        b,j=finite(n,n//6)
        print(f"{n:4} {a:.10f} ({i}) {b:.10f} ({j}) {b-a:.10f}")
