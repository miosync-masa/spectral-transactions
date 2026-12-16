"""Independent integer interval checks for SGTT, n=141. Python >=3.9.
Run python3 audit_141.py. No files, external packages or spectral oracles required.
Assumes the unsigned planar price identity in Liu (hexagon:2611.00994v2,
Lemma 3.1), cyclic invariance and the Euclidean star bound.
Only the final display uses approximate decimal formatting.
"""
from math import comb, isqrt

BITS = 24
Q = 1 << BITS             # log cost units
R = 1 << 256              # scale for interval arithmetic


def require(ok):
    if not ok:
        raise ArithmeticError("certificate check failed")


def up(a, b):
    return (a+b-1)//b


def sqrt_up(a):
    return isqrt(a-1)+1 if a else 0


def log_interval(x):
    """Enclose Q*log2(x) by repeated squaring of normalized x."""
    e = x.bit_length()-1
    require(0 <= e <= 256)
    if x == 1 << e:
        return e*Q, e*Q
    l = h = x << (256-e)
    j = e
    for _ in range(BITS):
        l, h = l*l//R, up(h*h, R)
        j *= 2
        if l >= 2*R:
            l, h = l//2, up(h, 2)
            j += 1
        else:
            require(h < 2*R)
    return j, j+1


def root_table():
    """Intervals in R units for 2^(1/2), 2^(1/4), ..."""
    a = b = 2*R
    for _ in range(BITS):
        a, b = isqrt(a*R), sqrt_up(b*R)
        yield a, b


ROOTS = list(root_table())[::-1]


def exp_interval(k):
    """Enclose R*2^(k/Q) by products of square roots."""
    p, r = divmod(k, Q)
    l = h = R
    while r:
        v = r & -r
        a, b = ROOTS[v.bit_length()-1]
        l, h = l*a//R, up(h*b, R)
        r -= v
    return l << p, h << p


def star(weights):
    """Enclose the minimum weighted distance, side 2/3, same units as weights.
    At the heaviest vertex, the other two forces sum to sqrt(x^2+xy+y^2).
    Otherwise the optimum is interior. The three forces close to form a
    triangle. Squaring its support value gives 2/9*(S+sqrt(3*Heron)).
    This function is monotone in each original weight by its minimum definition.
    """
    x, y, z = sorted(weights)
    if z*z >= x*x+x*y+y*y:
        return 2*(x+y)//3, up(2*(x+y), 3)
    area16 = (x+y+z)*(-x+y+z)*(x-y+z)*(x+y-z)
    require(area16 > 0)
    s = x*x+y*y+z*z
    lo = isqrt((2*(s+isqrt(3*area16)))//9)
    hi = sqrt_up(up(2*(s+sqrt_up(3*area16)), 9))
    return lo, hi


def grid_distances(g):
    # x_A=(0,0), x_B=(2/3,0), x_C=(1/3,sqrt(3)/3).
    # Enumerate barycentrics on the Cartesian triangle, in Q units.
    pts = []
    for j in range(g+1):
        for k in range(g+1-j):
            X = 2*j+k
            ss = (X*X+3*k*k, (X-2*g)**2+3*k*k, (X-g)**2+3*(k-g)**2)
            pts.append(tuple((isqrt(s*Q*Q)//(3*g), up(sqrt_up(s*Q*Q), 3*g))
                             for s in ss))
    require(len(pts) == comb(g+2, 2))
    return pts


def grid_star(l, h, points):
    def dot(w, p, direction):
        return sum(x*d[direction] for x,d in zip(w,p))
    return (min(dot(l,p,0) for p in points)//Q,
            up(min(dot(h,p,1) for p in points), Q))


def sectors(n):
    # Sort the counts, restore multiplicities. A type contributes once
    # per ordered count triple, never once per word.
    for a in range(n//3+1):
        for b in range(a,(n-a)//2+1):
            c = n-a-b
            yield (a,b,c), (1 if a == c else 3 if a == b or b == c else 6)


def enclose(n, grid=None):
    W = [log_interval(comb(n,k)) for k in range(n+1)]
    # Cap 2^(nh), h=log2(3)-2/3. No divisibility assumption on n.
    l3,h3 = log_interval(3)
    cap_l,cap_h = n*(3*l3-2*Q)//3, up(n*(3*h3-2*Q),3)
    pts = grid_distances(grid) if grid else None
    count = low = high = 0
    for abc,m in sectors(n):
        l,h = zip(*(W[k] for k in abc))
        if pts:
            s,t = grid_star(l,h,pts)
        else:
            s,t = star(l)[0], star(h)[1]
        require(0 <= s <= t)
        low += m*exp_interval(min(s, cap_l))[0]
        high += m*exp_interval(min(t, cap_h))[1]
        count += m
    require(count == (n+1)*(n+2)//2)
    den = R << n
    require(low <= high)
    return low,high,den


def display(n, label, bounds):
    low, high, den = bounds
    digits = 10**8
    print(n, label, "ratio in", (low*digits//den, up(high*digits,den)), "/",digits)


if __name__ == "__main__":
    for g in (6,12):
        box = enclose(141,g)
        display(141, "grid "+str(g),box)
        require(100*box[1] < 99*box[2])
    for n in range(1,142):
        L,H,D = enclose(n)
        if n <= 140:
            require(L > D)
        else:
            require(100*H < 97*D)
        if n in (1,6,7,139,140,141):
            display(n,"continuum",(L,H,D))
    print("Certified: the first n giving a contradiction with this scalar sum is 141.")
