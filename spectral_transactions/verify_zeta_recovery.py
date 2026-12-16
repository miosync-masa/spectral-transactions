"""Exact checks for the six-site recovery problem, using python-flint.

The outer order is x,x',z,z' followed by the two middle sites.  In the
source, the two incidence relations are u subset x and v subset z.
Hence both middle labels (u,v) coincide before applying the two maps.
"""
from itertools import combinations, product
from math import comb
from random import Random

from flint import nmod_mat


def require(test, detail):
    if not test:
        raise AssertionError(detail)


def sign(x):
    return (-1) ** x.bit_count()


def sub(x):
    return [u for u in range(x+1) if u & x == u]


def cut_rank(blocks, N, mask, p):
    left = [i for i in range(6) if mask >> i & 1]
    right = [i for i in range(6) if i not in left]
    def encode(indices, values):
        value = 0
        for i in indices:
            value = N * value + values[i]
        return value
    flat = nmod_mat(N**len(left), N**len(right), p)
    for x, z, e, f in product(range(N), repeat=4):
        values = x, x, z, z, e, f
        flat[encode(left, values), encode(right, values)] = blocks[x,z][e,f]
    return flat.rank()


def branch(N, p, rng, flip):
    def draw():
        return nmod_mat(N, N*N, [rng.randrange(p) for _ in range(N**3)], p)
    A, B = draw(), draw()
    cols = {(u,v): nmod_mat(N, N, [int(A[e,u*N+v])*int(B[f,u*N+v])
                                   for e,f in product(range(N), repeat=2)], p)
            for u,v in product(range(N), repeat=2)}
    return {(x,z):sum((cols[u,v] for u in sub(x^flip) for v in sub(z^flip)),
                      nmod_mat(N,N,p)) for x,z in cols}


def parity(blocks, N, p):
    return sum((sign(x)*sign(z)*m for (x,z),m in blocks.items()),nmod_mat(N,N,p))


def erasure_test(n, t, k):
    """On each retained u, verify all 2^k output labels occur equally."""
    rng = Random(650+n)
    # Sample until the whole map is surjective; a singular map has no good subsets.
    for _ in range(100):
        cols = [rng.randrange(1 << k) for _ in range(n)]
        span = {0}
        for col in cols:
            span |= {v ^ col for v in span}
        if len(span) == 1 << k:
            break
    good = 0
    for free in combinations(range(n),t):
        image = [0]
        for i in free:
            image += [v ^ cols[i] for v in image]
        if len(set(image)) < 1 << k:
            continue
        shift = 0
        for i in set(range(n)).difference(free):
            shift ^= cols[i]
        hist = [0] * (1 << k)
        for y in image:
            hist[y ^ shift] += 1
        require(set(hist) == {1 << (t-k)}, (free,hist))
        good += 1
    print(f'erasure: n={n}, t={t}, k={k}, good={good}/{comb(n,t)}')
    require(good > 0, 'no retained labels')


def audit(n):
    N, p, rng = 2**n, 1000003, Random(94+n)
    eye = nmod_mat(N,N,[int(i==j) for i,j in product(range(N),repeat=2)],p)
    target = {(x,z): sign(x&z)*eye for x,z in product(range(N),repeat=2)}
    left, right = branch(N,p,rng,0), branch(N,p,rng,N-1)
    out = {k:left[k]+right[k] for k in left}
    cap = sum(comb(2*n,j)*min(N,2**j) for j in range(2*n+1))
    require(sum(m.rank() for m in left.values())==cap, (n,'single'))
    require(sum(m.rank() for m in out.values())==N**3, (n,'two'))
    require(parity(target,N,p)==((-2)**n)*eye, (n,'Walsh'))
    require(parity(left,N,p).rank()==parity(right,N,p).rank()==1, (n,'branches'))
    require(parity(out,N,p).rank()<=2, (n,'sum'))
    for mask in range(1,32):
        truth = cut_rank(target,N,mask,p)
        actual = cut_rank(out,N,mask,p)
        require(actual>=truth,(n,mask,actual,truth))
    print(f'n={n}, vertical {cap} -> {N**3}, 31/31 cuts, '
          f'parity rank {parity(out,N,p).rank()} vs {N}')


if __name__ == '__main__':
    for params in [(6,4,2),(12,8,5),(15,10,7)]:
        erasure_test(*params)
    for size in (1,2,3):
        audit(size)
    # Integer checks of the two incidence identities.
    for n in range(1,9):
        N = 2**n
        for u in range(N):
            require(sum(sign(x) for x in range(N) if x&u==u)
                    == sign(u)*(u==N-1), (n,u))
        for x,z in product(range(N), repeat=2):
            require(sum((-2)**u.bit_count() for u in sub(x&z))==sign(x&z),(n,x,z))
    print('Integer Walsh factorization and parity inversion through n=8 passed.')
