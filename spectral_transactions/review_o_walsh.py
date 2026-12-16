"""Stress tests for Proposition O, independent of audit_lmn_walsh.py.

Use Python 3.10+. Compare both raw layers before pruning and compute the
integer product after pruning. Random shift order checks the factorization,
not the greedy upper bound on cover size.
"""
from math import comb
from random import Random


def partition(n, k, rng):
    shifts = list(range(1 << n))
    rng.shuffle(shifts)
    owner = {}
    for a in shifts:
        for x in range(1 << n):
            if (x ^ a).bit_count() == k:
                owner.setdefault(x, a)
    return owner


def phase(x, y):
    return (-1) ** ((x & y).bit_count())


def test_pair(n, k, ell, rng):
    N = 1 << n
    A, B = partition(n, k, rng), partition(n, ell, rng)
    rows, cols = set(A.values()), set(B.values())
    # Exhaustive membership avoids reliance on a bit-submask iterator.
    subsets = {u: [j for j in range(N) if j & u == j] for u in range(N)}
    X, Y = {}, {}
    for x, a in A.items():
        for b in cols:
            for J in subsets[x ^ a]:
                X.setdefault((a,b,J), []).append((x, phase(x,b)))
    for y, b in B.items():
        for a in rows:
            for J in subsets[y ^ b]:
                Y.setdefault((a,b,J), []).append((y, (-2)**J.bit_count()*phase(a,y ^ b)))
    actual = sum(map(len, X.values())), sum(map(len, Y.values()))
    if actual != (N*len(cols)*(1 << k), N*len(rows)*(1 << ell)):
        raise ArithmeticError(('raw layers', n, k, ell, actual))
    product = [[0]*N for _ in range(N)]
    for gate in X.keys() & Y.keys():
        for x, v in X[gate]:
            for y, w in Y[gate]:
                product[x][y] += v*w
    if any(product[x][y] != phase(x,y) for x in range(N) for y in range(N)):
        raise ArithmeticError(('matrix product', n, k, ell))
    return len(rows) != len(cols), X.keys() != Y.keys()


def main():
    rng = Random(67)
    cases = [test_pair(n,k,ell,rng) for n in range(1,7)
             for k in range(n+1) for ell in range(n+1)]
    print('tests, unequal block counts, one-sided gates:',
          len(cases), sum(a for a,b in cases), sum(b for a,b in cases))
    for n in range(1,501):
        k = n//3
        if (n+1)*comb(n,k)*2**(n-k) < 3**n:
            raise ArithmeticError(('binomial bound', n))
        if 5*(n//2-k+1)*10 <= 7*n:
            raise ArithmeticError(('stage count', n))
    # AGP Theorem 5.5: compare 1+sqrt(D) and (4/3)^k.
    # 2*D = 2^k - 2^floor(k/2), including k=1.
    for k in range(1,12):
        if (2**k-2**(k//2))*9**k <= 2*(4**k-3**k)**2:
            raise ArithmeticError(('AGP comparison', k))
    # For k>=12, D>=2^(k-2), hence c(k)>=(3/2)-1/k>=17/12.
    if 8**12 >= 2**17*3**12:
        raise ArithmeticError('AGP tail')
    print('integer checks passed')


if __name__ == '__main__':
    main()
