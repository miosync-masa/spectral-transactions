"""Reproduce the three-party benchmark and the two-cell comparison with NumPy."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path

import numpy as np


def resources():
    shared = np.zeros((4, 4, 4), dtype=int)
    triangle = np.zeros_like(shared)
    for i in range(4):
        shared[i, i, i] = 1
    for i, j, k in product(range(2), repeat=3):
        triangle[2*i+j, 2*j+k, 2*k+i] = 1
    a, b, c = np.arange(12).reshape(3, 2, 2) - 3
    assert np.einsum("abc,a,b,c", triangle, a.ravel(), b.ravel(), c.ravel()) == np.trace(a @ b @ c)
    return shared, triangle


def entropy(prob):
    p = prob[prob > 1e-14]
    return float(-p @ np.log2(p))


def slice_determinant(tensor):
    """Sparse polynomial det(sum_i x_i T_i), with exact integer coefficients."""
    n = tensor.shape[0]
    coeff = Counter()
    for perm in permutations(range(n)):
        sign = (-1) ** sum(perm[i] > perm[j] for i in range(n) for j in range(i+1, n))
        for terms in product(*(np.flatnonzero(tensor[:, i, perm[i]]) for i in range(n))):
            powers = tuple(terms.count(i) for i in range(n))
            coeff[powers] += sign * math.prod(int(tensor[a, i, perm[i]]) for i, a in enumerate(terms))
    return {k: v for k, v in coeff.items() if v}


def diagnostics(tensor):
    n = tensor.shape[0]
    spectra, en = [], []
    for i in range(3):
        m = np.moveaxis(tensor, i, 0).reshape(n, -1) / np.linalg.norm(tensor)
        p = np.linalg.eigvalsh(m @ m.conj().T)
        np.testing.assert_allclose(p, np.full(n, 1/n))
        spectra.append(p.tolist())
        pair = (m.T @ m.conj()).reshape(n, n, n, n)
        pt = pair.transpose(0, 3, 2, 1).reshape(n*n, n*n)
        en.append(float(np.log2(abs(np.linalg.eigvalsh(pt)).sum())))
    return {"single_spectra": spectra, "cut_ranks": [n]*3,
            "single_entropies": list(map(entropy, map(np.asarray, spectra))),
            "singleton_quantum_log2": math.log2(n),  # all three dimension bounds attained
            "complement_log_negativities": en,
            "det_coefficients_by_powers": {str(k): v for k, v in slice_determinant(tensor).items()}}


def crofton(points):
    # d([x,y]) = (1/2) integral_0^pi |<x-y,n(theta)>| dtheta.
    angles = np.arange(32768) * np.pi / 32768
    directions = np.stack([np.cos(angles), np.sin(angles)])
    projections = np.asarray(points) @ directions
    edges = [(0, 1), (1, 2), (2, 0)]
    lengths = np.array([np.linalg.norm(np.subtract(points[a], points[b])) for a, b in edges])
    atoms = (lengths + np.roll(lengths, 1) - np.roll(lengths, -1)) / 2
    np.testing.assert_allclose([atoms[a]+atoms[b] for a,b in edges], lengths)
    one_ghz = np.pi/2 * np.ptp(projections, axis=0).mean()
    triangle = sum(np.pi/2 * abs(projections[a]-projections[b]).mean() for a,b in edges)
    perimeter = float(sum(lengths))
    np.testing.assert_allclose([2*one_ghz, triangle], perimeter, atol=1e-7, rtol=0)
    return {"points": points, "singleton_cut_measure_ABC": atoms.tolist(),
            "perimeter": perimeter, "quadrature_G": 2*one_ghz, "quadrature_M": triangle}


def zero_codeword():
    # Stabilizer projector for the five-qubit perfect code, input logical |0>.
    state = np.zeros(32)
    state[0] = 1
    for paulis in ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]:
        op = np.ones((1, 1))
        for p in paulis:
            op = np.kron(op, {"I": np.eye(2), "X": [[0, 1], [1, 0]], "Z": np.diag([1, -1])}[p])
        state = state + op @ state
    state /= np.linalg.norm(state)
    t = state.reshape((2,)*5)
    for i in range(5):
        for j in range(i):
            m = np.moveaxis(t, (i,j), (0,1)).reshape(4,8)
            np.testing.assert_allclose(m @ m.T, np.eye(4)/4, atol=1e-14)
    return t.reshape(16,2)


def two_cell_s2(left, right):
    # Contract one internal bond. Thin QR preserves the nonzero Schmidt values.
    a = np.linalg.qr(left, mode="r")
    b = np.linalg.qr(right, mode="r")
    squared = np.linalg.svd(a @ b.T, compute_uv=False)**2
    p = squared / squared.sum()
    return float(-np.log2(p @ p))


def network_comparison():
    seed = 20261214
    rng = np.random.default_rng(seed)
    code = zero_codeword()
    happy = two_cell_s2(code, code)
    np.testing.assert_allclose(happy, 1.0)
    data = []
    for d in [2, 3, 4]:
        samples = []
        for _ in range(64):
            shape = (d**4, d)
            # Normalization cancels after the bond contraction.
            cells = [rng.normal(size=shape)+1j*rng.normal(size=shape) for _ in range(2)]
            samples.append(two_cell_s2(*cells))
        assert max(samples) <= math.log2(d)+1e-12
        data.append({"D": d, "min_cut_bits": math.log2(d), "mean_S2": np.mean(samples),
                     "sample_sd": np.std(samples, ddof=1), "raw_S2": samples})
    return {"seed": seed, "samples_per_D": 64, "happy_fixed_bulk_D2_S2": happy, "haar": data}


def transaction_midpoints():
    # Powers of GHZ_4, EPR_AB and EPR_BC. The proof reduces all ratios
    # of spectral log-prices to their extrema at the three flattenings.
    resources = {"X": (1,6,10), "Y": (1,0,0), "U": (1,2,2), "V": (1,0,1)}
    profiles = {name: (2*g+a, 2*g+a+b, 2*g+b) for name,(g,a,b) in resources.items()}
    factors = {}
    for x,y in combinations(resources, 2):
        ratios = [Fraction(j,i) for i,j in zip(profiles[x], profiles[y])]
        factors[x+y] = max(ratios)/min(ratios)
    step = Fraction(3,2)
    assert factors == {"XY": step**2, "XU": step, "XV": step,
                       "YU": step, "YV": step, "UV": step}
    return {"generator_powers": resources, "cut_log_profiles_ABC": profiles,
            "round_trip_factors": {k:str(v) for k,v in factors.items()}}


def main():
    g, m = resources()
    a = diagnostics(g)
    b = diagnostics(m)
    np.testing.assert_allclose(a["complement_log_negativities"], 0, atol=1e-12)
    np.testing.assert_allclose(b["complement_log_negativities"], 1, atol=1e-12)
    assert slice_determinant(g) == {(1,1,1,1): 1}
    square = {(2,0,0,2): 1, (1,1,1,1): -2, (0,2,2,0): 1}
    assert slice_determinant(m) in [square, {k: -v for k,v in square.items()}]
    # Columns are GHZ_2, AB, BC, CA. Removing the first column gives
    # a 3x3 minor of determinant 2, hence the displayed primitive kernel is full.
    cut_map = np.array([[1,1,0,1], [1,1,1,0], [1,0,1,1]])
    trade = np.array([-2,1,1,1])
    np.testing.assert_array_equal(cut_map @ trade, np.zeros(3, dtype=int))
    assert abs(round(np.linalg.det(cut_map[:,1:]))) == 2
    geometry = [crofton(p) for p in [[[0,0],[3,0],[0,4]], [[0,0],[4,0],[2,2*math.sqrt(3)]],
                                      [[0,0],[1,0],[3,0]], [[0,0],[0,0],[2,0]], [[0,0]]*3]]
    data = {"numpy": np.__version__, "GHZx2": a, "EPR_triangle": b,
            "placements": geometry, "two_cell": network_comparison(),
            "equal_cut_integer_kernel_ghz_ab_bc_ca": trade.tolist(),
            "transaction_midpoints": transaction_midpoints()}
    Path(__file__).with_name("results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
