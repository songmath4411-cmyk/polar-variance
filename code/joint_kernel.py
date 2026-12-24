"""Exact polar-coset recursions. Indices start at one; type order is 00,01,10,11.
Run with Python 3.9 or newer. Only the standard library is needed.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

ZERO = (0, 0, 0, 0)


def _validate(N, s, j):
    if any(type(x) is not int for x in (N, s, j)):
        raise TypeError("N, s, j must be integers")
    if N < 1 or N & (N - 1) or not (1 <= s <= N and 1 <= j <= N):
        raise ValueError("N must be a power of two and both indices in [1,N]")


def _local(bit, first_half):
    # The output lists contain left/right bits of one vector.
    if first_half:
        return ((bit, 0), (bit ^ 1, 1))
    return ((bit, bit),)


def kernel(N, s, j, n, m=None):
    """Return K_{s,j}(n,m) as a Fraction at output length N.

    Types use order 00, 01, 10, 11. A conditional query requires positive
    input mass. Omit m to get all expansion probabilities for a fixed type,
    as used internally by the recursion.
    """
    _validate(N, s, j)
    h = N // 2
    n = tuple(n)
    if (N == 1 or len(n) != 4 or any(type(x) is not int or x < 0 for x in n)
            or sum(n) != h):
        raise ValueError("N >= 2 and n must consist of four counts summing to N/2")
    s0 = s if s <= h else s - h
    j0 = j if j <= h else j - h
    if not any(t == n for t, _ in _types(h, s0, j0)):
        raise ValueError("The conditioning type n has zero probability")
    if m is None:
        return dict(_kernel(s <= h, j <= h, n, None))
    m = tuple(m)
    if len(m) != 4 or any(type(x) is not int or x < 0 for x in m) or sum(m) != N:
        raise ValueError("m must consist of four counts summing to N")
    return _kernel(s <= h, j <= h, n, m)


@lru_cache(maxsize=512)
def _kernel(first_s, first_j, n, target):
    # For a given n only these two half indicators affect the transition.
    counts = Counter({ZERO: 1})
    total = 1
    for uv, repetitions in enumerate(n):
        if repetitions == 0:
            continue
        u, v = divmod(uv, 2)
        A, B = _local(u, first_s), _local(v, first_j)
        for _ in range(repetitions):
            nxt = Counter()
            # Include even the paths that are pruned below.
            total *= len(A) * len(B)
            for z, count in counts.items():
                for (a, b), (c, d) in product(A, B):
                    t = list(z)
                    t[2*a + c] += 1
                    t[2*b + d] += 1
                    if target is None or all(x <= y for x, y in zip(t, target)):
                        nxt[tuple(t)] += count
            counts = nxt
            if not counts:
                return Fraction(0)
    if target is not None:
        return Fraction(counts[target], total)
    assert sum(counts.values()) == total
    return tuple((m, Fraction(c, total)) for m, c in counts.items())


def joint_type(N, s, j):
    """P_N(s,j) for independent draws, including s == j and s > j."""
    _validate(N, s, j)
    return dict(_types(N, s, j))


@lru_cache(maxsize=256)
def _types(N, s, j):
    if N == 1:
        return (((0, 0, 0, 1), Fraction(1)),)
    h = N // 2
    s0 = s if s <= h else s - h
    j0 = j if j <= h else j - h
    out = Counter()
    for n, p in _types(h, s0, j0):
        # Every n here has positive probability by construction.
        # The expansion uses current indices, not the reduced ones.
        for m, q in _kernel(s <= h, j <= h, n, None):
            out[m] += p * q
    return tuple(out.items())


def _binomial(n, numerator, divisor):
    k, rem = divmod(numerator, divisor)
    return 0 if rem or k < 0 or k > n else comb(n, k)


def gamma(N, s, j, D1, D2):
    """Gamma_N(s,j;D1,D2), for 1 <= s < j <= N."""
    _validate(N, s, j)
    if s >= j:
        raise ValueError("Gamma requires s < j")
    if any(type(x) is not int for x in (D1, D2)):
        raise TypeError("Weight arguments must be integers")
    return _gamma(N, s, j, D1, D2)


@lru_cache(maxsize=16384)
def _gamma(N, s, j, D1, D2):
    if not (0 <= D1 <= N and 0 <= D2 <= N):
        return Fraction(0)
    if N == 2:
        return Fraction(int(D1 == D2 == 1))
    h = N // 2
    ans = Fraction(0)
    if j <= h:
        for d1 in range(h + 1):
            b1 = _binomial(h-d1, D1-d1, 2)
            if not b1:
                continue
            for d2 in range(h + 1):
                b2 = _binomial(h-d2, D2-d2, 2)
                if b2:
                    ans += _gamma(h, s, j, d1, d2) * Fraction(
                        b1 * b2, 1 << (2*h - d1 - d2))
        return ans
    if s > h:
        if D1 % 2 or D2 % 2:
            return ans
        return _gamma(h, s-h, j-h, D1//2, D2//2)
    # In case (iii), the next length is h, so the next split is at h/2.
    for (n00, n01, n10, n11), p in _types(h, s, j-h):
        k = n10 + n11
        b0 = _binomial(n00, D1+D2-2*k-2*n01, 4)
        b1 = _binomial(n01, D1-D2+2*n01, 4)
        ans += p * Fraction(b0 * b1, 1 << (n00+n01))
    return ans


if __name__ == "__main__":
    # Examples 1 and 2 in Section III-C.
    n = (0, 0, 0, 2)
    m = (2, 0, 0, 2)
    k = kernel(4, 2, 2, n, m)
    assert k == joint_type(4, 2, 2)[m] == Fraction(1, 4)
    print("Example 1: K_{2,2}(n,m) = P_4(2,2,m) =", k)
    g = gamma(32, 10, 14, 4, 4)
    assert g == Fraction(1, 2**24) * gamma(16, 10, 14, 4, 4)
    assert g == Fraction(1, 2**24) * gamma(8, 2, 6, 2, 2)
    assert g == Fraction(1, 2**26) * k == Fraction(1, 2**28)
    print("Example 2: Gamma_32(10,14;4,4) =", g, "= 2^(-28)")
