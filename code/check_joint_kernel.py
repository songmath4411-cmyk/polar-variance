"""Run with python3 check_joint_kernel.py next to joint_kernel.py."""
from collections import Counter
from fractions import Fraction
from itertools import product
from joint_kernel import kernel, joint_type, gamma, _kernel


def cosets(N):
    # Direct generator rows of F^{tensor log2(N)}, then enumerate all suffixes.
    rows = [sum(1 << b for b in range(N) if (a & b) == b) for a in range(N)]
    suffix = [0]
    result = {}
    for i in range(N, 0, -1):
        result[i] = [rows[i-1] ^ x for x in suffix]
        suffix += result[i]
    return result


def joint_counts(N, x, y):
    v = [0]*4
    for i in range(N):
        v[2*((x >> i) & 1) + ((y >> i) & 1)] += 1
    return tuple(v)


def frequencies(c):
    return {key: Fraction(v, sum(c.values())) for key,v in c.items()}


def expand(h, i, x):
    if i > h:
        return [x | (x << h)]
    return [(x ^ c) | (c << h) for c in range(1 << h)]


def check_entries(N, C):
    """Condition an enumeration of full coset pairs on their recovered input counts."""
    h = N // 2
    mask = (1 << h) - 1
    targets = [(a, b, c, N-a-b-c) for a in range(N+1)
               for b in range(N-a+1) for c in range(N-a-b+1)]
    checked = zeros = 0
    for s, j in product(C, repeat=2):
        groups = {}
        for x, y in product(C[s], C[j]):
            a = (x & mask) ^ (x >> h) if s <= h else x & mask
            e = (y & mask) ^ (y >> h) if j <= h else y & mask
            n = joint_counts(h, a, e)
            groups.setdefault(n, Counter())[joint_counts(N, x, y)] += 1
        for n, counts in groups.items():
            total = sum(counts.values())
            assert kernel(N,s,j,n) == frequencies(counts), (N,s,j,n)
            for m in targets:
                p = kernel(N, s, j, n, m)
                assert p == Fraction(counts[m], total), (N, s, j, n, m, p)
                checked += 1
                zeros += int(p == 0)
    print("N =", N, "conditional entries:", checked, "including zeros:", zeros)


def check():
    kernels = types = weights = 0
    for N in (2, 4, 8):
        h = N // 2
        # All ordered half-length bit strings, including permutations of each type.
        for x,y in product(range(1 << h), repeat=2):
            n = joint_counts(h, x, y)
            for s,j in product((h, h+1), repeat=2):
                c = Counter(joint_counts(N, a, b) for a,b in
                            product(expand(h,s,x), expand(h,j,y)))
                # Test the local expansion for arbitrary input strings. The
                # public conditional kernel is tested on its support above.
                assert dict(_kernel(s <= h, j <= h, n, None)) == frequencies(c), (N,s,j,n)
                kernels += 1
        C = cosets(N)
        check_entries(N, C)
        for s,j in product(C, repeat=2):
            counts = Counter(joint_counts(N,x,y) for x,y in product(C[s],C[j]))
            assert joint_type(N,s,j) == frequencies(counts), (N,s,j)
            types += 1
            if s >= j:
                continue
            dist = frequencies(Counter((bin(x).count("1"), bin(x^w).count("1"))
                                       for x,w in product(C[s],C[j])))
            for d,e in product(range(N+1),repeat=2):
                assert gamma(N,s,j,d,e) == dist.get((d,e),0), (N,s,j,d,e)
                weights += 1
    for target in (None, (2, 0, 0, 0)):
        try:
            kernel(2, 1, 2, (1, 0, 0, 0), target)
        except ValueError as err:
            assert "zero probability" in str(err)
        else:
            raise AssertionError("Undefined conditioning event was accepted")
    print("All checks passed:", kernels, "expansions,", types,
          "type distributions,", weights, "weight probabilities.")


if __name__ == "__main__":
    check()
