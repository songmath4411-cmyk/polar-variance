"""Run with Python 3.9+. All row indices are one-based, as in Section III."""
from collections import Counter
import csv
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import comb, sqrt
from pathlib import Path
from statistics import mean, variance
from joint_kernel import gamma
from check_joint_kernel import check

here = Path(__file__).resolve().parent


def weight(i):
    return 1 << bin(i-1).count("1")


@lru_cache(None)
def p(N, i, d):
    if not weight(i) <= d <= N:
        return Q(0)
    if N == 1:
        return Q(1)
    h = N//2
    if i > h:
        return Q(0) if d % 2 else p(h, i-h, d//2)
    return sum((p(h, i, a)*Q(comb(h-a, (d-a)//2), 1 << (h-a))
                for a in range(d % 2, min(h,d)+1, 2)), Q(0))


@lru_cache(None)
def contained(N, i, j):
    """Mass of the states n01=0, n10+n11=weight(i) for independent cosets.
    This sums just the required transitions of Proposition 4. If i is in
    the first half, a minimum expansion of a places each 1 in exactly
    one copy. Its mask is zero off supp(a). A repeated nonzero b cannot
    fit. For a first-half b contained in a, its mask is uniquely fixed.
    If i is in the second half, a repeats. A first-half b needs a mask
    vanishing off supp(a), and a repeated b needs no additional mask.
    """
    if N == 1:
        return Q(1)
    h = N//2
    if i <= h:
        if j > h:
            return Q(0)
        return contained(h, i, j) / (1 << (N-weight(i)))
    if j <= h:
        return contained(h, i-h, j) / (1 << (h-weight(i-h)))
    return contained(h, i-h, j-h)


@lru_cache(None)
def min_gamma(N, i, j):
    """Proposition 3 at D1=D2=weight(i). No approximation or truncation."""
    h = N//2
    if i > h:
        return min_gamma(h, i-h, j-h)
    if j <= h:
        return min_gamma(h, i, j) / (1 << (2*(h-weight(i))))
    # Both weights equal the row minimum. Only k=weight(i), n01=0 survive.
    return contained(h, i, j-h) / (1 << (h-weight(i)))


def moments(N, A, d, fast=False):
    mu = var = Q(0)
    assert sorted(set(A)) == A and 1 <= d <= N
    for k, i in enumerate(A):
        if weight(i) > d:
            continue
        M = len(A)-1-k
        m = (1 << M)*p(N, i, d)
        mu += m
        var += m-m*m
        for ell, j in enumerate(A[k+1:], 1):
            if weight(j) > 2*d:
                continue  # keep the ORIGINAL rank ell
            if fast:
                assert weight(i) == d
                g = min_gamma(N, i, j)
            else:
                g = gamma(N, i, j, d, d)
            var += (1 << (2*M-ell))*g
    return mu, var


def exhaustive(N, A):
    """Exact ensemble: row-reduce the information rows of T at the pivots A.
    The free entries are precisely (i,j) with i in A, j outside A, j>i.
    Each reduced matrix has the same number of preimages: the unit upper
    triangular pivot block can be chosen arbitrarily. Enumerate each once.
    """
    rows = [sum(1 << b for b in range(N) if a & b == b) for a in range(N)]
    options = []
    for i in A:
        r = [rows[i-1]]
        for j in range(i+1, N+1):
            if j not in A:
                r += [x ^ rows[j-1] for x in r]
        options.append(r)
    count = 0
    first, second = Counter(), Counter()
    for basis in product(*options):
        words = [0]
        for row in basis:
            words += [x ^ row for x in words]
        spectrum = Counter(bin(x).count("1") for x in words)
        count += 1
        for d, c in spectrum.items():
            first[d] += c
            second[d] += c*c
    for d in range(1,N+1):
        mu = Q(first[d], count)
        yield d, mu, Q(second[d], count)-mu*mu


def verify():
    check()
    for N in (2,4,8,16):
        for i in range(1,N):
            for j in range(i+1,N+1):
                d = weight(i)
                assert min_gamma(N,i,j) == gamma(N,i,j,d,d), (N,i,j)
    for N in (2,4,8):
        checked = positive = 0
        for mask in range(1, 1 << N):
            A = [i+1 for i in range(N) if mask >> i & 1]
            for d, mu, var in exhaustive(N,A):
                assert moments(N,A,d) == (mu,var), (N,A,d,mu,var)
                checked += 1
                positive += int(var>0)
        print("N", N, "exact variance checks", checked, "positive", positive)


def info(N, family):
    def score(i):
        if family == "RM":
            return weight(i)
        return sum(2**(k/4) for k in range(N.bit_length()-1) if (i-1)>>k & 1)
    order = sorted(range(1,N+1), key=score, reverse=True)
    assert score(order[N//2-1]) > score(order[N//2])
    return sorted(order[:N//2])


CASES = (("RM",32,32,(8,10,12)), ("PW",32,33,(4,8,10)),
         ("RM",128,128,(16,)), ("PW",128,129,(8,)), ("RM",512,512,(32,)))
TRIALS = 10000


def observations(family,N,seed,ds):
    file = here / f"{family.lower()}{N}-10k.csv"
    counts = {d: [] for d in ds}
    with file.open() as f:
        for t,row in enumerate(csv.DictReader(f),1):
            assert row["family"]==family
            assert [int(row[k]) for k in ("N","K","seed","trial")]==[N,N//2,seed,t]
            if N==32:
                spectrum = [int(row[f"w{d}"]) for d in range(33)]
                assert sum(spectrum)==65536 and spectrum[0]==1
                assert spectrum==spectrum[::-1] and not any(spectrum[1::2])
                assert min(i for i in range(1,33) if spectrum[i])==ds[0]
                for d in ds:
                    counts[d].append(spectrum[d])
            else:
                assert int(row["d"])==ds[0] and int(row["count"])>0
                counts[ds[0]].append(int(row["count"]))
    assert all(len(x)==TRIALS for x in counts.values())
    return counts


def results():
    spread = []
    errors = []
    print("Table I: code, d, exact mean, exact variance, sample variance, relative error (%)")
    for family,N,seed,ds in CASES:
        A = info(N,family)
        assert min(map(weight,A))==ds[0]
        # The last minimum row has only information positions to its right,
        # so its original word is present for every upper triangular T.
        last = max(i for i in A if weight(i)==ds[0])
        assert all(j in A for j in range(last+1,N+1))
        counts = observations(family,N,seed,ds)
        for d in ds:
            mu,var = moments(N,A,d,fast=(N>32))
            if N==32 and d==ds[0]:
                assert (mu,var)==moments(N,A,d,fast=True)
            y = counts[d]
            n = len(y)
            v = Q(n*sum(x*x for x in y)-sum(y)**2,n*(n-1))
            assert v==variance(map(Q,y))
            error = "--"
            if var:
                errors.append(100*abs(v/var-1))
                error = f"{float(errors[-1]):.2f}"
            else:
                assert not v and mean(y)==mu
            print(f"{family}({N},{N//2}) {d} {float(mu):.2f} {float(var):.2f} {float(v):.2f} {error}")
            if d==ds[0]:
                out = [f"{family}({N},{N//2})",f"{100*sqrt(var)/float(mu):.2f}"]
                for tol in (10,15):
                    eps = Q(tol,100)
                    lower = max(Q(0),1-var/(eps*mu)**2)
                    hits = sum(abs(x-mu)<=eps*mu for x in y)
                    out.extend([f"{int(10000*lower)/100:.2f}",f"{100*hits/n:.2f}"])
                spread.append(out)
    print("Maximum relative error for nonzero variances (%)",float(max(errors)))
    print("Table II: code, CV, lower/observed at 10%, lower/observed at 15% (all in %)")
    for row in spread:
        print(*row)


if __name__=="__main__":
    verify()
    results()
