# Reproducing Section IV

Run the following commands from the code directory.

## Examples and input conventions

    python3 -B joint_kernel.py

Indices start at one. In `kernel(N, s, j, n, m)`, N = 2h is the output length.
The count vectors use the order (00, 01, 10, 11). Their entries sum to h
for n and to N for m. Omitting m returns the full conditional distribution.
Both calls reject n if it has zero probability for the two reduced indices.
The recursion itself visits only input counts of positive probability.

## Run the checks

Use Python 3.9 or newer.
Only the standard library is used. Run without -O so that assertions are active.

    python3 -B verify_variance.py

This checks the supplied CSVs, prints the statistics in table order and runs
the exact comparisons. To regenerate the individual observations independently,
use a C++17 compiler. The commands below use GCC or Clang in a macOS or Linux shell and write new copies under `regenerated/`.

    mkdir -p regenerated
    c++ -O3 -std=c++17 count_min.cpp -o regenerated/count_min
    regenerated/count_min RM full32 10000 32 > regenerated/rm32-10k.csv
    regenerated/count_min PW full32 10000 33 > regenerated/pw32-10k.csv
    regenerated/count_min RM 128 10000 128 > regenerated/rm128-10k.csv
    regenerated/count_min PW 128 10000 129 > regenerated/pw128-10k.csv
    regenerated/count_min RM 512 10000 512 > regenerated/rm512-10k.csv
    for f in *-10k.csv; do cmp "$f" "regenerated/$f"; done


The last argument is the seed for std::mt19937_64. Each CSV row represents one
independent draw under the model, with reproducible pseudorandom bits. Only the
information rows of T affect the code, so the counter draws only those rows.
Their diagonal entries are one. RM selects the N/2 largest row weights. PW uses
the N/2 largest sums of b_k 2^(k/4), where b_k is bit k of the zero-based
index and k=0 is the least significant bit. The polar transform is the Kronecker
power of [[1,0],[1,1]] without a bit reversal.

## Independent checks

1. For N in {2,4,8}, check_joint_kernel.py enumerates coset pairs. It compares
   the conditional kernel, joint count distribution and all joint weight
   probabilities to the recursions. Zero-probability targets are included.
2. For the same N, verify_variance.py tests every nonempty information set A
   and every positive weight d. The number of comparisons is
   2(2^2-1) + 4(2^4-1) + 8(2^8-1) = 2106. Row reduction of the information rows
   of T leaves a unit pivot at each index of A and free entries only at (i,j)
   with i in A and j outside A, j>i. Every reduced matrix has the same number
   of preimages because the original unit upper triangular pivot block can be
   chosen freely and then uniquely restores the unreduced rows. The remaining
   rows of T are irrelevant. Every message is encoded for each representative.
   Population variances and the recursion are compared as exact fractions.
3. At N=32 the full recursion is used for all displayed weights. Each row
   of the CSV contains the complete spectrum for one sampled matrix.
   A generator basis is computed by applying the binary submask rule for the
   polar transform, then all 65,536 messages are enumerated in Gray order.
   The tree counter independently checks the minimum count in every draw.
   The different weights for a given construction are evaluated on the same
   matrices, so the errors at those weights need not be independent.
4. The length-128 and length-512 cases evaluate Section III at the minimum row weight d. The
   specialized computation is checked against the full joint recursion for
   every s<j at N in {2,4,8,16} and d equal to the weight of row s.
   In case (i) both half weights must equal d, leaving a factor 2^(2d-2h).
   Case (ii) halves both weights. In case (iii) only k=d and n01=0 contribute,
   leaving 2^(d-h) times the probability that a has weight d and the support
   of e is contained in that of a. The function contained sums these states
   directly using the four expansions in Section III-C. No tiny probabilities
   are discarded. The rank of each index in the full ordered list is assigned before filtering.
5. The Monte Carlo counter does not call the variance or probability recursion.
   It searches the message tree, tracking the minimum Hamming cost of a polar
   completion with an unrestricted suffix. The two costs for a bit are stored
   as their difference. A left child minimizes over the unknown right bit.
   A right child uses the known left word. A branch is dropped only when its
   lower bound exceeds d. The cost at a leaf is the actual Hamming weight.
   No list cap is used. At N=32 the program also checks every draw against
   direct encoding of all 65,536 messages.

## Reporting

Each ensemble has 10,000 independent draws. The sample variance uses divisor
9,999. Table I gives the ensemble mean, exact variance, sample variance, and
the absolute difference between the variances divided by the exact variance
as a percentage. For the zero-variance case this relative error is undefined.
All calculations use unrounded values. The numerical comparisons at several
weights for length 32 use the same draws, so they are not independent trials.

For Table II, d is the minimum row weight among the information rows. For
each tested information set, all positions following the last row of that
weight are information positions. Thus this minimum-weight row is always
present in the code after elimination, and the minimum distance is preserved.
Both the empirical fractions and the Chebyshev bounds use the exact mean.
For each tolerance (10% and 15%), a draw counts as a hit when the absolute
deviation is at most that fraction of the mean. Bounds are computed from
exact rationals and rounded down to two decimal places as percentages.
For PW(32,16), zero variance implies the count is constant. The thresholds
are choices for this experiment and are not attributed to Li et al.

The reference settings and observation appear in Li et al., ISIT 2021,
[Section IV](https://doi.org/10.1109/ISIT45174.2021.9517933). The later
[Remark 3](https://doi.org/10.1109/ISIT54713.2023.10206539) explains why relative
fluctuations matter. The CSV observations here are new simulations.
