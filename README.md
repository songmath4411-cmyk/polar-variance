# On the Variance of the Weight Spectrum of Pre-Transformed Polar Codes

[Supplementary proofs (PDF)](proofs.pdf) · [Simulation code and data](code/) · [Reproduction instructions](code/README.md)

The supplement gives the proofs of Lemmas 1 and 4 and Propositions 1–4 in Section III. Equations (S6)–(S8) correspond to the three cases of Proposition 3. Equation (S9) gives the transition in Proposition 4.

## Reproducing the results

Download the repository using **Code → Download ZIP**, extract it, and open a terminal in the extracted directory. Python 3.9 or later is sufficient to check the examples and reproduce Tables I and II from the five supplied data files.

```sh
cd code
python3 -B joint_kernel.py
python3 -B verify_variance.py
```

The first command after changing directories evaluates Examples 1 and 2, giving 1/4 and 2^(-28). The second checks the joint probabilities and all 2,106 small-blocklength variances by exhaustive enumeration, then prints both tables. The largest relative error among the nonzero variances in Table I rounds to 1.33%.

Each CSV contains 10,000 trials for one code construction. To generate the observations from the original seeds, follow the [C++17 instructions](code/README.md). The simulation counts codewords independently of the probability recursion.

| File | Contents |
| --- | --- |
| [joint_kernel.py](code/joint_kernel.py) | Algorithm 1, the joint count distribution, and the three joint weight recursions |
| [check_joint_kernel.py](code/check_joint_kernel.py) | Direct enumeration of polar cosets at lengths 2, 4, and 8 |
| [verify_variance.py](code/verify_variance.py) | Exact moments, exhaustive tests, and statistics for Tables I and II |
| [count_min.cpp](code/count_min.cpp) | Monte Carlo generation, full spectra at length 32, and minimum-weight counts at lengths 128 and 512 |
