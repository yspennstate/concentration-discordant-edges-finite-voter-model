# Concentration of discordant edges in the finite voter model

Zenodo: [doi:10.5281/zenodo.24719731](https://doi.org/10.5281/zenodo.24719731) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible finite-state verification suites for *Concentration of discordant edges in the finite voter model*.

For the rate-one voter model on any finite simple $d$-regular graph with $N$ vertices and independent $\operatorname{Bernoulli}(u)$ initial opinions ($q = u(1 - u)$), we prove the universal deterministic-graph bounds
$$\operatorname{Var}_u(D_t) \le \frac{4 q (1 + 2t)}{N}, \qquad \mathbb{P}_u(|D_t - \mathbb{E}_u D_t| \ge a) \le 2 \exp\!\left(-\frac{N a^2}{2 + 8t + 4a/3}\right),$$
yielding concentration at scale $C_N \sqrt{t_N / N}$ whenever $C_N \to \infty$ and $\inf_N t_N > 0$ (settling the diverging-time form of equation~(1.9) in Avena et al., ALEA 2024). We also extend the variance bound to irregular graphs via $\sum_x \pi_x^2$, prove via exact complete-graph moments that $t/N$ scaling is sharp when degrees grow, and construct a cubic-graph counterexample showing why arbitrary times $t_N \to 0$ cannot be included.

## Repository contents

- `main.tex` / [`main.pdf`](main.pdf): Manuscript source and compiled PDF.
- `figures/`: Clean vector PDF figures (`fig1_universal_variance_bound.pdf`, `fig2_complete_graph_sharpness.pdf`, `fig3_exponential_tail_and_counterexample.pdf`).
- `explore.py`: Deterministic finite-state matrix-exponential and killed-walk verification across 44 graph cases (28,209 assertions) plus 65-digit complete-graph checks.
- `independent_audit.py`: Clean-room independent finite-state verification across 65 graph cases and 910 graph/time pairs (89,307 assertions).

## Reproducibility

```bash
python3 explore.py
python3 independent_audit.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
