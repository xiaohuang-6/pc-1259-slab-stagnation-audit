# PC-001259 — Slab Stagnation and Exchange Across the Transition Zone in a Hotter Early Earth

**Claim type:** `partial result`  
This repository contains a complete forensic audit, portable ISO C++17 repair (`solve_fixed.cpp.gz`), four rigorously proved theorems/identities (**Theorems 1–4**) with 90-dps `python-flint` (Arb/ACB) certifications, monotone Scharfetter–Gummel 1D/2D backward-Kolmogorov PDE cross-checks, primary-source reconciliation (`Goes et al. 2017`, `Agrusta et al. 2018`, `Li et al. 2025`), and an independent tamper-tested verification suite (`verify.sh`, `verify.py`).

It does **not** solve global 2D/3D compressible mantle convection with HeFESTo thermodynamics, the 450–590 km wadsleyite $\to$ majorite + ferropericlase plume-layering transition (`Li et al. 2025`), post-spinel Clapeyron-slope reversal above $\sim 2000\,^\circ\mathrm{C}$, plate-bending yield stresses, or global mass-conserving return flow; the full open problem remains unresolved.

## Headline Findings

1. **Archive audit & CRN repair (4,096/4,096 exact replay).** Variable-length early-exit `if (z > 0.5) break;` desynchronizes Common Random Numbers on **`4,096 / 4,096` (100.00%)** replicas (median first desync trial `1.0`, mean `49.70%` of trials affected). Repairing with a fixed per-trial random tape gives **`10.14×`** median variance reduction (fixed-$D$; `21.43×` at $h=0.125$, `22.55×` empirical 64-seed benchmark). Additional defects audited and repaired: fixed-$D$ FDT violation, ambiguous $\sigma_{\mathrm{step}} = \Delta t$ scaling, `setprecision(6)` truncation (`max_param_rel = 4.939e-06`, `max_out_rel = 4.901e-06`), broken `:nan`/`:inf` guard, discarded spare normal variates, `<bits/stdc++.h>`, dead macros/helpers, and silent `else` fallback.
2. **Theorem 1 (exact upward-exchange law & non-conservative return flow).** Closed-form Black–Scholes moments match 90-dps quadrature to $\le 1.709 \times 10^{-90}$ and pass KS tests across all 4,096 archived replicas ($p = 0.328$ control, $p = 0.287$ hotter). Pathwise identity $\hat{F}_d = e^{(\nu/3-\theta)h}(1-\hat{p}_{\mathrm{st}})$ holds to `1.110e-16` (control) and `2.989e-13` (hotter full-precision replay). Uncoupled return flow gives $\hat{F}_u > \hat{F}_d$ on `3,451 / 4,096` (84.25%) control and `3,880 / 4,096` (94.73%) hotter rows, while $\Delta\hat{F}_u > 0$ on `4,096 / 4,096` despite $\Delta\hat{p}_{\mathrm{st}} > 0$ on `2,477 / 4,096` and $\Delta\hat{F}_d < 0$ on `2,152 / 4,096`.
3. **Theorem 2 (exact Kramers barrier, FDT-violation inversion, horizon floor).** Exact barrier height $\Delta U(q,s)$ matches 90-dps Arb/ACB quadrature to $\le 1.105 \times 10^{-89}$. Fixed $D = 0.005$ cools $T_{\mathrm{eff}} = D/v$, inverting subcritical barrier hopping at $T = 40$ ($p_{\mathrm{pass}}^{\mathrm{fix}} = 0.4706 < p_{\mathrm{pass}}^0 = 0.7460 < p_{\mathrm{pass}}^{\mathrm{FDT}} = 0.9058$), flipping **`136 / 4,096`** replicas at $>4\sigma$ significance, and reversing the $h = 0.125$ ensemble mean $\langle\Delta p_{\mathrm{st}}\rangle$ from `+0.00135` to `-0.00083`. Exact zero-barrier finite-horizon stalling floor reaches `0.008013` (0.80%) at $(\nu,\theta,h)=(1,0.85,0.5)$.
4. **Theorem 3 (exact rescaled dichotomy & 4 certified witnesses).** Time rescaling $\tilde{t} = v t$ yields $\tilde{p}=p_0 e^{-\theta h}$, $\tilde{r}=r e^{-(\nu/3+2\theta)h}$, and the rigorous separable rollback lower bound $1 + x(0) \ge \exp((\tilde{r}/\tilde{p})I_0)$ ($I_0 = \frac{\sqrt{\pi}}{4}\operatorname{erf}(2)$, Arb diff $\le 4.860 \times 10^{-90}$). Four explicit witnesses agree across DOP853, C++ RK4 (`<= 9.24e-13`), 2D monotone Scharfetter–Gummel backward-Kolmogorov PDE, and repaired C++ CRN MC.
5. **Theorem 4 (primary-source audit).** Proves $P = \gamma\Delta\rho/(\alpha_0\rho_0^2 g H)$ is strictly independent of $\Delta T_{\mathrm{pot}}$ in Agrusta et al. (2018) Eqs. (4)–(6) (`-0.03644` at $-1\,\mathrm{MPa/K}$, `-0.10932` at $-3\,\mathrm{MPa/K}$), flags Eq. (2)'s omitted $1/(\rho_0 g)$ and $\pi/2$/clamping, parameter-range and viscosity-jump discrepancies (`150× → 400×` reported averages vs. `10 → 40` text), and minor typos (`rw-pr+mw`, `Scence.`).

## Repository Layout

| Path | Description |
| --- | --- |
| `proof.md` | Complete proofs, forensic audit tables, primary-source audit, and honest scope |
| `log.md` | Working log of iterations, discoveries, and fixes |
| `solve_fixed.cpp.gz` | Repaired portable ISO C++17 solver (`archive`, `repaired`, `single`, `det` modes) |
| `verify.sh` / `verify.py` | Independent verifier (manifest SHA, strict compile, 4,096-row audit, 64-row live C++ replay, 90-dps Arb checks, PDE/ODE checks, `--tamper` 15-test suite) |
| `check_output.txt` | Canonical deterministic output of `PYTHONDONTWRITEBYTECODE=1 bash verify.sh` |
| `manifest.json` | SHA-256 checksums of repository files |
| `archive/` | Exact originals (`solve.cpp`, `README.md`, `problem.json`) and lossless `gzip -9 -n` `results_0..3.json.gz` |
| `data/` | `archive_manifest.json`, `archive_audit.json`, `repaired_crn_and_fdt.json`, `theorems_1_2_3.json`, `literature_crosscheck.json` |
| `trace/events.jsonl` | Structured provenance trace |

## Reproduction

Requires Python 3 (with `numpy`, `scipy`, `mpmath`, `python-flint`) and an ISO C++17 compiler (`g++`).

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 bash verify.sh --tamper
```

Manual strict compilation of the repaired solver:

```bash
gzip -dc solve_fixed.cpp.gz > /tmp/solve_fixed.cpp
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror /tmp/solve_fixed.cpp -o /tmp/solve_fixed
# Optional OpenMP:
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror -fopenmp /tmp/solve_fixed.cpp -o /tmp/solve_fixed_omp
```

## Archive Provenance & Redaction

Original production archive: 4-task CPU array (`128` cores/task, `OMP_NUM_THREADS=128`), `1,024` replicas/shard $\times$ `10,000` trials/branch (`4,096` replicas total). Scheduler submission scripts, raw scheduler logs, and zero-byte sentinel files are omitted to avoid publishing cluster account or path metadata. SHA-256 hashes of both raw and compressed JSON shards are recorded in `data/archive_manifest.json`.

## License

Text and data: **CC BY 4.0**. Code: **Apache-2.0**.
