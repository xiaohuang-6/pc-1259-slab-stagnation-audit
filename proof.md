# Proof and Forensic Audit: PC-001259

**Problem:** Slab stagnation and exchange across the transition zone in a hotter early Earth (`PC-001259`).  
**Claim type:** **Partial result** (rigorous analysis, exact identities, 90-dps Arb/ACB certifications, portable ISO C++17 repair, 2D backward-Kolmogorov PDE cross-checks, and primary-source verification of the archived reduced stochastic model; does **not** resolve the full global mantle convection problem).

---

## 0. Model Definition (`archive/solve.cpp`, lines 122–144)

For shard $s_h \in \{0,1,2,3\}$ and replica $i \in \{0,\dots,1023\}$ (`4,096` replicas total), seed $\mathrm{seed} = 1259 \cdot 10^9 + s_h \cdot 10^6 + i$ initializes `std::mt19937_64`. Four parameters are drawn independently and uniformly:

$$s \in [0.25, 1.15], \qquad \theta \in [0.20, 0.85], \qquad r \in [0.05, 1.15], \qquad \nu \in [1.0, 3.0],$$

named `barrier`, `thinning`, `retreat`, and `viscosity_sensitivity`, respectively. Resetting the PRNG state to right after those four draws for each branch $m \in \{0, 1\}$, the heating coordinate is $h = m (s_h + 1)/8 \in \{0, 0.125, 0.25, 0.375, 0.50\}$, with

$$\eta(h) = e^{-\nu h}, \qquad v(h) = \eta(h)^{-1/3} = e^{\nu h / 3}, \qquad \tau(h) = e^{-\theta h}, \qquad b_r(h) = r\,\tau(h)^2 = r\,e^{-2\theta h}.$$

Over $N_t = 10{,}000$ trials with time step $\Delta t = 0.01$, horizon $T = 400\Delta t = 4.0$, barrier width $w = 0.22$, rollback width $w_r = 0.50$, lognormal spread $\sigma = 0.30$, threshold factor $c_u = 0.65$, and exit boundary $z_{\mathrm{exit}} = 0.5$:

1. Draw $G_0 \sim \mathcal{N}(0,1)$, set $p = \tau(h) e^{\sigma G_0}$, $x_0 = 0$, $z_0 = -1$.
2. For $t = 0,\dots,399$:
   $$x_{t+1} = x_t + \Delta t\,b_r(h)\,e^{-(z_t/w_r)^2}, \qquad z_{t+1} = z_t + \Delta t\,v(h)\!\left(\frac{p}{1+x_{t+1}} - s\,e^{-(z_t/w)^2}\right) + \sigma_{\mathrm{step}}\,G_{t+1},$$
   with $\sigma_{\mathrm{step}} = 0.01$ (matching Euler–Maruyama noise amplitude $\sigma_{\mathrm{SDE}} = \sigma_{\mathrm{step}}/\sqrt{\Delta t} = 0.1$, diffusivity $D = \sigma_{\mathrm{SDE}}^2 / 2 = 0.005$); break immediately if $z_{t+1} > 0.5$.
3. Record passage (`flux += v * tau`) if $z > 0.5$, else increment `stuck`.
4. Independently draw $G_{\mathrm{up}} \sim \mathcal{N}(0,1)$ and accumulate `up += v * max(0, exp(sigma * G_up) - c_u * s)`.

The reported branch tuple is $[h, \hat{p}_{\mathrm{st}}(h), \hat{F}_d(h), \hat{F}_u(h)]$ serialized at default `std::ostringstream` precision (6 significant digits).

---

## 1. Theorem 1 — Exact Upward-Exchange Law, Downward-Flux Factorization, and Non-Conservative Return-Flow Structure

### Statement

For every replica $(s, \theta, r, \nu)$ and heating coordinate $h \ge 0$:

1. **(Pathwise downward-flux identity)**  
   $$\hat{F}_d(h) = v(h)\tau(h)\bigl(1 - \hat{p}_{\mathrm{st}}(h)\bigr) = e^{(\nu/3 - \theta)h}\bigl(1 - \hat{p}_{\mathrm{st}}(h)\bigr).$$
   In particular, $\hat{F}_d(0) + \hat{p}_{\mathrm{st}}(0) = 1$ identically.

2. **(Closed-form upward-exchange moments)**  
   Let $K = c_u s = 0.65 s > 0$ and $d = -\ln(K)/\sigma$. Because $G_{\mathrm{up}} \sim \mathcal{N}(0,1)$ is independent of $(z_t, x_t, \tau, r)$:
   $$\mathbb{E}[\hat{F}_u(h)] = v(h)\,\mu_u(s), \qquad \mu_u(s) = e^{\sigma^2/2}\Phi(d + \sigma) - K\,\Phi(d),$$
   $$\mathbb{E}[\hat{F}_u(h)^2] = v(h)^2\,\mu_{u,2}(s), \qquad \mu_{u,2}(s) = e^{2\sigma^2}\Phi(d + 2\sigma) - 2 K e^{\sigma^2/2}\Phi(d + \sigma) + K^2\Phi(d),$$
   $$\mathrm{Var}[\hat{F}_u(h)] = \frac{v(h)^2}{N_t}\bigl(\mu_{u,2}(s) - \mu_u(s)^2\bigr).$$

3. **(Exchange-ratio decoupling & asymptotic mass-imbalance ceiling)**  
   $$\frac{\mathbb{E}[\hat{F}_u(h)]}{\mathbb{E}[\hat{F}_u(0)]} = e^{\nu h / 3} > 1 \quad (\forall h > 0), \qquad \frac{\hat{F}_d(h)/\hat{F}_d(0)}{\hat{F}_u(h)/\hat{F}_u(0)} = e^{-\theta h}\,\frac{1 - \hat{p}_{\mathrm{st}}(h)}{1 - \hat{p}_{\mathrm{st}}(0)}\,\frac{\hat{F}_u(0)/v(0)}{\hat{F}_u(h)/v(h)}.$$
   The expected return-flow imbalance is $\Delta M(h) = \mathbb{E}[\hat{F}_u(h)] - \mathbb{E}[\hat{F}_d(h)] = v(h)\bigl[\mu_u(s) - e^{-\theta h} p_{\mathrm{pass}}(h)\bigr]$. Whenever $p_{\mathrm{pass}}(h) < e^{\theta h}\mu_u(s)$, upward exchange exceeds downward slab flux.

### Proof

Part (1) follows immediately from line 138 of `archive/solve.cpp`: each of the $N_t$ trials either increments `flux` by the constant $v(h)\tau(h)$ or increments `stuck` by $1$, so `flux` equals $(N_t - \mathrm{stuck})\,v(h)\tau(h)$.

For Part (2), the event $e^{\sigma G} > K$ is equivalent to $G > \ln(K)/\sigma = -d$. For any $a \in \mathbb{R}$, completing the square in the standard Gaussian density gives
$$\int_{-d}^{\infty} e^{a g}\,\frac{e^{-g^2/2}}{\sqrt{2\pi}}\,dg = e^{a^2/2}\int_{-d}^{\infty}\frac{e^{-(g-a)^2/2}}{\sqrt{2\pi}}\,dg = e^{a^2/2}\bigl(1 - \Phi(-d - a)\bigr) = e^{a^2/2}\Phi(d + a).$$
Evaluating at $a = 0, \sigma, 2\sigma$ yields:
$$\mu_u(s) = \int_{-d}^{\infty} (e^{\sigma g} - K)\phi(g)\,dg = e^{\sigma^2/2}\Phi(d+\sigma) - K\Phi(d),$$
$$\mu_{u,2}(s) = \int_{-d}^{\infty} (e^{2\sigma g} - 2Ke^{\sigma g} + K^2)\phi(g)\,dg = e^{2\sigma^2}\Phi(d+2\sigma) - 2Ke^{\sigma^2/2}\Phi(d+\sigma) + K^2\Phi(d).$$
Independence and identical distribution across the $N_t$ trials yield the exact mean and variance scaled by $v(h)$ and $v(h)^2/N_t$.

Part (3) follows directly by dividing (1) by (2); since $\nu \in [1, 3]$ and $h > 0$, $e^{\nu h/3} > 1$ unconditionally, regardless of `barrier`, `thinning`, or `retreat`. Note also that $\mu_u(s) > 0$ for all finite $s > 0$, whereas $p_{\mathrm{pass}}(h)$ decays super-exponentially as $s \to \infty$ (and shrinks with $e^{-\theta h}$ when $\theta > 0$), forcing $\Delta M(h)/(\mathbb{E}[\hat{F}_u(h)]) \to 1$. $\square$

### Numerical & Archive Verification (90-dps Arb/ACB + 4,096 Replicas)

- **Closed-form vs. 90-dps quadrature** (`data/theorems_1_2_3.json`): across $s \in \{0.25, 0.5, 0.7, 0.9, 1.15\}$, agreement holds to $\le 1.709 \times 10^{-90}$:
  - $s = 0.25$: $\mu_u = 0.88352785991379666113\ldots$, $\mathrm{Var}_u = 0.10304307940755381317\ldots$ (diff $\le 1.121 \times 10^{-90}$).
  - $s = 1.15$: $\mu_u = 0.31589113201994536953\ldots$, $\mathrm{Var}_u = 0.08949609377527453809\ldots$ (diff $\le 1.709 \times 10^{-90}$).
  - At $s = 1.15, h = 0, r = 0.05$, $\mu_u = 0.315891$ while deterministic $p_{\mathrm{pass}} = 0.206850$ (excess upward flux); at $s = 0.25, h = 0, r = 0.05$, $\mu_u = 0.883528 < 0.991510 = p_{\mathrm{pass}}$ (deficit upward flux).
- **Archive `4,096`-replica KS test on standardized $z$-scores** $(\hat{F}_u - v\mu_u)/(v\sqrt{\mathrm{Var}_u/N_t})$:
  - Control ($h=0$): mean $-0.008971$, std $1.012912$, max $|z| = 3.769$, KS $= 0.014793$ ($p = 0.328$).
  - Hotter ($h>0$): mean $-0.007018$, std $0.984820$, max $|z| = 3.472$, KS $= 0.015347$ ($p = 0.287$).
- **Exact flux identity across all `4,096` replicas:**
  - Control: $\max|\hat{F}_d(0) - (1 - \hat{p}_{\mathrm{st}}(0))| = 1.110 \times 10^{-16}$ (archive and full-precision replay).
  - Hotter: $\max|\hat{F}_d(h) - v\tau(1 - \hat{p}_{\mathrm{st}}(h))| = 4.977 \times 10^{-6}$ (archived `setprecision(6)` output vs. exact PRNG parameters; $5.705 \times 10^{-6}$ when recomputed from the 6-sig-fig truncated archived parameters) vs. $2.989 \times 10^{-13}$ (full-precision `solve_fixed` replay; $O(N_t \epsilon_{\mathrm{mach}})$ summation rounding from accumulating $N_t = 10{,}000$ copies of $v\tau$).
- **Non-conservative return flow & sign divergence (`4,096` archive replicas):**
  - $\hat{F}_u > \hat{F}_d$ on **`3,451 / 4,096` (84.25%)** control rows and **`3,880 / 4,096` (94.73%)** hotter rows (`1,005 / 1,024` = **98.14%** at $h = 0.5$).
  - $\Delta \hat{F}_u > 0$ on **`4,096 / 4,096` (100.00%)** rows, while $\Delta \hat{p}_{\mathrm{st}} > 0$ on **`2,477 / 4,096` (60.47%)** rows and $\Delta \hat{F}_d < 0$ on **`2,152 / 4,096` (52.54%)** rows — demonstrating how an uncoupled upward proxy systematically masks falling downward slab flux.

---

## 2. Theorem 2 — Exact Barrier Potential, Kramers Rate, FDT-Violation Inversion, and Horizon-Truncation Floor

Consider the continuum overdamped Langevin SDE corresponding to line 136 at fixed rollback $x \ge 0$ (so $q = p/(1+x) > 0$) and diffusivity $D = \sigma_{\mathrm{SDE}}^2/2$:

$$dz = v\bigl(q - s\,e^{-(z/w)^2}\bigr)\,dt + \sqrt{2D}\,dW_t = -v\,U'(z)\,dt + \sqrt{2D}\,dW_t, \qquad U(z) = \int_0^z \bigl(s\,e^{-(\zeta/w)^2} - q\bigr)\,d\zeta.$$

### Statement

1. **(Equilibria & exact barrier height)**  
   A saddle-node bifurcation occurs at $q = s$ ($z = 0$). For $0 < q < s$, there is a unique stable stagnant well $z_- = -w\sqrt{\ln(s/q)}$ and a unique unstable saddle $z_+ = +w\sqrt{\ln(s/q)}$, with equal curvature magnitude $|U''(z_\pm)| = \frac{2q}{w}\sqrt{\ln(s/q)}$ and exact barrier height
   $$\Delta U(q, s) := U(z_+) - U(z_-) = w\sqrt{\pi}\,s\,\operatorname{erf}\!\bigl(\sqrt{\ln(s/q)}\bigr) - 2 w q \sqrt{\ln(s/q)} > 0,$$
   strictly decreasing in $q$ since $\partial_q \Delta U = -2w\sqrt{\ln(s/q)} < 0$.

2. **(Kramers rate & FDT-violation inversion)**  
   The one-dimensional Kramers escape rate over $z_+$ is
   $$k_{\mathrm{Kr}}(q, s, v, D) = \frac{v\,|U''(z_-)|}{2\pi}\exp\!\left(-\frac{v\,\Delta U(q,s)}{D}\right) = \frac{v q}{\pi w}\sqrt{\ln(s/q)}\exp\!\left(-\frac{v\,\Delta U(q,s)}{D}\right).$$
   - Under **archived fixed $D = 0.005$**, the effective stochastic temperature cools as $T_{\mathrm{eff}}(h) = D/v(h) = 0.005\,e^{-\nu h/3}$, and
     $$\frac{\partial \ln k_{\mathrm{Kr}}}{\partial \ln v} = 1 - \frac{v\,\Delta U(q,s)}{D},$$
     which is **strictly negative** whenever $\Delta U(q,s) > D/v$. Thus reducing viscosity exponentially *suppresses* subcritical barrier hopping.
   - Under **fluctuation–dissipation-consistent scaling $D = v D_0$** ($\sigma_{\mathrm{step}} = \sigma_{\mathrm{SDE}}\sqrt{v\,\Delta t}$), $\frac{\partial \ln k_{\mathrm{Kr}}}{\partial \ln v} = +1$ unconditionally (pure linear time acceleration).

3. **(Exact deterministic horizon-truncation floor)**  
   For any $s \ge 0$ and $r \ge 0$, in the deterministic limit ($D = 0$), since $x(t) \ge 0$ and $s e^{-(z/w)^2} \ge 0$, we have $\dot{z} \le v p$ for all $t \in [0, T]$. Reaching $z_{\mathrm{exit}} = 0.5$ from $z(0) = -1$ within $T = 4.0$ therefore requires $p > \frac{1.5}{4v} = \frac{3}{8v}$, i.e., $p_0 > \frac{3}{8} e^{-(\nu/3 - \theta)h}$. Hence:
   $$p_{\mathrm{st}}^{\mathrm{det}}(s, r, h) \ge \Phi\!\left(\frac{\ln(3/8) - (\nu/3 - \theta)h}{\sigma}\right),$$
   with equality at $s = 0, r = 0$.

### Proof

Setting $U'(z) = 0$ gives $e^{-(z/w)^2} = q/s$, yielding $z_\pm = \pm w\sqrt{\ln(s/q)}$ for $0 < q < s$. Differentiating, $U''(z) = -\frac{2z}{w^2} s e^{-(z/w)^2}$, so $U''(z_\pm) = \mp \frac{2q}{w}\sqrt{\ln(s/q)}$, confirming $z_-$ is a local minimum and $z_+$ a local maximum. By evenness of $U'(z)$:
$$\Delta U(q, s) = 2\int_0^{w\sqrt{\ln(s/q)}} \bigl(s e^{-(z/w)^2} - q\bigr)\,dz = 2 w s \int_0^{\sqrt{\ln(s/q)}} e^{-u^2}\,du - 2 w q\sqrt{\ln(s/q)} = w\sqrt{\pi}\,s\,\operatorname{erf}\!\bigl(\sqrt{\ln(s/q)}\bigr) - 2 w q\sqrt{\ln(s/q)}.$$
Differentiating with respect to $q$ via Leibniz's rule, the boundary term vanishes because $U'(z_+) = 0$, leaving $\partial_q \Delta U = -2 z_+ = -2w\sqrt{\ln(s/q)} < 0$. Substituting $|U''(z_-)| = |U''(z_+)|$ into the overdamped Kramers formula $k_{\mathrm{Kr}} = \frac{\sqrt{v|U''(z_-)| \cdot v|U''(z_+)|}}{2\pi} e^{-v\Delta U/D}$ yields (2); logarithmic differentiation with respect to $v$ gives $1 - v\Delta U/D$ at fixed $D$ and $+1$ at $D = v D_0$. For (3), integrating $\dot{z} \le v p$ over $[0, T]$ gives $z(T) - z(0) \le v p T = 4 v p$; since $z_{\mathrm{exit}} - z(0) = 1.5$ and $G_0 \sim \mathcal{N}(0,1)$, stalling occurs whenever $G_0 \le \sigma^{-1}\ln\!\bigl(\frac{3}{8} e^{-(\nu/3 - \theta)h}\bigr)$. $\square$

### Numerical Certifications (90-dps Arb/ACB + Scharfetter–Gummel Backward-Kolmogorov PDE)

- **Barrier heights vs. 90-dps Arb/ACB quadrature** (`data/theorems_1_2_3.json`): across 5 pairs $(q, s) \in \{(0.5,0.9), (0.7,0.9), (0.8,0.9), (0.3,1.1), (0.45,0.6)\}$, closed form and rigorous quadrature agree to $\le 1.105 \times 10^{-89}$. All five have $\partial\ln k_{\mathrm{Kr}}/\partial\ln v|_{v=1} < 0$ (from $-0.990$ to $-45.519$); for $(q, s) = (0.3, 1.1)$ raising $v$ from $1$ to $e^{0.5}$ suppresses $k_{\mathrm{Kr}}$ by $1.292 \times 10^{-13}$ under fixed $D$ vs. $+1.649\times$ enhancement under FDT $D = v D_0$.
- **Explicit FDT-inversion witness** (`s = 0.65, q = 0.56, nu = 3.0, h = 0.5, v = 1.64872127, D = 0.005`, $\Delta U = 0.010039374814970504877$, $\Delta U/D = 2.008 \to v\Delta U/D = 3.310$):
  - At the **archive horizon $T = 4.0$** (starting from $z(0) = -1$), pre-asymptotic approach partially masks the inversion, yet fixed-$D$ passage ($0.019507$) is still **$4.56\times$ lower** than FDT-consistent passage ($0.088956$; control $0.009167$).
  - At the **quasi-stationary Kramers horizon $T = 40.0$**, fixed-$D$ **strictly inverts** the response: $p_{\mathrm{pass}}^{\mathrm{fix}} = 0.470561 < p_{\mathrm{pass}}^0 = 0.745981 < p_{\mathrm{pass}}^{\mathrm{FDT}} = 0.905837$ (coarse grid `Nz=200` gives $0.745958$ vs. fine `Nz=800` $0.745981$, confirming grid convergence to $2.3 \times 10^{-5}$), matching exact Kramers rates $k_0 = 4.200 \times 10^{-2}$, $k_{\mathrm{fix}} = 1.882 \times 10^{-2}$, $k_{\mathrm{FDT}} = 6.925 \times 10^{-2}$.
- **Deep-well Kramers calibration** (`s = 0.9, q = 0.7, D = 0.015`, $\Delta U = 0.02866754$): 1D Scharfetter–Gummel PDE survival hazard rate over $T \in [50, 100]$ is $6.722 \times 10^{-2}$ vs. $k_{\mathrm{Kr}} = 7.510 \times 10^{-2}$ (ratio $0.8951$).
- **Ensemble-level FDT impact (`4,096` repaired CRN replicas, `data/repaired_crn_and_fdt.json`):**
  - Restoring $D = v D_0$ flips **`136 / 4,096` (3.32%)** replicas at **$> 4\sigma$ significance** between fixed-$D$ and FDT!
  - At **$h = 0.125$ (shard 0)**, the ensemble mean $\langle \Delta p_{\mathrm{st}} \rangle$ itself reverses sign: **`+0.001352`** (`546` up / `473` down) under fixed-$D$ vs. **`-0.000829`** (`500` up / `523` down) under FDT.
  - Across all 4,096 replicas: fixed-$D$ gives `2,486` up / `1,597` down; FDT gives `2,269` up / `1,821` down.
  - Moreover, if the author's $\sigma_{\mathrm{step}} = 0.01 = \Delta t$ reflected a missing `sqrt` (intended $\sigma_{\mathrm{SDE}} = 1.0$), on `subcritical_fdt_test` (`s=0.9, th=0.2, ret=0.05, nu=3.0, h=0.5`) stagnation collapses from $0.475 \to 0.537$ (`+0.062`) to $0.106 \to 0.048$ (`-0.058`).
- **Horizon-truncation floor (90-dps Arb):**
  - Control ($h = 0$): `0.00053882` (verified by C++ `det`, DOP853 `0.00053882`, 2D PDE `0.001390`, MC `0.001038`).
  - Worst-case thinning corner ($\nu = 1, \theta = 0.85, h = 0.5$): **`0.00801307`** (0.80% stalling with zero barrier and zero retreat; DOP853 `0.00801307`, 2D PDE `0.013629`, MC `0.011650`).

---

## 3. Theorem 3 — Exact Rescaled Dynamics, Separable Rollback Lower Bound, and Thinning-vs.-Rollback Dichotomy

### Statement

Introduce the rescaled time $\tilde{t} = v(h)\,t$ in the deterministic ODE limit ($D = 0$). Then $(z, x)$ satisfies the exact reduced system

$$\frac{dx}{d\tilde{t}} = \tilde{r}(h)\,e^{-(z/w_r)^2}, \qquad \frac{dz}{d\tilde{t}} = \frac{\tilde{p}(h)}{1+x} - s\,e^{-(z/w)^2}, \qquad \tilde{t} \in [0, 4 v(h)],$$

with exact heating-dependent invariants:

$$\tilde{p}(h) = p_0\,e^{-\theta h}, \qquad \tilde{r}(h) = r\,e^{-(\nu/3 + 2\theta)h}, \qquad \frac{\tilde{r}(h)}{\tilde{p}(h)} = \frac{r}{p_0}\,e^{-(\nu/3 + \theta)h}, \qquad \tilde{T}(h) = 4\,e^{\nu h/3}.$$

Define $I(z) := \int_{-1}^z e^{-(\zeta/w_r)^2}\,d\zeta$ and $I_0 := I(0) = \frac{w_r\sqrt{\pi}}{2}\operatorname{erf}(1/w_r) = \frac{\sqrt{\pi}}{4}\operatorname{erf}(2)$.

1. **(Rigorous separable rollback lower bound)**  
   For any deterministic trajectory reaching $z = 0$ with $dz/d\tilde{t} > 0$ on $[-1, 0]$:
   $$1 + x(0) \ge \exp\!\left(\frac{\tilde{r}(h)}{\tilde{p}(h)}\,I_0\right) = \exp\!\left(\frac{r I_0}{p_0}\,e^{-(\nu/3 + \theta)h}\right),$$
   and hence the effective driving force at the barrier peak satisfies $q_0(h) = \frac{\tilde{p}(h)}{1+x(0)} \le q_0^{\mathrm{sep}}(h) := p_0 e^{-\theta h}\exp\!\bigl(-\frac{r I_0}{p_0} e^{-(\nu/3+\theta)h}\bigr)$. In particular, $q_0^{\mathrm{sep}}(h) < s$ is a sufficient condition for deterministic failure to clear the barrier peak (when $dz/d\tilde{t}$ stays positive until it stops before $z=0$).

2. **(Exact sign-change threshold of the zero-barrier-approach proxy)**  
   Differentiating $\ln q_0^{\mathrm{sep}}(h)$ at $h = 0$ gives
   $$\left.\frac{d\ln q_0^{\mathrm{sep}}}{dh}\right|_{h=0} = -\theta + \frac{r I_0}{p_0}\!\left(\frac{\nu}{3} + \theta\right) > 0 \iff r > r_c^{\mathrm{sep}}(p_0, \theta, \nu) := \frac{p_0}{I_0}\,\frac{3\theta}{\nu + 3\theta}.$$
   Weak retreat ($r \ll r_c$) makes thinning dominate (hotter Earth stalls more); strong retreat ($r \gg r_c$) makes exponential rollback suppression $e^{-(\nu/3+\theta)h}$ dominate (hotter Earth penetrates more easily). Because the omitted barrier deceleration $b(z) \ge 0$ and horizon elongation $\tilde{T} = 4v(h)$ both amplify rollback suppression relative to thinning, $r_c^{\mathrm{sep}}$ serves as a conservative analytical upper estimate for the exact ODE threshold $r_c^{\mathrm{ODE}}$.

### Proof

Multiplying $dx/dt = b_r e^{-(z/w_r)^2}$ and $dz/dt = v(p/(1+x) - s e^{-(z/w)^2})$ by $dt/d\tilde{t} = 1/v$ yields the exact rescaled system with $\tilde{r} = b_r/v = r e^{-2\theta h} e^{-\nu h/3} = r e^{-(\nu/3+2\theta)h}$ and $\tilde{T} = 4 v(h)$. Whenever $dz/d\tilde{t} > 0$, since $s e^{-(z/w)^2} \ge 0$, we have $0 < dz/d\tilde{t} \le \tilde{p}/(1+x)$, and therefore
$$\frac{dx}{dz} = \frac{dx/d\tilde{t}}{dz/d\tilde{t}} \ge \frac{\tilde{r}(1+x)}{\tilde{p}}\,e^{-(z/w_r)^2} \implies \frac{d}{dz}\ln(1+x) \ge \frac{\tilde{r}}{\tilde{p}}\,e^{-(z/w_r)^2}.$$
Integrating from $z = -1$ ($x = 0$) to $z = 0$ gives $\ln(1 + x(0)) \ge (\tilde{r}/\tilde{p}) I_0$, where $I_0 = \int_{-1}^0 e^{-(\zeta/0.5)^2}\,d\zeta = 0.5 \int_0^2 e^{-u^2}\,du = \frac{\sqrt{\pi}}{4}\operatorname{erf}(2)$. Exponentiating gives (1); taking $\ln q_0^{\mathrm{sep}}(h) = \ln p_0 - \theta h - (r I_0/p_0) e^{-(\nu/3+\theta)h}$ and differentiating at $h = 0$ yields (2). $\square$

### Numerical Certifications, Four Explicit Witnesses, and 2D BK-PDE Cross-Checks

- **Exact constant $I_0$** (90-dps Arb/ACB): $I_0 = 0.441040695381210839983740517957027018612\ldots$ (closed form vs. rigorous quadrature diff $\le 4.860 \times 10^{-90}$).
- **Separable lower bound** across 5 parameter tuples spanning the full box: satisfied on 5/5 with positive margin $1.073 \times 10^{-2}$ to $2.107 \times 10^{-2}$ (tightest at weak barrier $s=0.30, p_0=1.2$).
- **Exact ODE critical retreat $r_c^{\mathrm{ODE}}$ vs. $r_c^{\mathrm{sep}}(p_*)$:** across 4 test slices, $r_c^{\mathrm{sep}}$ tracks the monotonic scaling in $(\theta, \nu, s)$ and sits strictly above $r_c^{\mathrm{ODE}}$ as predicted (e.g., $(s,\theta,\nu)=(0.5,0.5,2.0)$: $r_c^{\mathrm{ODE}}=0.3501$ vs. $r_c^{\mathrm{sep}}(p_*)=0.8448$; $(0.4,0.7,2.8)$: $0.2008$ vs. $0.6573$; $(0.8,0.6,1.5)$: $1.0902$ vs. $2.0844$).
- **Archive `shard 3` ($h = 0.5$) retreat quartiles** (`data/archive_audit.json`):
  - Q1 ($r \in [0.051, 0.340]$): $\langle\Delta p_{\mathrm{st}}\rangle = +0.0982$, `85.5%` more stagnation, $\langle\Delta F_d\rangle = -0.0468$.
  - Q2 ($r \in [0.341, 0.610]$): $\langle\Delta p_{\mathrm{st}}\rangle = +0.0311$, `69.1%` more stagnation, $\langle\Delta F_d\rangle = +0.0106$.
  - Q3 ($r \in [0.611, 0.888]$): $\langle\Delta p_{\mathrm{st}}\rangle = -0.0113$, `52.0%` more stagnation, $\langle\Delta F_d\rangle = +0.0444$.
  - Q4 ($r \in [0.889, 1.150]$): $\langle\Delta p_{\mathrm{st}}\rangle = -0.0256$, `45.7%` more stagnation, $\langle\Delta F_d\rangle = +0.0474$.
- **Four explicit witnesses** verified simultaneously by DOP853 ODE, C++ RK4 `det` (diff $\le 9.24 \times 10^{-13}$), monotone Scharfetter–Gummel 2D backward-Kolmogorov PDE (`Nz=160, Nx=48, Nt=400`, 17-point Gauss–Hermite), and repaired C++ CRN Monte Carlo (`nt=80,000, dt=0.005`):

| Witness | $(s,\theta,r,\nu,h)$ | Det $p_{\mathrm{st}}$ ($0\to h$) | 2D PDE fixed-$D$ | 2D PDE FDT ($h$) | C++ MC fixed-$D$ | $\Delta F_d$ | $\Delta F_u$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Thinning-dominated stagnation | $(0.70,0.75,0.06,1.20,0.5)$ | $0.2836 \to 0.6627$ | $0.2568 \to 0.6137$ | $0.6008$ | $0.2518 \to 0.6060$ | $-0.4174$ | $+0.1306$ |
| Rollback-suppression penetration | $(0.45,0.22,1.10,2.85,0.5)$ | $0.7275 \to 0.5246$ | $0.6555 \to 0.4730$ | $0.4558$ | $0.6850 \to 0.4918$ | $+0.4171$ | $+0.4574$ |
| Zero-barrier horizon floor | $(0.00,0.85,0.00,1.00,0.5)$ | $0.0005 \to 0.0080$ | $0.0014 \to 0.0136$ | $0.0142$ | $0.0010 \to 0.0117$ | $-0.2356$ | $+0.1895$ |
| Upward–downward divergence | $(0.80,0.80,0.10,1.50,0.5)$ | $0.4795 \to 0.8296$ | $0.4207 \to 0.7883$ | $0.7723$ | $0.4302 \to 0.7833$ | $-0.3833$ | $+0.1493$ |

---

## 4. Archive Forensic Audit & CRN Repair (`solve_fixed.cpp.gz`)

Bit-exact replay of all `4,096` archived replicas (`4` shards $\times$ `1,024` replicas $\times$ `10,000` trials/branch) matched `stuck` identically on **`4,096 / 4,096`** rows, exposing **8 concrete defects** in `archive/solve.cpp`:

1. **Universal CRN desynchronization (`4,096 / 4,096` = 100.00% of replicas):** the variable-length `if (z > 0.5) break;` loop consumes a state-dependent count of `gauss()` calls before advancing to the next trial, desynchronizing control and hotter branches at median first trial **`1.0`** (p90 = `23`, max = `487`), contaminating **`49.70%`** of all trials on average. Repairing this with a fixed per-trial random tape in `solve_fixed.cpp.gz` achieves a median variance-reduction factor (VRF) of **`10.14×`** (fixed-$D$; `21.43×` at $h=0.125$, p90 = `35.98×`) and **`10.42×`** (FDT), and **`22.55×`** on the 64-seed independent-vs.-paired benchmark.
2. **Fluctuation–dissipation violation:** fixed $\sigma_{\mathrm{step}} = 0.01$ ($\sigma_{\mathrm{SDE}} = 0.1, D = 0.005$) cools $T_{\mathrm{eff}}(h) = D/v(h)$, flipping `136 / 4,096` replicas at $>4\sigma$ significance and reversing the shard-0 ($h=0.125$) mean $\langle\Delta p_{\mathrm{st}}\rangle$ from `+0.00135` to `-0.00083`.
3. **Ambiguous noise scaling:** $\sigma_{\mathrm{step}} = 0.01 = \Delta t$ rather than $\sqrt{\Delta t} = 0.1$ (a $10\times$ smaller noise amplitude than unit Brownian motion).
4. **Default 6-sig-fig serialization truncation:** `max_param_trunc_rel_err = 4.939e-06`, `max_output_trunc_rel_err = 4.901e-06`; fixed to `setprecision(17)`.
5. **Broken NaN/Inf guard:** `s.find(":nan")` and `s.find(":inf")` miss `,nan` and `[nan` inside JSON arrays; replaced by `std::isfinite` on every scalar output.
6. **Wasted RNG caching:** `inline double gauss(){return normal_distribution<double>()(rng);}` constructs a temporary distribution on every call, discarding the cached spare normal variate (2× wasted RNG draws); fixed in `repaired` mode (preserved in `archive` mode for exact replay).
7. **Portability & CLI hygiene:** `<bits/stdc++.h>`, dead `#ifndef REPS` guard after `#define REPS 1024`, unused `arr()` helper, unguarded `atoi`/`argv`, silent `else` fallback to `mantle()` for arbitrary `pc`, and four unrelated problem solvers bundled in one file.
8. **Uncoupled return flow:** no global mass conservation (`up > flux` on 84.25% control / 94.73% hotter rows).

---

## 5. Theorem 4 — Primary-Source Cross-Check and Upstream Catches

We opened and audited **Goes et al. (2017)** PDF directly, **Agrusta et al. (2018)** full-text XML directly (`PMC6045636`), and **Li et al. (2025)** via Crossref/OpenAlex metadata and abstract (noting transparently that OceanRep timed out and ESS Open Archive returned a Cloudflare challenge, so the full PDF of Li et al. 2025 was not accessed).

### Exact Algebraic Identity in Agrusta et al. (2018), Eqs. (4)–(6)

Substituting Eqs. (4) and (6) into Eq. (5) of Agrusta et al. (2018) cancels $(\Delta T + \Delta T_{\mathrm{pot}})$, $g$, $H^3$, $\kappa$, and $\mu_0$ identically:

$$P = \frac{(\Delta T + \Delta T_{\mathrm{pot}})\gamma_{\mathrm{rw\text{-}pr+mw}}}{g\rho_0 H}\cdot\frac{g\,\Delta\rho_{\mathrm{rw\text{-}pr+mw}}\,H^3 / (\kappa\mu_0)}{g\alpha_0\rho_0(\Delta T + \Delta T_{\mathrm{pot}})H^3 / (\kappa\mu_0)} = \frac{\gamma_{\mathrm{rw\text{-}pr+mw}}\,\Delta\rho_{\mathrm{rw\text{-}pr+mw}}}{\alpha_0\,\rho_0^2\,g\,H}.$$

Thus $P$ is **strictly independent of $\Delta T_{\mathrm{pot}}$** (verified to $\le 1.534 \times 10^{-92}$ between $\Delta T_{\mathrm{pot}}=0$ and $+200\,\mathrm{K}$). Using Table 1 constants ($\Delta\rho = 350\,\mathrm{kg\,m^{-3}}$, $\alpha_0 = 3\times 10^{-5}\,\mathrm{K^{-1}}$, $\rho_0 = 3300\,\mathrm{kg\,m^{-3}}$, $g = 9.8\,\mathrm{m\,s^{-2}}$, $H = 3\times 10^6\,\mathrm{m}$):

| $\gamma$ ($\mathrm{MPa\,K^{-1}}$) | Exact $P$ (100% ol) | Exact $P$ (60 wt% ol) | Paper text |
| --- | --- | --- | --- |
| $-0.5$ | $-0.01821971519$ | $-0.01093182911$ | Table 1 lower end |
| $-1.0$ | $-0.03643943038$ | $-0.02186365823$ | `-0.036` |
| $-2.0$ | $-0.07287886076$ | $-0.04372731645$ | — |
| $-3.0$ | $-0.1093182911$ | $-0.06559097468$ | `-0.109` |

Using the reported average upper/lower-mantle viscosities ($2\times 10^{20}\to 1.15\times 10^{19}\,\mathrm{Pa\,s}$ UM, $17.39\times$ drop; $3\times 10^{22}\to 4.6\times 10^{21}\,\mathrm{Pa\,s}$ LM, $6.52\times$ drop), the UM-based Rayleigh number rises by **`20.07×`** ($1.703\times 10^8 \to 3.417\times 10^9$) and the average LM/UM viscosity ratio grows from **`150×` to `400×`** (`2.67×` growth).

### Upstream Notational & Consistency Catches in Agrusta et al. (2018) (`PMC6045636`)

1. **Eq. (2) harmonic phase function** prints $\Gamma_i = 0.5[1 + \sin((z - z_i - \gamma_i(T - T_i))/d_i)]$, omitting both the $1/(\rho_0 g)$ conversion from Clapeyron slope ($\mathrm{MPa\,K^{-1}}$) to depth deflection ($\mathrm{m\,K^{-1}}$) and the $\pi/2$ scaling / piecewise clamping to $[0,1]$ outside $[-d_i, d_i]$.
2. **Parameter-range mismatch:** Results text states $\gamma_{\mathrm{rg\text{-}pv+mw}} \in [-3, -1]\,\mathrm{MPa\,K^{-1}}$ and $\gamma_{\mathrm{ol\text{-}wd}} \in [3, 5]\,\mathrm{MPa\,K^{-1}}$, whereas Table 1 lists `(-0.5 to -3)` and `(2.5 to 5)`.
3. **Viscosity-jump reporting:** Results text states a 670 km jump between `10` (present) and `40` (hotter), whereas Table 1 lists the pre-exponential multiplier $\Delta\mu_{\mathrm{lower/upper}} = 10$ and Methods end gives average UM/LM ratios `150×` to `400×` (`2.67×` growth).
4. **Minor typos:** Eqs. (5)–(6) write `rw-pr+mw` (for `rg-pv+mw` / `rg-bm+mw`), and Ref. 64 prints `Scence.` for `Science.`.
5. **Upwelling omission:** Agrusta et al. (2018) explicitly omit active upwellings (~10–20% of present-day mantle heat transport), whereas Li et al. (2025) find from entropy-based global 2D ASPECT + HeFESTo models that for $T_{\mathrm{pot}} > 1800\,\mathrm{K}$ the endothermic wadsleyite $\to$ garnet (majorite) + ferropericlase transition (`450–590 km`, `2000–2500 K`) stalls mantle plumes and induces long-lasting thermal elevation at `500–650 km` depth.

### Honest `partial result` Boundary

This package resolves the mathematics, numerical defects, CRN/FDT artifacts, exact bounds, and regime dichotomy of the archived reduced 1D+1D stochastic model and cross-checks primary-source scaling laws. It does **not** solve 2D/3D compressible thermo-mechanical Stokes + specific-entropy mantle convection with realistic HeFESTo phase equilibria, does **not** model the 450–590 km wadsleyite $\to$ majorite + ferropericlase plume barrier, post-spinel Clapeyron-slope sign reversal above $\sim 2000\,^\circ\mathrm{C}$, global return-flow conservation, metastable mineral kinetics, or observational likelihoods. The open physical question of `PC-001259` therefore remains unresolved.
