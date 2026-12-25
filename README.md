# PC-1828: Relativistic Dirac–Sternheimer Audit and Upgrade for Ytterbium (`Z = 70`) Atomic Parity Violation

**Problem:** [PC-001828 — Sub-percent atomic structure calculation of parity violation in ytterbium](https://openrsi.foundation/openrsi-physics/#commons/p/PC-001828)  
**Claim:** `partial result`  
**Dependencies:** Pure Python 3 standard library (`PYTHONDONTWRITEBYTECODE=1`; zero third-party packages; deterministic, byte-identical reproduction of both `submission/archive_audit_summary.json` and `submission/results.json`).

> **Scope & Honest Disclosure.** This submission audits the archived non-relativistic single-electron toy script `submission/archive/solve.py` (shared wrapper with sibling [`PC-4911`](https://github.com/OpenRSI-Foundation/physics-commons/issues/7465), Cs `Z = 55`) together with all 8 pinned result shards (`submission/archive/results_0.json`..`results_7.json`) and replaces it with an exact logarithmic-grid radial Dirac + finite Fermi nucleus + Uehling vacuum polarization + zero-truncation Sternheimer Green's-function + isotopic-chain solver. It is explicitly a **partial result**: it provides a verified single-valence effective Dirac benchmark (`Yb II`, `Z_c = 2`, plus `Yb I` effective `Z_c = 1` sensitivity comparison) and nuclear-ratio / uncertainty-budget analysis, **not** the full two-valence relativistic CI+MBPT / all-order + QED calculation (`6s^2`, `5d6s`, `6s6p`, `5d6p`, `4f^{13}5d6s^2`) required to determine neutral `Yb I` `k_PV` to `< 1%` *ab initio*.  
> Consistent with upheld challenge [#542](https://github.com/OpenRSI-Foundation/physics-commons/issues/542), `arXiv:2408.00477` (`Phys. Rev. A 110, 042818 (2024)`, neural-network CI for Fe^{16+} and Ni^{12+}) is **not** cited as a Yb parity-violation progress source.

## 1. Line-by-Line Audit of Archive `solve.py` (and All 8 Pinned Shards)

The raw archive files are pinned in `submission/archive/` (`solve.py`: 1,774 bytes, SHA-256 `86372da6d0ae4be15234517a7c068c4bcbb90cab500dcb6a1adff2f75b2b77b7`; shards `results_0.json`..`results_7.json`: 256 samples each, 2,048 total) and independently summarized by pure-stdlib `submission/audit_archive.py` into `submission/archive_audit_summary.json` (SHA-256 `1011fe18cb8e6cc072cb30e0a84c20f6d2477ac8802ef2000ceb40310beb9db6`). `solve.py` is a shared wrapper switching on `yb = pc == 1828` (`Z = 70`, `core = 2`, `ea = e[5]` (`6s`), `eb = d[2]` (`5d`), `right = 0`; `h in {0.006, 0.003, 0.0015, 0.00075}`, `R_max in {60, 100}`, `k in [1.1, 2.0]`, `R in {0.012, 0.024, 0.048, 0.096} a_0`). Six concrete defects were identified:

| # | Defect in `solve.py` | Quantitative evidence (from `submission/archive/`) | Fix in `submission/yb_apv_solver.py` |
|---|---|---|---|
| **B1** | Severely under-screened Yukawa potential `-(2 + 68 e^{-kr})/r` (`k in [1.1, 2.0]`) | `6s` at `-18.156` to `-3.073 Ha` (13.4–79.0× deeper than neutral Yb IP `-0.22984 Ha`); `5d` at `-40.474` to `-13.681 Ha` (**below `6s` in 2,048/2,048 samples** by `10.58–22.38 Ha` instead of `+0.11158 Ha` above!) | Green–Sellin–Zachor (GSZ) potential calibrated to NIST `Yb II` (`Z_c = 2`, exact `6s`, `5d_{3/2}` `-1.68%`, `6p_{1/2}` `+1.25%`, `6p_{3/2}` `+2.20%`) and `Yb I` effective (`Z_c = 1`) |
| **B2** | Omitted `±2 u_s u_p / r` (`sigma·L` / centrifugal) term in `weak(u)` and one-sided `np.gradient` at `r_0 = h` | In the `s -> p` ordering `<s_{1/2}|rho gamma_5|p_{1/2}>/i -> (alpha/2)(u_s u_p' - u_p u_s' + 2 u_s u_p/r)`, `solve.py` line 45 (`return .5*((rho*u)@np.gradient(p,h,axis=0)-(rho*np.gradient(u,h))@p)`) omits `+2 u_s u_p/r`, yielding analytic ratio **`+1/3`** (`+0.3337` at `R = 0.003`; factor-of-3 underestimate, **no sign flip**). In the `p -> s` ordering (`u_p u_s' - u_s u_p' - 2 u_s u_p/r`), omitting `-2 u_s u_p/r` likewise gives **`+1/3`**; the `-1` factor between orderings is solely Hermitian conjugation `<s|rho gamma_5|p> = -<p|rho gamma_5|s>`. Separately, one-sided `np.gradient` at `r_0 = h` yields `1.500×` exact derivative (`+50%` error) for `u_p ~ r^2` | Exact Dirac `gamma_5 rho(r)` radial overlap `P_p Q_s - Q_p P_s` (derivative-free; non-relativistic limit automatically recovers `±2 P_s P_p / r`) |
| **B3** | Linear grid fails to resolve `a_{1s} = 1/Z = 0.0143 a_0` cusp and nuclear interior (`R_nuc ~ 1.0e-4 a_0`) | `Z h = 0.42` at `h = 0.006`. With `0/256` sign flips (unlike Cs `PC-4911`), `sum(h=0.006)/sum(h=0.00075)` at `R_max = 100` spans `1.207–2.994` (median `1.522`); at `R_max = 60` it spans `1.206–2.993` (median `1.522`, `0/256` flips). Gaussian widths `R = 0.012–0.096 a_0` are `120–957×` wider than `^{174}`Yb `r_ch = 5.3108 fm` | Logarithmic grid `t = ln r` (`r_min = 10^{-6}` to `60 a_0`, `N = 800` vs `1200` convergence `7.37e-7`) resolving nuclear interior and valence tail simultaneously |
| **B4** | `right = 0` omits the dominant neutral-Yb near-degenerate channel | In single-electron `6s -> 5d`, bare `H_W` mixing of `5d_{3/2}` with `p_{3/2}` is suppressed as `O(r^4)` inside the nucleus (though correlated final-state `5d_{3/2}` contributions are substantial in `Yb^+`; see Section 2). In two-valence neutral `Yb I`, `<5d6s {}^3D_1 | H_W | 6s6p {}^1P_1>` (via `5d6p` CI admixture) carries `Delta E = 24489.102 - 25068.222 = -579.120 cm^{-1}` — `43.3×` smaller than the `25068.222 cm^{-1}` left-hand denominator | Explicitly quantified and disclosed in the neutral `Yb I` uncertainty budget (single-valence limitation stated openly) |
| **B5** | Non-relativistic Schrödinger equation at `Z = 70` (`(Z alpha)^2 = 0.261`) | Misses relativistic `K_r` enhancement, `r^{gamma-1}` cusp (`gamma = 0.8597`), spin-orbit splitting (`6p` fine structure), and QED vacuum polarization | Exact RK4 radial Dirac equation with 2pF finite nucleus + exact finite-nucleus Uehling VP (`K_3` inside `5 r_max_nuc`, exact `K_2` outside) |
| **B6** | Basis truncation at `n_p <= 32` discrete box states | In `solve.py`, `6p` (`p[4]`) artificially carries `72.45–96.11%` of `sum32` across all 2,048 samples (`72.99–90.35%` in task 7; `|tail16/sum32| <= 0.411%` at `R_max = 100`). On the calibrated `Yb II` potential, `2p..10p_{1/2}` account for `97.56%` (`6p_{1/2}` `81.94%`, core `5p_{1/2}` `+15.12%`), leaving `+2.44%` in high Rydberg + continuum + negative-energy sea | Exact `O(N)` Dirac–Sternheimer Green's-function solver (variation of parameters, zero truncation error, Wronskian spread `1.33e-15`) |

## 2. Verified Physics Results (`submission/results.json`)

- **Analytic benchmarks:**
  - `Z = 1` point Dirac–Coulomb: `1s_{1/2}` rel. err. `7.96e-13`; `2s_{1/2}, 2p_{1/2}` `1.18e-8`.
  - `Z = 70` point Dirac–Coulomb: `1s_{1/2}` rel. err. `1.14e-14`; `2s_{1/2}, 2p_{1/2}` `9.91e-9`.
  - `Z = 1` Dirac `2s_{1/2}–2p_{1/2}` dipole `-5.196037` vs non-relativistic `-3 sqrt(3) = -5.196152` (rel. diff. `2.21e-5`).
- **2pF Fermi nuclei (`t = 2.30 fm`, Angeli & Marinova 2013):** `^{168,170,172,174,176}`Yb half-density radii `c = 6.3232, 6.3442, 6.3639, 6.3796, 6.3944 fm`; rms charge radii reconstructed to `~1.2e-11` relative error.
- **GSZ `Yb II` (`Z_c = 2, d = 0.60, H = 3.58564`):** `6s_{1/2} = -0.447464 Ha` (exact match to NIST `-98207 cm^{-1}`), `5d_{3/2} = -0.348598 Ha` (`-1.68%`), `6p_{1/2} = -0.320120 Ha` (`+1.25%`), `6p_{3/2} = -0.302191 Ha` (`+2.20%`), `6p` fine structure `3934.9 cm^{-1}` (NIST `3330.4 cm^{-1}`), `E(6p_{1/2}) - E(6s_{1/2}) = 27948.8 cm^{-1}` (NIST `27061.82 cm^{-1}`, `+3.28%`), `E(6p_{1/2}) - E(5d_{3/2}) = 6250.3 cm^{-1}` (NIST `4101.02 cm^{-1}`, `+52.4%`). Reduced E1 matrix elements: `|<6s_{1/2}||r||6p_{1/2}>| = 3.018 a_0` and `|<5d_{3/2}||r||6p_{1/2}>| = 3.218 a_0` (vs `2.72(1)` and `3.06(2) a_0` in Sahoo & Das 2011).
- **Exact Sternheimer `^{174}`Yb II `6s_{1/2} -> 5d_{3/2}` (magnitude; sign depends on orbital phase convention):**
  - Radial amplitude factor `19.018`, reduced `21.960` (`× sqrt(4/3)`), **`m = 1/2` z-component `8.965`** (`19.018 × sqrt(2)/3 = 21.960 / sqrt(6)`, since `|<d_{3/2}, 1/2|cos(theta)|p_{1/2}, 1/2>| = sqrt(2)/3 = 0.47140`, correcting the earlier incorrect `sqrt(2/15)` factor that gave `6.944`), in `10^{-11} i |e| a_0 (-Q_W / N)`.
  - Wronskian constancy `1.33e-15`; 4th-order ODE residual (`r <= 10 a_0`) `4.78e-6`; grid refinement `N = 800 -> 1200` relative difference `7.37e-7`.
  - Auto-bracketed `2p..10p_{1/2}` sum (every node count verified): `5p_{1/2}` `+15.12%` (`1.356` in `m = 1/2` units), `6p_{1/2}` `+81.94%` (`7.346`), total `97.56%` (`+2.44%` Rydberg + continuum + negative-energy sea).
- **Comparison of corrected `Yb II` `6s_{1/2} -> 5d_{3/2}` (`m = 1/2`) amplitude with literature (units: `10^{-11} i |e| a_0 (-Q_W / N)`):**

  | Source | Isotope & method | Value | This work (`8.965`) diff |
  |---|---|---|---|
  | **This work** (`submission/yb_apv_solver.py`) | `^{174}Yb^+` (`N=104`), single-valence GSZ+Fermi Sternheimer | **`8.965`** | — |
  | Sahoo & Das (2011), [`arXiv:1107.1288`](https://arxiv.org/abs/1107.1288) | `^{171}Yb^+` (`N=101`), DF (core `0.6441` + vir `5.8870`) | `6.5311` | `+37.3%` |
  | Sahoo & Das (2011), [`arXiv:1107.1288`](https://arxiv.org/abs/1107.1288) | `^{171}Yb^+` (`N=101`), RCCSD / **CCSD(T)** / lo-CCSDvT | `8.5126` / **`8.4702`** / `8.4704` | `+5.84%` (vs CCSD(T)) |
  | Mani (2012), [`arXiv:1211.0335`](https://arxiv.org/abs/1211.0335) | `^{171}Yb^+` (`N=101`), DF / **PRCC** | `7.002` / **`7.626`** | `+28.0%` / `+17.6%` |
  | Dzuba & Flambaum (2011), [`arXiv:1104.0086`](https://arxiv.org/abs/1104.0086) | `0.62(20) × 10^{-12} Q_W i e a_0` (`z`-component): `^{171}Yb^+` (`N=101`) / `^{174}Yb^+` (`N=104`) | **`6.26(2.02)`** / **`6.45(2.08)`** | `+43.2%` (`+1.34σ`) / `+39.0%` (`+1.21σ`) |

  *Notes on the comparison:* (i) The `^{171}Yb^+` vs `^{174}Yb^+` finite-nuclear-size offset in `(-Q_W/N)` units is only `~+0.1%` (`~0.009`), negligible here. (ii) In Table 7 of `arXiv:1211.0335`, `arXiv:1104.0086` is transcribed as `6.262(20)`; scaling `0.20 × 10^{-12} × 101 / 10^{-11}` gives an uncertainty of `2.02`, i.e., `6.26(2.02)` (32%), not `0.020`. (iii) Although `8.965` lies within `+5.84%` of Sahoo & Das CCSD(T) (`8.4702`) and `+17.6%` of Mani PRCC (`7.626`), that proximity reflects **partial cancellation of omitted many-body physics**, not `6%` *ab initio* accuracy: bare Dirac–Fock (`6.5311` / `7.002`) is `28–37%` smaller than our empirically tuned local GSZ model (which overestimates `|<6s||r||6p_{1/2}>|` by `+11%` and `|<5d_{3/2}||r||6p_{1/2}>|` by `+5%`, and gives a `5p_{1/2}` core term `1.356` that is `2.1×` larger than DF `0.6441` due to missing nonlocal exchange), while omitting `4f^{14}` core polarization/RPA (e.g., the final-state `5d_{3/2}`-perturbed RCC term `S_{1f}^{(1)\dagger} D_0 = 1.3424` in Table 3 of `arXiv:1107.1288`), higher-order correlations (responsible for the `11–30%` spread across the three published works), Breit, and self-energy QED.
- **Relativistic enhancement (`Z = 70`):** Analytic Bouchiat–Bouchiat `R_rel = 5.007` (finite-nucleus `(1+2 gamma)/3` factor: `4.539`). Numeric comparison on the identical GSZ+Fermi potential (`alpha` vs `alpha/100`): `K_r(6s–6p weak ME) = 5.683`, `K_r(full Sternheimer E_PV) = 4.443`.
- **Uehling vacuum polarization (`^{174}`Yb II):** `K_3(0)` exact to `3.33e-16`; finite/point `K_2` ratio `0.9602` at `r = 1.0e-4 a_0`, `1.0018` at `1.0e-3 a_0`; electronic VP shift **`+0.626%`** on `E_PV` (`dE_{6s} = -19.93 cm^{-1}`). (Full QED radiative correction also requires the electron self-energy, which partially cancels VP.)
- **Neutron skin & isotopic ratios (`^{168–176}`Yb):**
  - Finite-nucleus overlap `q_p(^{174}Yb) = 0.9311`; neutron-skin slope `d(ln |Q_W^{eff}|)/d(Delta r_np) = -2.404 %/fm` (`0.05 fm` skin uncertainty -> `0.12%` in `Q_W`).
  - Surface diffuseness `t in [2.10, 2.50] fm` at fixed `r_rms`: `-0.035%` to `+0.039%`.
  - Comparison with Antypas et al. (2019) `zeta/beta` ratios (stat. error only): `170/174`: `0.9548(102)` vs SM `0.9609` (`-0.60 sigma`); `172/174`: `0.9728(61)` vs `0.9804` (`-1.24 sigma`); `176/174`: `1.0096(63)` vs `1.0196` (`-1.59 sigma`).
  - **Atomic-model cancellation:** Across `Yb II (d=0.60)`, `Yb II (d=1.00)`, and `Yb I (d=1.30)`, absolute `|amp_174|` varies by **`1.15×`**, while `E_PV(176)/E_PV(174)` varies by only **`0.00002%`**.
- **Single-isotope `Q_W` uncertainty budget (`^{174}`Yb I):** Antypas et al. (2019) reaches `0.524%` total on `|zeta/beta|` (`sqrt(0.11^2 + 0.06^2)/23.89`). With `0.15%` combined nuclear+QED uncertainty, reaching `1.0%` total uncertainty on `Q_W` from a single isotope requires `<= 0.593%` on **each** of `k_PV` and `beta` (or `<= 0.814%` on `k_PV` if `beta` were independently known to `0.2%`).

## 3. Reproducing Verification

```bash
PYTHONDONTWRITEBYTECODE=1 bash submission/verify.sh          # recomputes archive_audit_summary.json & results.json + byte-identical checks + JSON verdict
PYTHONDONTWRITEBYTECODE=1 bash submission/verify.sh --tamper # 12 independent mutation tests (all rejected with rc=1)
```

Runtime is ~18 s single-threaded (`OMP_NUM_THREADS=1`, pure Python 3 stdlib). Regenerate summary files directly with `python3 -B submission/audit_archive.py` and `python3 -B submission/yb_apv_solver.py`. See `check_output.txt` and `log.md`.

## 4. Verified References

- V. A. Dzuba and V. V. Flambaum, *Phys. Rev. A* **83**, 042514 (2011), [`arXiv:1102.5145`](https://arxiv.org/abs/1102.5145), DOI [`10.1103/PhysRevA.83.042514`](https://doi.org/10.1103/PhysRevA.83.042514)
- V. A. Dzuba and V. V. Flambaum, *Phys. Rev. A* **83**, 052513 (2011), [`arXiv:1104.0086`](https://arxiv.org/abs/1104.0086), DOI [`10.1103/PhysRevA.83.052513`](https://doi.org/10.1103/PhysRevA.83.052513)
- B. K. Sahoo and B. P. Das, *Phys. Rev. A* **84**, 010502(R) (2011), [`arXiv:1107.1288`](https://arxiv.org/abs/1107.1288), DOI [`10.1103/PhysRevA.84.010502`](https://doi.org/10.1103/PhysRevA.84.010502) *(note: arXiv v1 header lists B. K. Sahoo; arXiv abstract and published article list B. K. Sahoo and B. P. Das)*
- B. K. Mani, "Nuclear spin-independent and dependent parity non-conservation in `^{171}`Yb`^+` using perturbed relativistic coupled-cluster theory," [`arXiv:1211.0335`](https://arxiv.org/abs/1211.0335) (2012)
- D. Antypas et al., *Nature Physics* **15**, 120–123 (2019), [`arXiv:1804.05747`](https://arxiv.org/abs/1804.05747), DOI [`10.1038/s41567-018-0312-8`](https://doi.org/10.1038/s41567-018-0312-8)
- D. Antypas et al., *Phys. Rev. A* **100**, 012503 (2019), [`arXiv:1903.06326`](https://arxiv.org/abs/1903.06326), DOI [`10.103/PhysRevA.100.012503`](https://doi.org/10.1103/PhysRevA.100.012503)
- S. Nanos, G. Papigkiotis, and D. Antypas, *Annalen der Physik* **537**, 2400261 (2025), DOI [`10.1002/andp.202400261`](https://doi.org/10.1002/andp.202400261)
- J. Ginges and A. Borschevsky, [`arXiv:2611.07997`](https://arxiv.org/abs/2611.07997) (2026)
- D. DeMille, *Phys. Rev. Lett.* **74**, 4165–4168 (1995), DOI [`10.1103/PhysRevLett.74.4165`](https://doi.org/10.1103/PhysRevLett.74.4165)
- K. Tsigutkin et al., *Phys. Rev. Lett.* **103**, 071601 (2009), DOI [`10.1103/PhysRevLett.103.071601`](https://doi.org/10.1103/PhysRevLett.103.071601)
- K. Tsigutkin et al., *Phys. Rev. A* **81**, 032114 (2010), DOI [`10.1103/PhysRevA.81.032114`](https://doi.org/10.1103/PhysRevA.81.032114)
- B. A. Brown, A. Derevianko, and V. V. Flambaum, *Phys. Rev. C* **79**, 035501 (2009), DOI [`10.1103/PhysRevC.79.035501`](https://doi.org/10.1103/PhysRevC.79.035501)
- I. Angeli and K. P. Marinova, *At. Data Nucl. Data Tables* **99**, 69–95 (2013), DOI [`10.1016/j.adt.2011.12.006`](https://doi.org/10.1016/j.adt.2011.12.006)
- J. S. M. Ginges and V. V. Flambaum, *Phys. Rep.* **397**, 63–154 (2004), DOI [`10.1016/j.physrep.2004.03.005`](https://doi.org/10.1016/j.physrep.2004.03.005)
- M. S. Safronova et al., *Rev. Mod. Phys.* **90**, 025008 (2018), DOI [`10.1103/RevModPhys.90.025008`](https://doi.org/10.1103/RevModPhys.90.025008)
- B. M. Roberts, V. A. Dzuba, and V. V. Flambaum, *Annu. Rev. Nucl. Part. Sci.* **65**, 63–86 (2015), DOI [`10.1146/annurev-nucl-102014-022331`](https://doi.org/10.1146/annurev-nucl-102014-022331)
- J. Erler and M. J. Ramsey-Musolf, *Phys. Rev. D* **72**, 073003 (2005), DOI [`10.1103/PhysRevD.72.073003`](https://doi.org/10.1103/PhysRevD.72.073003)
- NIST Atomic Spectra Database (`Yb I` and `Yb II` energy levels).
