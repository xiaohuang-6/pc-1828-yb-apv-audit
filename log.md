# Work Log — PC-1828 (Yb `Z = 70` APV Audit and Upgrade)

1. **Prior issues and challenge check (2026-12-25):**
   - Verified no open or accepted solution issue existed for `PC-1828`.
   - Reviewed closed challenge `#542` (`challenge-upheld`): confirmed `arXiv:2408.00477` (`Phys. Rev. A 110, 042818 (2024)`) is a neural-network CI study for `Fe^{16+}` and `Ni^{12+}` and must not be cited as Yb APV progress.
   - Confirmed `solve.py` is shared with sibling `PC-4911` (`Cs, Z = 55`, issue `#7465`).

2. **Line-by-line audit of `solve.py` and all 8 shards (`2,048` samples):**
   - Recorded SHA-256 digests and summary statistics in `submission/archive_audit_summary.json` (`solve.py` SHA-256 `86372da6d0ae4be15234517a7c068c4bcbb90cab500dcb6a1adff2f75b2b77b7`).
   - Found inverted `5d < 6s` ordering in all `2,048/2,048` samples (`ea in [-18.156, -3.102] Ha`, `eb in [-40.424, -13.681] Ha`, `eb - ea in [-22.27, -10.58] Ha`), `max|second| == 0.0`, `0/256` sign flips between `h=0.006` and `0.00075` yet `sum(h=0.006)/sum(h=0.00075)` in `[1.207, 2.994]` (median `1.522`) at `R_max = 100`.
   - Derived the exact non-relativistic limit of the Dirac `gamma_5` weak overlap: `P_p Q_s - Q_p P_s -> (1/(2c)) [P_p P_s' - P_s P_p' - 2 P_s P_p / r]`. Confirmed `solve.py`'s `weak(u)` omits the `-2 u_s u_p / r` term (yielding `-1/3` ratio & sign flip as `R -> 0`) and introduces a `+50%` one-sided gradient error at `r_0 = h` for `u_p ~ r^2`.
   - Confirmed `right = 0` omits the dominant two-valence neutral `Yb I` near-degenerate channel (`Delta E = 24489.102 - 25068.222 = -579.120 cm^{-1}`).

3. **Pure-stdlib relativistic solver implementation and debugging:**
   - Built `submission/yb_apv_solver.py` (RK4 radial Dirac on uniform `t = ln r` grid with exact midpoint evaluations).
   - Fixed initial `kappa > 0` point-nucleus boundary sign `Q/P = +(gamma + kappa)/(Z alpha)` and switched from interpolated `V` to exact midpoint grid entries `r_h`, driving `Z = 70` `1s_{1/2}` relative error from `1.28e-5` to `1.14e-14`.
   - Calibrated GSZ potentials for `Yb II (Z_c = 2, d = 0.60, H = 3.58564)` and `Yb I (Z_c = 1, d = 1.30, H = 10.54784)` to NIST levels.
   - Added finite 2pF Fermi nuclei (`t = 2.30 fm`) for `^{168,170,172,174,176}`Yb, exact finite-nucleus Uehling VP (`K_3` quadrature switching to exact `K_2` outside `r > 5 r_max_nuc` to avoid subtraction cancellation at `r = 1e-2 a_0`), and exact `O(N)` Sternheimer Green's-function solver.
   - Caught and fixed: (a) box-wall clipping for `12p..14p` at `R_max = 60 a_0` by restricting bound-state SOS to `2p..10p_{1/2}` with strict node-count assertions; (b) `r = 1e-2 a_0` Uehling log-table subtraction error by using direct `K_2`; (c) exponential-tail finite-difference stencil truncation in the 4th-order ODE residual diagnostic by evaluating `r_nuc < r <= 10 a_0` (`4.78e-6`); (d) Python 3.6 compatibility in `tamper_test.py`.

4. **Verification and tamper testing:**
   - `bash submission/verify.sh` passed twice identically (`results_sha256 = 984e47a898930ad8202c87d2b6a943ccc6f2d27a9dcfa29271e052dcac0b3ef`, `byte_identical_repro = true`, `n_failures = 0`).
   - `bash submission/verify.sh --tamper` rejected all `8/8` independent mutations with `rc = 1`.
   - Verified every cited DOI via Crossref API and opened abstracts for `arXiv:1102.5145`, `1804.05747`, `1903.06326`, and `2611.07997`.
