# Handoff Instructions: Closed-Loop RL Control of the Lunar Cartpole with Organoid Model V5b

This note hands off the next implementation phase to the agent running simulations (locally or on NERSC Perlmutter). **No RL code has been written yet** for the lunar cartpole + V5b pairing; the model specification and verification script are complete and locked.

---

## 1. Objective

Test whether pair-based neuroplasticity in **V5b** (`D=4` latent modes, `N=110` observable neurons, `M=12` stimulation channels, `K=1` plastic gain per channel) allows an RL agent to learn **indirect two-encoder $\to$ four-output two-sided differential proportional control** of the **lunar cartpole**, significantly increasing the **40-second survival rate (FOM)** over a matched **random-pair stimulation baseline**.

Execute in **two stages**:
1. **Stage 1 — Synthetic V5b validation:** Clean `1.0 Hz` idle firing rate, all latent decay times $\le 100\unit{ms}$ (no multi-window phase lag), and a verified static gain map jumping from `0%` (untrained) to `78%` (`39/50`, potentiated). Validate the entire closed-loop RL pipeline, baselines, and statistical tests here first.
2. **Stage 2 — Real-data drop-in swap (P006640 on NERSC):** Swap synthetic $(A, C, \beta, \gamma)$ for the real fitted idle archive (`rate1_w01_d4.initV5.npz`, exact same dimensions `D=4, N=110`), verify its 4-neuron lunar cartpole gain map, recalibrate $(\chi_0, \delta)$ if needed, and run the identical RL vs. random-pair benchmark.

---

## 2. Reference Files (Read These First)

* **V5b model spec (self-contained):** `docs/organoid_modelV5b.tex` (compiled: `docs/organoid_modelV5b.pdf`, rebuild via `docs/buildTex.sh 7`).
* **V5b exact numerical verifier:** `docs/verify_organoid_modelV5b.py` — run `python3 docs/verify_organoid_modelV5b.py` first to verify your environment reproduces every Appendix A table and plot.
* **Lunar cartpole plant & idealized 4-neuron 10 Hz benchmark:** `docs/control_moon_cartpole.tex` (Section 4, Table 6: idealized 4-neuron 10 Hz Two-sided differential P-control achieves `71.7%` 60 s survival at $K_P=30\unit{N/rad}$, $1.3\unit{N/spike}$).
* **Reusable vectorized RL codebase (prior take-1 study):** `codeRL_modelV5/` (`organoid_v5.py`, `stimulate_v5.py`, `select_v5.py`, `loop_v5.py`, `train_v5.py`, `report_rl_v5.py`, `salloc_v5.sh`).
  * **Important:** `codeRL_modelV5/organoid_v5.py` already implements the exact V5b bin-level equations (same `A, C, B0, beta, gamma, E, R, d, h, e, w, z` update order!).
  * **Do not modify `codeRL_modelV5/` in place** (keep take-1 reproducible). Create a new sibling directory **`codeRL_moon_V5b/`** adapting `organoid_v5.py` and the loop/training scripts for the lunar cartpole and 4-neuron readout.
* **Optional burst-normalized decoder reference:** `docs/take2_changes.txt` (Item 2: `(r_A - r_B)/(1 + f_avr)`).

---

## 3. Stage 1 Specification — Synthetic V5b + Lunar Cartpole

### 3.1 Organoid (`D=4, N=110, M=12, K=1`)
Use the exact Section 8 specification in `docs/organoid_modelV5b.tex`:
* $\Delta = 1\unit{ms}$, $\tau_{\rm abs} = 4\unit{ms}$, $\gamma_i = 1.5$, $\tau_R = 15\unit{ms}$, $\lambda_{\rm ref} = 1\unit{Hz}$, $\eta \in [-8, 6]$, $\beta_i = -0.25$ (stationary idle rate `1.00 Hz`).
* $A = \operatorname{diag}\!\left(\begin{bmatrix}0.99 & 0.025\\ 0 & 0.99\end{bmatrix},\; 0.975,\; 0.97\right)$ ($4\times 4$; $\rho(A)=0.99$, $\|A\|_2 \simeq 1.0026$).
* $C_i = 0.036\,\mu_\star\tr + 0.085\,t_i\tr$ ($110\times 4$, $t_i \perp \mu_\star$ unit vector in modes 2–4).
* Stimulation: $g_a = 1$, $U_a = 0.2$, $\tau_D = 200\unit{ms}$, $(\tau_1, \tau_2) = (5, 50)\unit{ms}$, $(\omega_1, \omega_2) = (0.7, 0.3)$, $\chi = 65$, $\zeta = 0.6$.
* Plasticity: $\rho_g = 0.80$ ($m_a \in [0.20, 1.80]$), $\tau_e = 20\unit{ms}$, $\delta_c^+ = \delta_c^- = 0.5$, $\theta_c = 0$, $\kappa_c = 0.5\,l_c / (l_c\tr\Sigma l_c)^{1/2}$, $\psi_c = 0.5$, $\tau_w = 30\unit{min}$ (`1800 s`), $\tau_z = 2\unit{h}$ (`7200 s`).
* **Initial state:** Exact stationary $x_0 \sim \mathcal N(0, \Sigma)$ via Cholesky of $\Sigma$ (already in `organoid_v5.py`), $\mathbf{w}_0 = \mathbf{0}$, $h_0 = e_0 = R_0 = 0$, $d_0 = E_0 = 1$, $z_0 \sim \mathcal N(0, 1)$.

### 3.2 Plant & Four-Neuron Differential Interface
* **Plant (`docs/organoid_modelV5b.tex` Eq. 29):**
  $m_c = 10\unit{kg}$, $m_p = 1.0\unit{kg}$, $l = 18\unit{m}$, $g = 1.6\unit{m\,s^{-2}}$, control step $h = 0.20\unit{s}$ (`200` bins), explicit Euler on $(\theta, \dot\theta)$, cone limit $|\theta| \le 16^\circ$, **episode horizon $T = 40\unit{s}$ (`200` windows)**.
* **Episode start (CRITICAL — use symmetric starts for RL):**
  Draw $\theta_0$ symmetrically on both sides of upright, e.g., $\theta_0 \sim \operatorname{Uniform}([-5^\circ, +5^\circ])$ (or random sign $\pm 2.9^\circ$) with $\dot\theta_0 \sim \operatorname{Uniform}([-0.5^\circ/\mathrm{s}, +0.5^\circ/\mathrm{s}])$ and $F_0 = 0$. Avoid fixed one-sided starts like always $-2.9^\circ$, which let RL bias early learning toward a single encoder.
* **Roles (`2` encoders $\to$ `4` output decoders + training pool):**
  * Select 2 encoders $(a_1, a_2)$ and 4 unstimulated decoders $A=\{A_1, A_2\}$, $B=\{B_1, B_2\}$ with strong balanced push–pull sensitivity ($P_{A,a_1}>0, P_{B,a_1}<0, P_{B,a_2}>0, P_{A,a_2}<0$) and low common-mode excitation. (For the default seeds `2026, 2029` in `verify_organoid_modelV5b.py`, 0-based `enc=(4, 11)`, `A=[42, 71]`, `B=[17, 102]`.)
  * Encoder rates (`Eq. 30`): $z = \min(|\theta|/10^\circ, 1)$, $q = 0.60 z + 0.40 z^2$; for $\theta \ge 0$, $(f_{a_1}, f_{a_2}) = (1+9q, 1-0.9q)\unit{Hz}$, swapped for $\theta < 0$ (pulse when time since last pulse $\ge 1/f_e$).
  * Decoder (`Eq. 31`): Unsmoothed $F_{k+1} = k_{\rm sp}(C_{A,k} - C_{B,k})$ with $k_{\rm sp} = 1.3\unit{N/spike}$.
  * **Exact speed shortcut:** When using the raw 4-neuron decoder, spikes of the other 106 neurons do not affect $x_{n+1}$, so you may optionally slice `C, beta, gamma` to the 4 readout rows during RL sweeps (keep full 110 rows whenever logging `f_avr` or testing population-normalized decoding).

### 3.3 Episodes, Pauses, and Training Pool
* **Post-episode pause (`3.4 s` continuous — DO NOT reset organoid state between episodes):**
  * First `400 ms` (`2` windows): deliver the chosen training pattern — **4 repetitions at `10 Hz`** of an ordered pair $(p_1, p_2)$ with **`5 ms` intra-pair lag**.
  * Remaining `3.0 s` (`15` windows): pulse-free settling so $h, e, d$, and evoked $x$ relax naturally before the next episode.
* **Training pool size:** Start with a **compact pool of `4–6` training channels (`12–30` ordered pairs)** drawn from the 10 non-encoder channels (with 40 s episodes, 90 ordered pairs from all 10 channels learns much more slowly per unit wall time; test 10 channels only after 4–6 channels works cleanly).
* **Organoid ensemble:** First run **`N_org = 16–24` independent plasticity realizations** $(r_c, l_c)$ on the **same** fixed synthetic anatomy $(C, B_0)$ and roles so every organoid shares one known static 2D Gain Map ceiling. Once validated, verify generalization across `5–10` fresh $(C, B_0)$ anatomies.

---

## 4. RL Algorithm, Reward, and Mandatory Baselines

### 4.1 Reward vs. Evaluation FOM
* **Evaluation FOM:** **40-second survival rate** (fraction of episodes reaching $40\unit{s}$ inside $\pm 16^\circ$), reported alongside mean episode duration and fraction of static gain-map headroom achieved.
* **Per-episode RL training reward:** Use **continuous episode duration $T_t \in [0, 40]\unit{s}$** (e.g., $\Delta T_t = \operatorname{mean}(T_{t-4..t}) - \operatorname{mean}(T_{t-19..t})$, or exponential moving baseline $T_t - \bar T_t$, optionally adding a small bonus $0.5\,(1 - \overline{|\theta|}/16^\circ)$ when $T_t = 40\unit{s}$). **Do not** train RL on binary 0/1 survival alone, which gives zero gradient when untrained 40 s survival starts at `0%`.

### 4.2 Pattern-Selection Policy
In `train_RL_plant_modelV5_take1.tex`, Robbins et al.'s linear probability rule $P(i) = V_i / \sum_{i'} V_{i'}$ over 90 pairs captured only `9%` of the gain-map ceiling because probability mass stayed too flat. Implement and compare:
1. **Robbins-style value rule** (from `codeRL_modelV5/loop_v5.py`, adapted to continuous $T_t$), and
2. **Sharper bandit policy** (e.g., **softmax with temperature $\tau$** or **UCB1 / Thompson sampling** over the 12–30 ordered pairs, updating $Q_i$ from post-delivery duration improvement $T_{t+1} - \bar T_t$).
Also check **delivery trigger**: in V5b, $\tau_w = 30\unit{min}$ preserves `97.8%` of weights across one 40 s episode, so triggering training whenever $T_t < 40\unit{s}$ (or $\Delta T_t \le 0$) will not erase learned weights during winning streaks; compare against delivering a pattern after every episode.

### 4.3 Mandatory Five-Condition Comparison & Statistical Test
Run all five conditions with matched random-number protocols across the `N_org` organoids:
1. **Static 2D Gain Map ($\delta = 0$):** Sweep $(m_{a_1}, m_{a_2}) \in [0.2, 1.8]^2$ on the **symmetric start distribution** FIRST. Confirm $(1,1)$ sits on the lower slope (`~0–15%` 40 s survival), $(1.8, 1.8)$ reaches a high plateau (`~75–90%`), and asymmetric corners $(1.8, 0.2)$ / $(0.2, 1.8)$ stay low.
2. **Fixed untrained organoid ($\delta = 0, \mathbf{w} = 0$):** Confirms zero false learning across conditions.
3. **Plasticity without training patterns (`None`, $\delta > 0$):** Critical control — measures how much unintended **closed-loop encoder self-pairing** drifts $(m_{a_1}, m_{a_2})$ during 40 s episodes. (If self-pairing drift is too large, verify pulse separation or slightly lower $\delta$ / raise pairs per burst.)
4. **Primary baseline — Random pairs ($\delta > 0$):** Uniformly samples from the **exact same ordered training-pair pool** under the exact same delivery schedule and pulse budget as RL.
5. **RL Adaptive pairs ($\delta > 0$):** Selects ordered pairs via RL.

**Statistical test:** Always aggregate to **per-organoid means** of 40 s survival rate (e.g., over the second half / final evaluation window of training) and run a **two-sided Wilcoxon signed-rank test across the `N_org` independent organoids** (`RL` vs. `Random pairs`, and `RL` vs. `None`). Never claim significance by pooling non-independent episodes from a single organoid! Also check the **rank correlation** between RL delivery frequency of pair $i$ and its single-delivery predicted gain-map improvement $\hat R_i$ (`train_RL_plant_modelV5_take1.tex`, Eq. `eq:predicted`).

---

## 5. Stage 2 — Drop-In Swap to Real Fitted P006640 Archive on NERSC

Once Stage 1 shows a clear, statistically significant RL gain over `Random pairs` across organoids (targeting $\ge 30\text{–}50\%$ of the gain-map headroom):

1. **Load the fitted idle archive (same `D=4, N=110` shape!):**
   * Path on NERSC CFS:
     `/global/cfs/cdirs/mpccc/balewski/2026_organoidController/tmp/2026_P006640_w0_1Hz_r1_V5model_dec19/summary/rate1_w01_d4.initV5.npz`
   * SHA-256: `1da1bd384676d90f6f6c9d79a477ca625f11cd5654e7762467f8553d938b2f0e`
   * Arrays: `A` (`4×4`, slow pair `861 ms` + fast pair `61 ms`), `C` (`110×4`), `beta` (`110`), `gamma` (`110`).
2. **Re-run 2-encoder $\to$ 4-decoder role selection on P006640:**
   * Adapt `codeRL_modelV5/select_v5.py` to score **pairs of decoders** $A=\{A_1,A_2\}$ and $B=\{B_1,B_2\}$ with matched group spontaneous rates ($2/3 \le (r_{A_1}+r_{A_2})/(r_{B_1}+r_{B_2}) \le 3/2$) and low encoder burst probability ($q_a \le 0.5$).
   * **Watch the `861 ms` slow mode:** If a quartet couples too strongly to the `861 ms` mode, carry-over phase lag across 200 ms windows may cap P-control survival. Compare the top overall separation quartet against quartets preferentially coupled to the faster `61 ms` mode.
3. **Re-calibrate $(\chi_0, k_{\rm sp}, \delta)$ via the Static 2D Gain Map:**
   * P006640's fitted $C$ has different scale from synthetic V5b; scan $\chi_0 \in \{10, 20, 30, 40\}$ and $k_{\rm sp}$ (or `decode_normalization`) until $\text{FOM}_{40\text{s}}(1,1)$ sits near `5–20%` and $\text{FOM}_{40\text{s}}(1.8, 1.8)$ peaks high.
   * Keep V5b's $\rho_g = 0.80\text{–}0.90$ and $\tau_w = 30\unit{min}$, and verify $\delta$ (likely `1–3` for P006640) gives a `~4–8%` gain shift per 4-pair delivery.
4. **Optional burst-mitigation comparison:**
   * P006640 exhibits stronger population bursts (~every `5 s`) than synthetic V5b. Compare the raw differential decoder $k_{\rm sp}(C_A - C_B)$ against the population-rate-normalized decoder $k_{\rm norm}(C_A - C_B)/(1 + f_{\rm avr})$ from `docs/take2_changes.txt` (simulating all 110 rows of $C$).
5. **Run the identical 5-condition experiment** on NERSC (using `salloc_v5.sh` / Slurm account `m4916`, logging provenance hashes + node-hours) and generate a companion report comparing Stage 1 (synthetic V5b) vs. Stage 2 (real P006640 idle fit).

---

## 6. Go / No-Go Checkpoints for the Next Agent

| Checkpoint | Gate Before Proceeding |
| :--- | :--- |
| **CP1** | `python3 docs/verify_organoid_modelV5b.py` passes cleanly. |
| **CP2** | Stage 1 static 2D Gain Map on **symmetric starts** shows $\text{FOM}_{40\text{s}}(1.8, 1.8) - \text{FOM}_{40\text{s}}(1,1) \ge 50\text{ pp}$ and low asymmetric corners. |
| **CP3** | Stage 1 $\delta = 0$ check shows all conditions agree (no bug/bias); `None` ($\delta > 0$) confirms encoder self-pairing does not dominate training pairs. |
| **CP4** | Stage 1 `RL Adaptive` beats `Random pairs` in 40 s survival rate across `N_org >= 16` organoids ($p < 0.01$, Wilcoxon signed-rank) with positive delivery–$\hat R_i$ correlation. |
| **CP5** | Stage 2 P006640 static 2D Gain Map confirms clear headroom on the lunar cartpole before launching full multi-organoid Slurm RL runs. |
