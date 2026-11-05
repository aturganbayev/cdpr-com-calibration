# Methodology: Center-of-Mass Self-Calibration for the SPARKY Eight-Cable Platform

Prepared: October 22, 2026. Draft for the Materials and Methods section of the Plan B report and for discussion with Prof. Caverly.
Builds on: Caverly et al. (2024) online self-calibration with PDOP/ODOP; Nguyen and Caverly (2021) FK error covariance; Mahnke and Caverly (2025) fast iterative FK; Pott (2018) chapters on statics, force distribution, and calibration.

---

## 0. Summary of the approach

The platform is a suspended, overconstrained cable-driven parallel robot: eight cables, six degrees of freedom, gravity keeps the cables taut. At rest, the cable tensions must balance the platform's weight in force and in moment, and the moment balance depends on where the center of mass (CoM) sits in the platform frame. That dependence is linear, so the CoM can be identified from static dwells using the robot's own measurements, cable lengths from the winch encoders and cable tensions from motor torque, with an external pose reference used only for validation.

The estimator is built in two stages that share one model:

- **Stage A, pose known.** With the platform pose measured by Vicon at each dwell, the moment balance is a linear least-squares problem in the CoM. This isolates CoM identification from pose-estimation error and runs immediately on the November 2025 dataset.
- **Stage B, self-calibration.** The pose is estimated from cable lengths and tensions inside the lab's inner-loop/outer-loop self-calibration algorithm, with the CoM and the cable-length biases as the calibration parameters. The lab's position and orientation dilution-of-precision metrics (PDOP, ODOP) are extended with a CoM dilution of precision (CDOP) that selects dwells and decides when the estimate can be trusted.

The central physical fact that shapes the experiment design is that a level platform cannot reveal the vertical CoM component. Tilted dwells are required, and the identifiability analysis quantifies how much tilt and how many dwells are needed given the tension measurement quality. Everything is validated in simulation with Monte Carlo trials against a known CoM before any hardware run, and the predicted covariance is checked against the empirical scatter so the reported error bars are credible. The same framework extends to the inertia tensor with dynamic excitation; that extension is outlined at the end but is outside the core deliverable.

---

## 1. Model

### 1.1 Frames, geometry, and conventions

World frame $\mathcal{F}_w$ at the CDPR floor marker (the Vicon origin since November 21, 2025). Platform frame $\mathcal{F}_p$ at the platform's geometric reference point, the origin of `attachment_points` and `payload_vertices` in `SPARKY/sparky_config.json`. Pose $\boldsymbol{\rho} = [\mathbf{r}^\top\ \boldsymbol{\theta}^\top]^\top$ with $\mathbf{r}$ the platform origin in $\mathcal{F}_w$ and $\boldsymbol{\theta}$ an unconstrained attitude parameterization (XYZ Euler angles, matching the runtime's `[x,y,z,roll,pitch,yaw]`); $\mathbf{R}(\boldsymbol{\theta})$ rotates platform-frame vectors into world-frame vectors.

For cable $i = 1..8$: anchor $\mathbf{a}_i$ in $\mathcal{F}_w$ (`stands`), attachment $\mathbf{b}_i$ in $\mathcal{F}_p$, cable vector and unit vector

$$\mathbf{l}_i = \mathbf{a}_i - \mathbf{r} - \mathbf{R}\mathbf{b}_i,\qquad \ell_i = \lVert \mathbf{l}_i \rVert,\qquad \mathbf{u}_i = \mathbf{l}_i/\ell_i .$$

These match `find_cables` in SPARC-SIM (cable points from attachment to stand). The structure matrix, with moments taken about the platform origin in world axes, matches `calculate_structure_matrix`:

$$\mathbf{A}(\boldsymbol{\rho}) = \begin{bmatrix} \mathbf{u}_1 & \cdots & \mathbf{u}_8 \\ (\mathbf{R}\mathbf{b}_1)\times\mathbf{u}_1 & \cdots & (\mathbf{R}\mathbf{b}_8)\times\mathbf{u}_8 \end{bmatrix} \in \mathbb{R}^{6\times 8}.$$

Two geometry questions must be settled before modeling: whether the runtime and the November 2025 experiment used `attachment_points` or `payload_vertices` as $\mathbf{b}_i$ (the Drive geometry matches `payload_vertices`), and which stand survey applies to each dataset (December 1, 2025 for the November runs; March 13, 2026 or a new survey for new runs).

### 1.2 Static equilibrium with an unknown center of mass

Let $\mathbf{c}$ be the CoM position in $\mathcal{F}_p$, $m$ the platform mass, and $\mathbf{g}_w = [0,0,-g]^\top$. With $\mathbf{g}_p = \mathbf{R}^\top\mathbf{g}_w$ the gravity vector expressed in the platform frame, force and moment equilibrium about the platform origin, written in $\mathcal{F}_p$, are

$$\mathbf{F}_p = -\,m\,\mathbf{g}_p,\qquad \mathbf{M}_p = -\,m\,\mathbf{c}\times\mathbf{g}_p = m\,[\mathbf{g}_p]_\times\,\mathbf{c},$$

where $[\mathbf{F}_p;\mathbf{M}_p] = \mathrm{blkdiag}(\mathbf{R}^\top,\mathbf{R}^\top)\,\mathbf{A}(\boldsymbol{\rho})\,\mathbf{t}$ is the cable wrench and $[\cdot]_\times$ is the cross-product matrix. Three properties follow directly and drive the whole design:

1. **The moment equation is linear in $\mathbf{c}$** with coefficient $m[\mathbf{g}_p]_\times$. Given pose and tensions, the CoM is a linear least-squares unknown; no nonlinear search is needed in Stage A.
2. **$[\mathbf{g}_p]_\times$ has rank 2 with null space along $\mathbf{g}_p$.** At any single static pose, the CoM component along the local gravity direction produces no moment and is invisible. For a level platform that component is exactly $c_z$. Only tilting rotates $c_z$ into the observable plane, with sensitivity $m g\sin\vartheta$ for tilt angle $\vartheta$; a set of level dwells, however large, cannot identify $c_z$.
3. **The force equation does not involve $\mathbf{c}$** but ties the tension scale to the mass: $\sum_i t_i\mathbf{u}_i = m g\,\hat{\mathbf{z}}_w$. A scale error in the tension measurement is indistinguishable from a mass error here, so the mass is fixed by weighing and the force equation becomes a consistency check on the tensions.

Note on SPARC-SIM: `calculate_external_wrench` in `tension_solvers/eight_cable/solvers.py` returns the force the cables must supply as $m(\mathbf{a}-\mathbf{g})$ but the gravity moment as $(\mathbf{R}\mathbf{c})\times(m\mathbf{g})$, which has the opposite sign to the force convention and to its own inertial moment term $(\mathbf{R}\mathbf{c})\times(m\mathbf{a})$; consistent with the derivation above it should be $-(\mathbf{R}\mathbf{c})\times(m\mathbf{g})$. With `center_of_mass = [0,0,0]` in every config this has never had an effect. It must be verified with a unit test using a known offset and fixed before the solver is used to generate calibration data.

### 1.3 Measurement models

Following the generalized model $\mathbf{f}(\boldsymbol{\rho}, \mathbf{y}, \mathbf{v}, \boldsymbol{\beta}) = 0$ of Caverly et al. (2024), with $\mathbf{y}$ the measurements, $\mathbf{v} \sim \mathcal{N}(0,\mathbf{Q}_v)$ noise, and $\boldsymbol{\beta}$ constant biases and parameters:

| Measurement | Model | Noise and bias |
|---|---|---|
| Cable length (encoder) | $\tilde{\ell}_i = \ell_i(\boldsymbol{\rho}) + \delta_i + v_{\ell i}$ | $\sigma_\ell \approx 0.5$ to $1$ mm; the following error is $\pm 0.1$ mm and the uncertainty is dominated by homing against `cable_lengths_at_payload_zero_m`; $\delta_i$ is constant per homing |
| Cable tension (motor torque) | $\tilde{t}_i = s_d\, t_i + b_{d,i} + v_{ti}$, $d \in \{\text{raise},\text{lower}\}$ | From the February–April 2026 bench calibration: raising over-reads, lowering under-reads, 10–50 % at low loads. The scale and bias are fitted from the bench data first; $\sigma_t$ is kept in the 2–5 N range for design until the fit says otherwise |
| Pose (Vicon; Stage A and validation) | $\tilde{\boldsymbol{\rho}} = \boldsymbol{\rho} + v_\rho$ after the marker-to-platform transform | $\sigma_r \approx 0.5$ mm, $\sigma_\theta \approx 0.1°$ after averaging a 1.5 s dwell; the marker-to-platform offset is a fixed calibration, currently hard-coded in the lab's `validate_data.m` |
| Mass (bench scale) | $\tilde{m} = m$ | Gram resolution; treated as known |

Tension biases $b_{d,i}$ are separable from $\mathbf{c}$ only through pose diversity: a constant bias produces the moment $\sum_i (\mathbf{R}\mathbf{b}_i)\times\mathbf{u}_i\, b_i$, whose dependence on pose differs from that of $m[\mathbf{g}_p]_\times\mathbf{c}$. Whether to co-estimate them is decided by the identifiability analysis.

---

## 2. Identifiability analysis (Milestone 1.2)

Parameter vector for the static problem: $\boldsymbol{\beta} = [\mathbf{c}^\top\ \boldsymbol{\delta}^\top\ (\mathbf{b}_t^\top)]^\top$. For a candidate set of $N$ dwell poses, the residual Jacobians with respect to $\boldsymbol{\beta}$ and the poses are stacked, weighted by the measurement covariance, and inverted to the parameter covariance exactly as in eq. (5) of the 2024 paper. Three outputs:

1. **Rank and conditioning** of the CoM block as a function of the pose set, confirming numerically what section 1.2 shows analytically: level poses leave $c_z$ unobservable, and tilt about two non-parallel axes is required for full rank.
2. **CoM dilution of precision**, by analogy with PDOP: $\mathrm{CDOP} = \sqrt{\mathrm{tr}\,\mathbf{P}_{cc}}$, where $\mathbf{P}_{cc}$ is the $3\times3$ CoM block of the parameter covariance. It is the predicted standard deviation of the CoM estimate in meters and serves both for pose-set design and, in Stage B, as the data-selection and release metric alongside PDOP and ODOP.
3. **Design curves**: CDOP versus tilt angle, number of dwells, and tension noise; separability of $\mathbf{c}$ from $\boldsymbol{\delta}$ and $\mathbf{b}_t$.

Order-of-magnitude expectation for SPARKY ($m g \approx 32$ N, attachment radius $\approx 0.25$ m): each dwell's moment residual carries noise of about $0.6\,\sigma_t$ N·m, so one level dwell constrains $c_x, c_y$ to roughly $20\,\sigma_t$ mm (35 mm at $\sigma_t = 2$ N), and one dwell tilted by $15°$ constrains $c_z$ to roughly $75\,\sigma_t$ mm. Averaging $N$ independent dwells divides these by $\sqrt{N}$: 100 tilted dwells at $\sigma_t = 2$ N give about 15 mm on $c_z$ and 4 mm on $c_x, c_y$. Biases do not average out, which is why the tension correction matters more than the number of dwells. These are planning figures; the simulation replaces them.

---

## 3. Estimator

### 3.1 Stage A: pose-known linear estimator

With the pose known from Vicon at dwell $k$, the moment equation gives a linear measurement of $\mathbf{c}$:

$$\mathbf{z}_k = \mathbf{R}_k^\top \sum_i (\mathbf{R}_k\mathbf{b}_i)\times \tilde{t}_{ki}\mathbf{u}_{ki} = m\,[\mathbf{g}_{p,k}]_\times\,\mathbf{c} + \mathbf{e}_k .$$

Stacking $N$ dwells, the weighted least-squares estimate and its covariance are

$$\hat{\mathbf{c}} = \left(\sum_k \mathbf{H}_k^\top \mathbf{Q}_k^{-1}\mathbf{H}_k\right)^{-1}\sum_k \mathbf{H}_k^\top\mathbf{Q}_k^{-1}\mathbf{z}_k,\qquad \mathbf{P}_{cc} = \left(\sum_k \mathbf{H}_k^\top\mathbf{Q}_k^{-1}\mathbf{H}_k\right)^{-1},$$

with $\mathbf{H}_k = m[\mathbf{g}_{p,k}]_\times$ and $\mathbf{Q}_k = \sum_i \sigma_t^2\, \mathbf{m}_{ki}\mathbf{m}_{ki}^\top$, where $\mathbf{m}_{ki} = \mathbf{R}_k^\top\big((\mathbf{R}_k\mathbf{b}_i)\times\mathbf{u}_{ki}\big)$ is the moment arm of cable $i$ in the platform frame. If tension biases are co-estimated, $\mathbf{b}_t$ is appended to the unknowns with the regressor $[\mathbf{m}_{k1}\ \cdots\ \mathbf{m}_{k8}]$. The force equation is used as a per-dwell consistency check: $\lVert \sum_i \tilde{t}_{ki}\mathbf{u}_{ki} - m g\,\hat{\mathbf{z}}_w \rVert$ exposes tension scale error or a wrong mass before it contaminates the CoM.

Stage A isolates the CoM identification from pose-estimation error. It is the first thing run on the November 2025 dataset and on the new hardware data, and it is the reference against which Stage B is judged.

### 3.2 Stage B: self-calibration with unknown pose

This is the extension of the lab's algorithm. The generalized model at dwell $k$ stacks loop closure and static equilibrium:

$$\mathbf{f}(\boldsymbol{\rho}_k, \mathbf{y}_k, \mathbf{v}_k, \boldsymbol{\beta}) = \begin{bmatrix} \tilde{\boldsymbol{\ell}}_k - \boldsymbol{\ell}(\boldsymbol{\rho}_k) - \boldsymbol{\delta} \\ \mathrm{blkdiag}(\mathbf{R}_k^\top,\mathbf{R}_k^\top)\,\mathbf{A}(\boldsymbol{\rho}_k)\,\tilde{\mathbf{t}}_k + m\begin{bmatrix}\mathbf{g}_{p,k} \\ -[\mathbf{g}_{p,k}]_\times\mathbf{c}\end{bmatrix} \end{bmatrix} \in \mathbb{R}^{14},$$

with $\mathbf{y}_k = [\tilde{\boldsymbol{\ell}}_k; \tilde{\mathbf{t}}_k]$, $\mathbf{v}_k$ the length and tension noise, and $\boldsymbol{\beta} = [\mathbf{c}; \boldsymbol{\delta}]$ (plus tension biases if section 2 shows they are separable). The 2024 paper's structure applies unchanged, which is the point of casting the problem this way:

- **Inner loop** (per dwell): weighted nonlinear least squares in $\boldsymbol{\rho}_k$ with the current $\hat{\boldsymbol{\beta}}$, residual covariance $\mathbf{H} = \mathbf{J}_v \mathbf{Q}_v \mathbf{J}_v^\top$, Levenberg–Marquardt update as in eq. (4). The Halley-type solver of Mahnke and Caverly (2025), implemented as `tt_hessian` in SPARC-SIM and SPARC-RT, is the fast alternative. The six equilibrium rows add attitude information that the eight length rows give only weakly.
- **Outer loop** (over $N$ dwells): joint estimate of $\mathbf{x} = [\boldsymbol{\beta}; \boldsymbol{\rho}_{k_1}; \ldots; \boldsymbol{\rho}_{k_N}]$ by eq. (8), covariance $\mathbf{P} = (\mathbf{J}_{\beta\rho}^\top \bar{\mathbf{H}}^{-1}\mathbf{J}_{\beta\rho})^{-1}$.
- **Data quality**: PDOP and ODOP from the pose blocks of $\mathbf{P}$ as in eqs. (6) and (7), and CDOP from the CoM block. A new dwell replaces a randomly chosen one in the outer-loop set only if all three decrease; the CoM estimate is released to the inner loop only when CDOP is below threshold. Thresholds come from the success criteria in section 6.
- **Offline use**: as the paper notes, the same computation runs on a static set of poses, which is how the capstone uses it.

Stage B removes the need for Vicon in operation. Vicon then serves only as ground truth for the pose estimates, which is the validation the proposal asks for.

### 3.3 Pose-set design

Dwell poses are chosen by minimizing CDOP subject to the hardware limits (the teleop bounds and the $15°$ orientation limit in `sparky_config.json`; the lab's limits document allows $\pm20°$ roll and pitch and $\pm10°$ yaw at $(0,0,1)$ m) and to tension feasibility checked with the SPARC-SIM solver after the sign fix. The expected result is a grid of positions in the central workspace, each visited level and tilted $\pm\vartheta$ about $x$ and about $y$, ordered as a short path, held for 3 s with `stopped = 1`, and generated with SPARKY's trajectory tools so the export carries the config hash. The existing trajectory validator assumes zero orientation, so tilted dwells are checked with a direct tension computation at each pose.

---

## 4. Simulation validation (Milestone 1.3)

1. **Rigid inverse-kinematics simulation.** For a true $\mathbf{c}^\ast$, mass, geometry, and pose set: tensions from the SPARC-SIM distribution with the corrected wrench, lengths from inverse kinematics; add length noise, length biases, and the tension error model (scale, bias, noise, with the raise/lower dependence assigned by the approach direction of each dwell). Run Stage A and Stage B. Monte Carlo over 200 or more trials per configuration.
2. **Elastic simulation.** Linear cable stiffness $k_i = EA/\ell_i$ from the config ($EA \approx 290$ kN, so a 10 N tension change stretches a 3 m cable by about 0.1 mm). Solve the geometrico-static equilibrium for pose and tensions given commanded lengths; the platform settles where the elastic cables balance the true CoM, so both tensions and pose carry CoM information. On SPARKY the pose channel is expected to be sub-millimeter; the simulation quantifies it and shows why the tension channel dominates.
3. **Studies**: CoM error versus tension noise and bias, versus tilt angle, versus number of dwells, versus CoM offset magnitude; separability of $\mathbf{c}$ and $\boldsymbol{\delta}$; Stage B pose error with and without the CoM and bias corrections.
4. **Consistency test**: the normalized error $(\mathbf{c}^\ast - \hat{\mathbf{c}})^\top \mathbf{P}_{cc}^{-1}(\mathbf{c}^\ast - \hat{\mathbf{c}})$ should follow $\chi^2_3$ across trials. This is what allows the reported CDOP to be trusted on hardware.

Hardware work does not begin until Stage A and Stage B meet the success criteria in simulation with the pessimistic tension model.

---

## 5. Experimental validation on SPARKY (Milestones 2.1 to 2.3)

### 5.1 Ground truth

- **Mass**: bench scale, platform alone and with each payload configuration.
- **$c_x, c_y$**: balance the platform on a knife edge or rod in two orientations; three repetitions; expected repeatability 1 to 2 mm.
- **$c_z$**: suspend the platform from a single point in two different attitudes and intersect the plumb lines, or compute from CAD plus weighed components. This is the least precise axis, and its uncertainty is reported with it.
- **Known shifts**: adding mass $m_a$ at a known position $\mathbf{p}_a$ moves the CoM to $(m\mathbf{c} + m_a\mathbf{p}_a)/(m + m_a)$. Three or four configurations (baseline and plates of 0.5 to 2.3 kg at $+x$, $+y$, $+z$ offsets; the lab has scale-checked plates in these sizes) give known differences that are validated even if the absolute $c_z$ reference is uncertain.

### 5.2 Procedure for one configuration

1. Home; record `cable_lengths_at_payload_zero_m` and the config hash; survey the stands with Vicon if they have been moved.
2. Run the designed dwell trajectory with Vicon recording. Two repetitions, the second visiting the dwells in reverse order so each pose is approached from both directions, which exposes the tension hysteresis directly.
3. Record the runtime log, the Vicon export, and, unless the runtime logger has been modified to carry timestamps, a laptop capture of the `sparc/pose`, `sparc/tensions`, and `sparc/cable_lengths` topics with wall-clock stamps.
4. Weigh and balance the platform before and after.

### 5.3 Data pipeline

A loader for each log generation (November 2025 `Motor*` schema with the fused last header token; May 2026 `measured_tension_*` schema with state comment lines; the current `split_trajectory_logs.py` output). Dwell segmentation from `stopped` edges or state markers; alignment to Vicon by the dwell edges, with cross-correlation on speed as fallback; averaging of the last 1.5 s of each dwell; rejection of dwells with non-nominal motor status; application of the fitted tension correction by approach direction.

### 5.4 Metrics

- **CoM error** against ground truth, per axis, with the predicted $\mathbf{P}_{cc}$; consistency across repetitions and configurations.
- **Known-shift recovery**: estimated versus predicted CoM displacement when test masses are added.
- **Tension prediction residual** before and after calibration: with $\hat{\mathbf{c}}$ in the wrench, the predicted tension distribution at each dwell is compared with the measured tensions. This is the direct physical effect of the CoM and the metric Milestone 2.3 should use.
- **Pose accuracy** before and after: Stage B pose estimates against Vicon, with and without the co-estimated length biases and the tension rows. Rigid-cable FK from lengths alone is insensitive to the CoM, so the pose improvement comes through $\boldsymbol{\delta}$ and the tension rows, and the report must say so.

### 5.5 Use of the November 2025 dataset

The 51 runs are the development and first-results dataset. Stage A on their dwells gives $c_x, c_y$ under the assumption $m = 3.70$ kg (implied by the planned wrench), and Stage B is exercised end to end against Vicon. They cannot give $c_z$ (all poses level) or a defensible absolute accuracy (no measured mass or CoM, uncorrected tensions), and they are reported as such.

---

## 6. Deliverables and success criteria

| Item | Criterion (proposed, to confirm with advisor) |
|---|---|
| Identifiability analysis | Closed-form and numerical demonstration that $c_z$ needs tilt; CDOP design curves; separability of $\mathbf{c}$, $\boldsymbol{\delta}$, tension biases |
| Stage A in simulation | CoM error consistent with predicted $\mathbf{P}_{cc}$ ($\chi^2$ test); $c_x, c_y$ within 5 mm and $c_z$ within 15 mm at $\sigma_t = 2$ N with 100 dwells |
| Stage B in simulation | CoM accuracy within 20 % of Stage A; pose RMS against truth improved over uncorrected FK; PDOP/ODOP/CDOP thresholds that trigger release of the estimate |
| Hardware, Stage A | $c_x, c_y$ within 10 mm of the balance measurement; known-shift recovery within 20 % of the predicted displacement; $c_z$ reported with its uncertainty |
| Hardware, Stage B | Pose estimates within 10 mm and 1° of Vicon at dwells after calibration; tension prediction residual reduced relative to the zero-CoM model |
| Tension correction | Fitted raise/lower model from the bench data with residual below 1 N over 10 to 60 N |
| Procedure | Written calibration procedure (poses, masses, data, scripts) reusable on the Ward Hall system |

Mapping to the proposal: Milestones 1.1 to 1.3 are sections 1, 2, and 4; Milestones 2.1 to 2.3 are section 5.

---

## 7. Implementation plan

Code lives in SPARC-SIM under `research_ideas/com_calibration/` until stable, with robot-specific scripts and data under SPARKY. Reused from SPARC-SIM: `find_cables`, `calculate_structure_matrix`, `inverse_kinematics`, the FK solvers in `kinematics/fk/`, the tension solvers (after the sign fix), and `validateTrajectory` for the level poses.

| Module | Purpose |
|---|---|
| `statics.py` | Cable wrench in the platform frame and the $m[\mathbf{g}_p]_\times$ regressor |
| `loaders.py` | November 2025, May 2026, and current log schemas; Vicon Objects export; dwell segmentation and alignment; status screening |
| `tension_model.py` | Fit and apply the raise/lower torque-to-tension correction from `Measuruement Data.xlsx` and the bench CSVs |
| `dop.py` | Parameter information matrix; PDOP, ODOP, CDOP; pose-set design |
| `stage_a.py` | Pose-known linear CoM estimator with covariance and force-balance check |
| `stage_b.py` | Inner-loop FK with equilibrium rows, outer-loop joint estimate, data-selection and release logic |
| `sim_rigid.py`, `sim_elastic.py` | Data generators with noise, bias, hysteresis; Monte Carlo harness; $\chi^2$ consistency |
| `SPARKY/calibration/` | Tilted-dwell trajectory generator, experiment runner, ground-truth records, report figures |

Unit tests: structure-matrix and wrench signs against a hand-computed two-cable case; Stage A recovers a known $\mathbf{c}$ exactly from noise-free data; Stage B reduces to the 2024 algorithm when the equilibrium rows are removed.

---

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Tension error too large after correction | Install the two bench load cells on two cables for the calibration runs; estimate the remaining six tension biases as nuisance parameters; report CDOP honestly |
| Tilted dwells not permitted | $c_x, c_y$ from level dwells; $c_z$ from the suspension test and known-shift experiments; state the limitation |
| Vicon unavailable | Stage B only, validated by self-consistency, known-shift recovery, and tension residuals |
| Stands moved since the last survey | Re-survey with Vicon before the session (scripts exist in `SPARC-SIM/vicon/`) |
| Hardware week lost | Full Stage A and Stage B results on the November 2025 dataset plus simulation; the new-session protocol is the documented procedure |

---

## 9. Outlook: extension to the inertia tensor

The static model is the gravity-only case of the platform's Newton–Euler equations, which are linear in the ten inertial parameters $[m,\ m\mathbf{c},\ \mathrm{vec}(\mathbf{I})]$. With dynamic excitation and the same weighted least-squares machinery, the inertia tensor becomes identifiable from the cable wrench, angular velocity, and accelerations. On SPARKY the signal is small: the bare frame's inertia is near 0.06 kg·m², so an angular acceleration of 2 rad/s² produces about 0.1 N·m, below the moment noise implied by torque-derived tensions, and motor torque includes drum inertia and friction exactly when the inertia signal appears. The practical route for the prototype is an analytical value from CAD and weighed components, checked by a bifilar or trifilar pendulum test; the robot-based identification is a simulation study with a stated sensor requirement (in-line load cells, an IMU) that becomes viable on the Ward Hall platform, whose inertia is about a hundred times larger. This extension is documented separately and is not part of the core deliverable.
