# Architecture, Algorithms & Mathematical Foundations

`kdbox` is a Python/Jupyter implementation inspired by **KD-Box** (Zhao et al., *"KD-Box: Line-segment-based KD-tree for Interactive Exploration of Large-scale Time-Series Data"*, IEEE TVCG / VIS 2021). While it preserves the core visual-analytics paradigm of the paper --- combining clutter-free density fields, low-latency spatial queries, representative curves, and coordinated multi-view exploration --- its engine is redesigned for native Python/Numba execution inside Jupyter and extends the original prototype in several algorithmic areas.

---

## 1. System Architecture: Split Backend/Frontend Execution

The original KD-Box prototype ran entirely inside the browser's JavaScript runtime, imposing an upper memory limit of roughly 100K time series due to V8 heap constraints. `kdbox` eliminates this bottleneck through a split **Numba + `anywidget`** architecture:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Python Kernel (Numba @njit + NumPy + PIL + Matplotlib)                     │
│  ├─ Preprocessing: Ragged DataFrame resampling & float64 alignment (utils) │
│  ├─ Spatial Index: Flat SoA Bounding-Volume KD-Tree in RAM (float32/int32) │
│  ├─ Query Engine : rnl_query, timebox_query, angular_query                 │
│  ├─ Rasterizer   : DDA density splatting -> 8-bit grayscale PNG (base64)   │
│  ├─ Rep Lines    : Density scoring -> Heuristic OR Curve Mean-Shift        │
│  └─ Coordinator  : MultivariateKDBox (masks + synced Matplotlib overlay)   │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ traitlets (ZMQ WebSocket: PNG + JSON + coords)
┌───────────────────────────────▼────────────────────────────────────────────┐
│ Browser Frontend (anywidget ESM + HTML5 Canvas)                            │
│  ├─ Layer 1 (axes-layer)        : L-axes, ticks, optional X/Y titles       │
│  ├─ Layer 2 (density-layer)     : Client-side colormap, gamma, opacity     │
│  ├─ Layer 3 (rep-layer)         : Representative line polylines            │
│  └─ Layer 4 (interaction-layer) : Query shapes, hit-testing, crosshair     │
└────────────────────────────────────────────────────────────────────────────┘
```

Key architectural choices:

* **Offscreen Grayscale Mask Transfer:** Python transmits a single compressed 8-bit grayscale PNG representing normalized pixel intensities (`0--255`), not a pre-colored RGBA image. The browser caches it on an offscreen `<canvas>` and applies colormapping, gamma contrast ($I' = 255 \cdot (I/255)^\gamma$), and data opacity purely client-side at 60 FPS without triggering kernel round-trips.
* **Non-Synced Index Masks:** Cross-widget and categorical attribute masks remain plain Python NumPy `int32` arrays rather than synced `traitlets`, avoiding WebSocket serialization overhead on large datasets.
* **Sequenced Multi-View Sync:** Child widgets emit a coordination signal only *after* local queries, statistics, and representative lines finish computing. `MultivariateKDBox` handles propagation under a re-entrancy guard, short-circuits unchanged sibling masks to skip redundant re-rasterization, and updates the multi-axis Matplotlib overlay inside an `ipywidgets.Output` container only after all sibling views have settled.

---

## 2. Deviations & Simplifications Relative to Zhao et al. (2021)

| Component | Original KD-Box Paper (2021) | `kdbox` Implementation | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Curve Preprocessing** | Ramer-Douglas-Peucker (RDP) curve simplification ($\varepsilon = 1\text{ px}$) | Exact consecutive segments (`create_tvs_segments`) | Zero geometric approximation error; Numba handles hundreds of thousands of raw segments natively in milliseconds. |
| **Tree Partitioning** | 3D TVS spatial-median + CCH cost splits; segments crossing split planes are split/duplicated | In-place midpoint **object partitioning** over Time & Value (`build_kd_tree`) | Guarantees strictly $1.0\times$ memory (zero duplication), prevents exponential blowup on noisy curves, and preserves 100% exact spatial pruning. |
| **Density Estimation** | Image-order per-pixel RNL gathering with 2D Curve Density Estimate (CDE) line kernel | Object-order **DDA line splatting** (`rasterize_density`) | Faster in compiled Numba on filtered subsets, produces exact integer crossing counts, and supports instant local vs. global normalization. |
| **Brush / Timebox** | Strict ghost-boundary timebox only | Dual mode: **Box Intersect** (default) + **Strict Timebox** toggle | Enables intuitive selection of peaks, troughs, and wide noisy regions while preserving strict timebox filtering when needed. |
| **Angular Query** | Per-segment slope range in time-slope space with infinite vertical ghost ranges | **Net-trend** slope across clipped $[t_{\min}, t_{\max}]$ (interactive wedge with adjustable $\pm\Delta\theta$) | Raw unsmoothed segments jitter heavily step-to-step; net-trend evaluation accurately captures macro slopes on noisy telemetry. |
| **Representative Lines** | Greedy density + curvature heuristic only (Mean-Shift noted as future work) | Selectable **Heuristic** or **Density-Weighted Curve Mean-Shift** | Mean-Shift resolves multi-bundle starvation and parallel-bundle blindness on complex datasets. |

---

## 3. Data Structure: In-Place Midpoint Bounding-Volume KD-Tree

### 3.1 TVS Segment Decomposition

Given contiguous `float32` matrices $T, V \in \mathbb{R}^{N \times M}$ (for $N$ series and $M$ time steps), `create_tvs_segments` emits a flat segment table $S \in \mathbb{R}^{N(M-1) \times 6}$ where each row stores:

```math
S_k = \left[t_{\text{start}},\; t_{\text{end}},\; v_{\text{start}},\; v_{\text{end}},\; m_k,\; i\right], \qquad
m_k = \begin{cases}
\dfrac{v_{\text{end}} - v_{\text{start}}}{t_{\text{end}} - t_{\text{start}}} & \text{if } t_{\text{end}} \neq t_{\text{start}} \\
0 & \text{otherwise}
\end{cases}
```

Segments are laid out contiguously by series index $i$, allowing $O(1)$ indexing of curve $i$'s segments at rows $[i(M-1), (i+1)(M-1))$.

### 3.2 Why In-Place Object Partitioning (BVH-Style KD-Tree)?

To stay compatible with Numba `@njit` (no Python object heap), the tree is stored as a Structure-of-Arrays (SoA) built via an iterative depth-first stack (`max_leaf_size=32`, `max_depth=15`).

A naive spatial-split KD-tree duplicates any segment straddling a split plane into *both* child subtrees. On noisy trajectories where vertical segments span multiple value subdivisions, this causes exponential reference blowup (exceeding $60\times$ the segment count at depth 15), degrading traversal speed and risking memory overflow.

Instead, `build_kd_tree` uses **in-place midpoint object partitioning**:

**1. Scale-Normalized Axis Selection & Split Threshold.** For each segment $k$, pre-compute its midpoint $\bar x_k = (\bar t_k, \bar v_k)$ from its bounding interval. At every internal node $\mathcal{N}$, the split dimension $d^* \in \lbrace 0\text{ (Time)}, 1\text{ (Value)} \rbrace$ is chosen by maximizing the **globally normalized midpoint extent**, and the split plane $\tau$ is placed at the spatial midpoint of that node's midpoint interval:

```math
d^* = \arg\max_{d \in \{0, 1\}} \frac{\max_{k \in \mathcal{N}} \bar{x}_{k,d} - \min_{k \in \mathcal{N}} \bar{x}_{k,d}}{\text{span}_d}, \qquad
\tau = \frac{1}{2}\left(\min_{k \in \mathcal{N}} \bar{x}_{k,d^*} + \max_{k \in \mathcal{N}} \bar{x}_{k,d^*}\right)
```

Restricting splits to normalized Time and Value (excluding unnormalized Slope) prevents mismatched axis scales or steep noisy slopes from dominating top-level splits, directly aligning tree partitions with the axes pruned during queries.

**2. Zero-Duplication In-Place Partitioning.** A single index permutation array of exact length $N_{\text{seg}}$ is partitioned in-place via a two-pointer sweep assigning segments with $\bar x_{k,d^*} \le \tau$ to the left child and $\bar x_{k,d^*} \gt \tau$ to the right child. If `float32` midpoint ties place all segments on one side, the builder falls back to an even 50/50 index split so recursion depth stays bounded without empty children.

**3. Tight Bounding Volumes.** Every node records the **tight axis-aligned bounding box** (AABB) enclosing all segments in its subtree. Because every segment appears in exactly one leaf ($1.0\times$ memory) and every internal node's AABB conservatively encloses its children, all spatial queries yield **bit-for-bit exact parity** with brute-force search without ever checking the same segment twice.

---

## 4. Spatial Query Formulations

Let canvas dimensions be $(W, H)$ pixels and global data bounds be $[t_{\min}, t_{\max}] \times [v_{\min}, v_{\max}]$, defining pixel-per-data-unit scale factors:

```math
s_t = \frac{W}{t_{\max} - t_{\min}}, \qquad s_v = \frac{H}{v_{\max} - v_{\min}}
```

### 4.1 Brush / Timebox Queries (`timebox_query`)

Given rectangle $B = [t_1, t_2] \times [v_1, v_2]$, `timebox_query` supports two modes controlled by `strict_mode`:

**Box Intersect (`strict=False`, default):** Existential filtering --- selects curve $c_i$ iff at least one segment intersects $B$. Tree traversal prunes nodes outside $[t_1, t_2]$ *and* outside $[v_1, v_2]$. This allows selecting local peaks, troughs, or wide envelopes where lines cross the top or bottom edge of the box.

**Strict Timebox (`strict=True`):** Universal filtering over time (Zhao et al., Sec. 4.3) --- selects $c_i$ iff $c_i$ intersects $B$ **and** intersects neither the upper ghost box $G_{\text{top}} = [t_1, t_2] \times [v_2 + \epsilon, +\infty)$ nor the lower ghost box $G_{\text{bot}} = [t_1, t_2] \times (-\infty, v_1 - \epsilon]$ for a small scale-relative boundary margin $\epsilon \gt 0$. In code, $\pm\infty$ is represented using `float32`-safe finite bounds and $\epsilon$ scales proportionally to $|v_2 - v_1|$ so behavior stays scale-invariant across arbitrary value magnitudes. Value-axis tree pruning is disabled in strict mode so segments wandering above or below $B$ are always visited to trigger invalidation.

### 4.2 Radius Nearest Line (RNL) & Pin Queries (`rnl_query`)

Given query center $(q_t, q_v)$ and pixel radius $r_{\text{px}}$, a curve $c_i$ matches if any of its segments $e$ satisfies:

```math
\min_{p \in e} \left\| \begin{bmatrix} (p_t - q_t) s_t \\ (p_v - q_v) s_v \end{bmatrix} \right\|_2^2 \le r_{\text{px}}^2
```

Measuring distance in screen-pixel space ensures circular RNL queries remain visually circular regardless of aspect ratio or axis units. Internal tree nodes are pruned whenever the squared pixel distance from $(q_t, q_v)$ to the closest point on a node's AABB exceeds $r_{\text{px}}^2$. **Pin** queries reuse `rnl_query` with a tight fixed probe radius ($3\text{ px}$).

### 4.3 Angular Queries (`angular_query`)

Given a user-drawn ray from $(s_x, s_y)$ to $(e_x, e_y)$ (normalized forward in time so $\Delta x \gt 0$) and half-width tolerance $\Delta\theta \in (0^\circ, 90^\circ)$, the visual target angle in canvas coordinates (where $+y$ points downward) is $\theta^* = \arctan(\Delta y / \Delta x)$.

**Net-Trend Evaluation (`strict=False`, used by the widget UI):** Every segment overlapping the open interval $(t_1, t_2)$ (i.e., $s_{t_2} \gt t_1$ and $s_{t_1} \lt t_2$, preventing false triggers from adjacent segments merely sharing an endpoint) is linearly clipped to $[t_1, t_2]$ to find each curve's exact entry point $(t_{\text{entry}}, v_{\text{entry}})$ and exit point $(t_{\text{exit}}, v_{\text{exit}})$. Curve $c_i$ matches iff it spans a non-degenerate interval ($t_{\text{exit}} \gt t_{\text{entry}}$) and:

```math
\left| \arctan\left(\frac{-(v_{\text{exit}} - v_{\text{entry}}) s_v}{(t_{\text{exit}} - t_{\text{entry}}) s_t}\right) - \theta^* \right| \le \Delta\theta
```

**Per-Segment Strict Mode (`strict=True`, engine-level option):** Evaluates the angle of every individual micro-segment overlapping $(t_1, t_2)$ and invalidates the curve if any single segment violates $\Delta\theta$.

---

## 5. Density Rasterization & Representative Line Extraction

### 5.1 DDA Density Rasterization (`rasterize_density`)

Each active curve's segments are projected onto pixel coordinates clamped to $[0, W-1] \times [0, H-1]$ (preventing exact $t_{\max}$ / $v_{\max}$ boundary points from clipping out of bounds) and rasterized using a Digital Differential Analyzer (DDA) stepping $\max(|\Delta x|, |\Delta y|) + 1$ pixels per segment into an integer accumulator $G \in \mathbb Z_{\ge 0}^{H \times W}$.

The 8-bit intensity image sent to the browser is normalized either locally (`normalize_density=True`, dividing by the local peak $\max(G)$ of the active subset) or globally (`normalize_density=False`, dividing by the pre-computed global peak of the full dataset) and clipped to $[0, 255]$.

### 5.2 Shared Density Scoring

Both representative-line algorithms begin by scoring every active curve $c_i$ by its mean pixel density along $G$:

```math
\rho_i = \frac{1}{|P_i|} \sum_{(x, y) \in P_i} G[y, x]
```

where $P_i$ is the multiset of rasterized pixels traversed by curve $c_i$. Curves are sorted in descending order of $\rho_i$ in $O(N_{\text{active}} \log N_{\text{active}})$ time.

### 5.3 Method 1: Greedy Density + Slope Heuristic (`rep_method="heuristic"`)

Adapting Section 4.4 of Zhao et al. (2021), the greedy heuristic selects the highest-density curve $r_1$ first, then scans remaining candidates in descending order of $\rho_i$, accepting candidate $c$ if its mean absolute segment-slope difference from every already-accepted representative $r \in \mathcal{R}$ meets the diversity threshold $\lambda$:

```math
\forall r \in \mathcal{R}: \qquad \frac{1}{M - 1} \sum_{s=1}^{M-1} \left| m_{c,s} - m_{r,s} \right| \ge \lambda
```

**Limitations motivating an alternative:**

1. **Intra-bundle jitter starvation:** On noisy data (e.g., random walks or sensor noise), step-to-step slope jitter is large even among curves following the exact same macro trend. Consequently, two curves from the single largest bundle easily exceed $\lambda$, causing the greedy loop to fill all $k$ slots from one dominant bundle while ignoring distinct secondary bundles.
2. **Parallel-bundle blindness:** Two smooth, vertically offset bundles (e.g., $v(t) = 10$ vs. $v(t) = 50$) share identical slopes ($m_{c,s} \approx m_{r,s}$), yielding a slope difference near zero and causing the heuristic to discard the second bundle entirely.
3. **Greedy lock-in:** Fixing $r_1$ unconditionally can bias the remaining slots around a single high-density outlier.

### 5.4 Method 2: Density-Weighted Curve Mean-Shift (`rep_method="meanshift"`)

Section 7 of the KD-Box paper proposed extending density-based Mean-Shift clustering to curves as future work. Direct pairwise curve clustering over $N$ series costs $O(N^2 M)$, which breaks interactive latency for large datasets. `kdbox` implements a **Candidate-Pool Density-Weighted Curve Mean-Shift with Medoid Snapping** inside Numba `@njit` whose clustering stage runs in bounded time (typically a few milliseconds) independent of $N$:

**1. Density-Stratified Candidate Pool.** To retain secondary bundles while bounding clustering cost, the algorithm draws a bounded candidate pool of size $K \le N_{\text{active}}$ evenly stratified across the density-ranked active series (excluding only the sparsest extreme tail). Each candidate $c_j$ ($j = 1, \dots, K$) is embedded into normalized curve space $[0, 1]^{M-1}$ using segment midpoints, paired with a strictly positive density weight $w_j \propto \rho_j$:

```math
c_{j,s} = \frac{\frac{1}{2}\left(v_{j,s}^{\text{start}} + v_{j,s}^{\text{end}}\right) - v_{\min}}{v_{\max} - v_{\min}}
```

**2. Farthest-Point Seeding.** Selects a bounded set of $M_{\text{seeds}} \le K$ initial seeds starting from the highest-density candidate ($s_1 = 1$), iteratively choosing the next candidate that maximizes minimum mean $L_1$ distance to existing seeds. This ensures sparse secondary trajectory bundles receive seeds rather than being drowned out by the dominant mode.

**3. Density-Weighted Mean-Shift Iterations.** The UI `diversity` parameter ($\lambda \ge 0$) monotonically controls both the Gaussian kernel bandwidth $h(\lambda)$ (clamped to a well-conditioned range in normalized value space) and the mode-merging radius $\delta_{\text{merge}}(\lambda)$. Each seed $\mu_m^{(0)} = c_{s_m}$ iteratively shifts toward its density-weighted Gaussian mean until convergence (or an iteration cap):

```math
\mu_m^{(t+1)} = \frac{\sum_{j=1}^{K} w_j \exp\left(-\dfrac{\|\mu_m^{(t)} - c_j\|_2^2}{2 (M - 1) h(\lambda)^2}\right) c_j}{\sum_{j=1}^{K} w_j \exp\left(-\dfrac{\|\mu_m^{(t)} - c_j\|_2^2}{2 (M - 1) h(\lambda)^2}\right)}
```

The denominator $W_m$ at convergence records each mode's total density-weighted kernel mass.

**4. Mode Deduplication & Medoid Snapping.** Converged modes are sorted descending by mass $W_m$. A mode $\mu_m$ is accepted if its mean $L_1$ distance to all previously accepted modes is at least $\delta_{\text{merge}}(\lambda)$. Rather than rendering a synthetic smoothed centroid that may not exist in the dataset, each accepted mode snaps to its closest unused real candidate curve (medoid):

```math
j^* = \arg\min_{j \notin \text{used}} \frac{1}{M - 1} \sum_{s=1}^{M-1} \left| c_{j,s} - \mu_{m,s} \right|
```

### 5.5 Heuristic vs. Curve Mean-Shift Comparison

| Criterion | Greedy Heuristic (`"heuristic"`) | Curve Mean-Shift (`"meanshift"`) |
| :--- | :--- | :--- |
| **Similarity Space** | Raw unnormalized segment slopes ($L_1$ slope diff) | Normalized curve positions in $[0, 1]^{M-1}$ (Gaussian $L_2^2$ kernel + $L_1$ merge) |
| **Noise Sensitivity** | High --- step jitter inflates intra-bundle slope diffs | Low --- integrates over full trajectory profile |
| **Parallel / Vertically Offset Bundles** | Poor --- identical slopes get rejected | Excellent --- cleanly separates distinct vertical levels |
| **Parameter Scale (`diversity`)** | Data-scale dependent (units of $\Delta v / \Delta t$) | Scale-invariant across all datasets |
| **Computational Cost** | $O(N_{\text{active}} \log N_{\text{active}})$ sort + $O(k N_{\text{active}} M)$ worst-case scan | $O(N_{\text{active}} \log N_{\text{active}})$ sort + bounded $O(K M_{\text{seeds}} M)$ clustering |
| **Best Used When** | Comparing subtle derivative/curvature differences on clean, aligned curves | Exploring noisy telemetry, multi-modal clusters, or parallel regimes |

---

## 6. Set-Theoretic Masking & Multivariate Coordination

Let $\mathcal{U} = \lbrace 0, 1, \dots, N-1 \rbrace$ be the universe of entity indices. For each widget $w$:

**1. Categorical Attribute Mask ($\mathcal{A}$).** Given active selections $F_a \subseteq \mathrm{dom}(a)$ for attribute $a$:

```math
\mathcal{A} = \bigcap_{a:\, F_a \neq \emptyset} \left\{ i \in \mathcal{U} \;\middle|\; \text{attr}_a[i] \in F_a \right\}
```

with $\mathcal{A} = \mathcal{U}$ when no attribute filters are active. This applies union (`OR`) within each attribute and intersection (`AND`) across distinct attributes. In `MultivariateKDBox`, $\mathcal{A}$ is synchronized identically across all child widgets.

**2. Local Spatial Query Sets ($\mathcal Q_w$).** Each drawn shape $q$ produces a line-index set $\Omega_q \subseteq \mathcal{U}$, along with derived sets $\Omega_{\cup} = \bigcup_q \Omega_q$ and $\Omega_{\cap} = \bigcap_q \Omega_q$.

**3. Cross-Widget External Mask ($\mathcal E_w$).** In `MultivariateKDBox`, for each target widget $w$, let $\mathcal S_{-w}$ be the set of sibling widgets $u \neq w$ currently exploring a local spatial filter. Then:

```math
\mathcal{E}_w = \bigcap_{u \in \mathcal{S}_{-w}} \left( \Omega_u^{\text{local}} \cap \mathcal{A} \right)
```

with $\mathcal E_w = \mathcal{U}$ when $\mathcal S_{-w} = \emptyset$.

**4. Effective Displayed Set ($\mathcal D_w$).** Determined by `explore_mode`:

* `"global"` $\implies \mathcal{U}$ (true unfiltered baseline, ignoring all masks).
* `"attribute"` $\implies \mathcal{A}$.
* `"coordinated"` $\implies \mathcal E_w \cap \mathcal{A}$.
* Local query / `"union"` / `"intersection"` $\implies \Omega_w^{\text{local}} \cap \mathcal{A} \cap \mathcal E_w$.

Top-level multivariate exports (`MultivariateKDBox.get_selected_indices()`) return $\bigcap_w \mathcal D_w$, giving the exact subset of entities satisfying every active spatial and categorical constraint across all views.

---

## 7. Preprocessing, Numerical Precision & Stability

Because the Numba engine executes exclusively on contiguous 32-bit arrays (`float32` / `int32`), three safeguards prevent precision loss and numerical degeneracy before data enters the KD-tree:

* **`float64` Timestamp Offsetting & Alignment:** Raw Unix epoch timestamps ($\approx 1.7 \times 10^9\text{ s}$) lose sub-minute resolution in IEEE 754 `float32` (24-bit significand). Both `from_dataframe` and `align_time_series` convert datetimes to relative `float64` offsets from the global minimum timestamp and perform alignment (`start`, `end`, `center`, `normalize`) and resampling in `float64` before casting the final uniform matrix to contiguous `float32`.
* **Synchronized Pre-Resampling Filtering:** Non-finite entries (`NaN`/`Inf`), value bounds (`clip`, `drop_points`, `drop_series`), duration bounds (`duration_range`, `max_duration_quantile`), and aligned time windows (`slice`, `drop_points`, `drop_series`) are evaluated synchronously across all variables in `from_dataframe`, guaranteeing identical row-index correspondence across `time_data`, `value_data`, `ids`, and `attributes`.
* **Input Validation & Zero-Variance Padding:** At construction, `KDBoxWidget` validates 2D shape parity, minimum dimensions (`n_lines >= 1`, `n_steps >= 2`), and finiteness before invoking Numba routines. When a constant-value variable has zero span ($v_{\min} = v_{\max}$), its bounds receive symmetric non-zero padding so pixel-to-data scaling remains well-defined.
