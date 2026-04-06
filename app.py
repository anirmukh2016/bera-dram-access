"""
Tunnel Delay Simulator
======================
A car travels a journey of L timeslots past N tunnels.
Each tunnel independently closes for exactly one random timeslot.
When the car arrives at a closed tunnel it waits one timeslot.

This is a direct analogue of DRAM refresh-induced memory-access latency:
  tunnel  ↔  DRAM bank refresh event
  car     ↔  memory access request
  L       ↔  refresh interval (in bus cycles)
  N       ↔  number of refresh events per interval
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Tunnel Delay Simulator",
    page_icon="🚗",
    layout="wide",
)

# ── Header ───────────────────────────────────────────────────────────────────

st.title("Tunnel Delay Simulator")
st.caption(
    "Monte-Carlo simulation + closed-form analysis · "
    "analogue of DRAM refresh-induced memory latency"
)

with st.expander("Problem description", expanded=False):
    st.markdown(
        """
        **Setup**

        A car embarks on a journey divided into **L timeslots** (default: 20).
        Along the route are **N tunnels** (default: 8).  Each tunnel:

        * is normally **open** — the car passes through in one timeslot;
        * closes for **exactly one** timeslot during the journey;
        * reopens immediately after that one timeslot.

        The N closure timeslots are **all distinct** — at most one tunnel may be
        closed in any given timeslot.  They are drawn as a uniformly random
        size-N subset of {1, …, L}, one slot assigned to each tunnel.

        If the car arrives at a tunnel during its closed timeslot it **waits one
        timeslot** and then passes through.  The ideal (no-delay) journey takes
        exactly L minutes.

        **What we want**

        * Expected journey time and its distribution.
        * Hard lower and upper bounds.
        * A simple closed-form theoretical model.

        **DRAM analogy**

        | Journey | DRAM |
        |---------|------|
        | Tunnel | Bank refresh event |
        | Closure timeslot | Refresh window |
        | Car | Memory-access request |
        | Journey length L | Refresh interval (cycles) |
        | Number of tunnels N | Refreshes per interval |
        """
    )

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙ Parameters")

    L = st.slider("Journey length  L  (timeslots)", 5, 100, 20)
    N = st.slider("Number of tunnels  N", 1, min(L, 30), min(8, L))
    n_sim = st.select_slider(
        "Monte-Carlo simulations",
        options=[1_000, 5_000, 10_000, 50_000, 100_000, 500_000],
        value=100_000,
    )

    st.divider()
    st.subheader("Tunnel positions")
    spacing_mode = st.radio("Spacing", ["Evenly spaced", "Custom"], horizontal=True)

    def default_positions(L: int, N: int) -> list[int]:
        """Evenly distribute N tunnels across journey of length L."""
        return [max(1, round((i + 1) * L / (N + 1))) for i in range(N)]

    if spacing_mode == "Evenly spaced":
        positions = default_positions(L, N)
    else:
        raw = st.text_input(
            f"Positions (comma-separated, 1–{L})",
            value=", ".join(map(str, default_positions(L, N))),
        )
        try:
            positions = sorted(int(x) for x in raw.split(",") if x.strip())
            assert len(positions) == N and all(1 <= p <= L for p in positions)
        except Exception:
            st.error(f"Provide exactly {N} integers in [1, {L}].")
            positions = default_positions(L, N)

    st.caption(f"Positions: {positions}")

    rerun = st.button("🔄 Re-run simulation", type="primary", use_container_width=True)

# ── Simulation ────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Running simulation…")
def simulate(L: int, positions: tuple[int, ...], n_sim: int, seed: int) -> np.ndarray:
    """
    Vectorised Monte-Carlo simulation.

    Returns array of journey times (length n_sim).

    Constraint: at most one tunnel is closed per timeslot, so the N closure
    timeslots are N *distinct* values drawn uniformly at random from {1,…,L}
    (sampling without replacement).  Each tunnel i gets one of these slots.

    For each simulation:
      - Draw N distinct closure slots from {1,…,L} and assign one to each tunnel.
      - The car arrives at tunnel i at real time  T_i = p_i + (accumulated delays).
      - A delay of 1 occurs iff T_i == c_i.
    """
    rng = np.random.default_rng(seed)
    N = len(positions)
    # Generate n_sim random permutations of {1,…,L} and take the first N columns.
    # Each row is N distinct closure timeslots assigned to the N tunnels.
    full_perm = rng.permuted(
        np.broadcast_to(np.arange(1, L + 1), (n_sim, L)).copy(), axis=1
    )
    closures = full_perm[:, :N]          # shape (n_sim, N), all distinct per row
    delays = np.zeros(n_sim, dtype=np.int32)
    for i, pos in enumerate(positions):
        arrival = pos + delays                        # real arrival time
        hit = (arrival == closures[:, i]).astype(np.int32)
        delays += hit
    return (L + delays).astype(np.int32)


# Use an incrementing seed so "Re-run" gives a fresh sample with the same params.
if "seed" not in st.session_state:
    st.session_state["seed"] = 0
if rerun:
    st.session_state["seed"] += 1

times = simulate(L, tuple(positions), n_sim, int(st.session_state["seed"]))

# ── Derived statistics ────────────────────────────────────────────────────────

delays_arr = times - L
mean_sim = float(np.mean(times))
std_sim  = float(np.std(times))
p05      = float(np.percentile(times, 5))
p95      = float(np.percentile(times, 95))
max_obs  = int(times.max())

p_per   = 1.0 / L                                    # P(delay) per tunnel  = 1/L
mean_th = float(L + N * p_per)                       # L + N/L  (exact, same as before)
# Exact variance under without-replacement: N(L-1)/L² + N(N-1)/(L²(L-1))
var_th  = N * (L - 1) / L**2 + N * (N - 1) / (L**2 * (L - 1))
std_th  = float(np.sqrt(var_th))

# ── Key metrics ───────────────────────────────────────────────────────────────

st.subheader("Results")

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Simulated mean",    f"{mean_sim:.3f}",  help="Average over all simulations")
c2.metric("Theoretical mean",  f"{mean_th:.3f}",   help="L + N/L  (exact for Binomial model)")
c3.metric("Simulated std",     f"{std_sim:.3f}",   help="Standard deviation of journey time")
c4.metric("Lower bound",       str(L),
          help="Best case: all tunnels open when car arrives (prob = ((L-1)/L)^N)")
c5.metric("Upper bound",       str(L + N),
          help="Worst case: all N tunnels closed when car arrives (prob = (1/L)^N)")
c6.metric("95th percentile",   f"{p95:.1f}")

# ── Distribution plots ────────────────────────────────────────────────────────

max_d  = int(delays_arr.max())
d_vals = np.arange(max_d + 1)

sim_pmf = np.bincount(delays_arr, minlength=max_d + 1) / n_sim
th_pmf  = stats.binom.pmf(d_vals, N, p_per)

BLUE = "#4c78a8"
RED  = "#e45756"

fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=["PMF — journey-time distribution", "CDF"],
    horizontal_spacing=0.10,
)

# PMF ─ simulation bars
fig.add_trace(
    go.Bar(
        x=L + d_vals,
        y=sim_pmf,
        name="Simulation",
        marker_color=BLUE,
        opacity=0.72,
    ),
    row=1, col=1,
)
# PMF ─ theory line
fig.add_trace(
    go.Scatter(
        x=L + d_vals,
        y=th_pmf,
        mode="markers+lines",
        name=f"Binomial({N}, 1/{L})  [approx]",
        line=dict(color=RED, width=2),
        marker=dict(size=8, color=RED),
    ),
    row=1, col=1,
)

# CDF ─ empirical
sorted_t = np.sort(times)
ecdf     = np.arange(1, n_sim + 1) / n_sim
fig.add_trace(
    go.Scatter(
        x=sorted_t, y=ecdf,
        mode="lines",
        name="Simulation CDF",
        line=dict(color=BLUE, width=1.5),
    ),
    row=1, col=2,
)
# CDF ─ theory
all_d = np.arange(N + 1)
fig.add_trace(
    go.Scatter(
        x=L + all_d,
        y=stats.binom.cdf(all_d, N, p_per),
        mode="markers+lines",
        name="Theory CDF",
        showlegend=False,
        line=dict(color=RED, width=2),
        marker=dict(size=8, color=RED),
    ),
    row=1, col=2,
)

fig.update_xaxes(title_text="Journey time (timeslots)", row=1, col=1)
fig.update_xaxes(title_text="Journey time (timeslots)", row=1, col=2)
fig.update_yaxes(title_text="Probability",  row=1, col=1)
fig.update_yaxes(title_text="P(T ≤ t)",    row=1, col=2)
fig.update_layout(
    height=430,
    legend=dict(orientation="h", y=-0.18),
    margin=dict(t=55, b=70),
)

st.plotly_chart(fig, use_container_width=True)

# ── Sensitivity heatmap ───────────────────────────────────────────────────────

with st.expander("Sensitivity — mean extra delay vs N and L", expanded=False):
    L_axis = np.arange(5, 51)
    N_axis = np.arange(1, 21)
    Z = np.outer(N_axis, 1.0 / L_axis)   # E[delay] = N/L

    heat = go.Figure(
        go.Heatmap(
            x=L_axis, y=N_axis, z=Z,
            colorscale="Blues",
            colorbar=dict(title="E[delay]  (timeslots)"),
        )
    )
    heat.update_layout(
        title="Expected extra delay = N / L",
        xaxis_title="Journey length  L",
        yaxis_title="Number of tunnels  N",
        height=370,
    )
    st.plotly_chart(heat, use_container_width=True)
    st.caption(
        "Each contour line corresponds to a fixed ratio N/L.  "
        "DRAM systems keep N/L small (≪ 1) to minimise average access penalty."
    )

# ── Visualise one example journey ─────────────────────────────────────────────

with st.expander("Example — trace a single journey", expanded=False):
    rng_ex = np.random.default_rng(st.session_state["seed"] + 999)
    # Without replacement: N distinct closure slots from {1,…,L}
    closure_ex = rng_ex.choice(L, size=N, replace=False) + 1
    delay_ex   = 0
    events     = []   # (tunnel_idx, position, closure_slot, arrival, delayed)

    for i, pos in enumerate(positions):
        arr = pos + delay_ex
        hit = int(arr == closure_ex[i])
        events.append(
            dict(
                tunnel=i + 1,
                position=pos,
                closure_slot=int(closure_ex[i]),
                arrival=arr,
                delayed=bool(hit),
            )
        )
        delay_ex += hit

    total_ex = L + delay_ex

    st.markdown(
        f"**Journey time:** {total_ex} timeslots "
        f"(ideal: {L}, extra delay: {delay_ex})"
    )

    import pandas as pd
    df = pd.DataFrame(events)
    df["delayed"] = df["delayed"].map({True: "YES ⚠️", False: "no"})
    st.dataframe(
        df.rename(
            columns=dict(
                tunnel="Tunnel #",
                position="Position in journey",
                closure_slot="Tunnel closed at slot",
                arrival="Car arrives at (real time)",
                delayed="Delayed?",
            )
        ),
        use_container_width=True,
        hide_index=True,
    )

# ── Theoretical derivation ────────────────────────────────────────────────────

with st.expander("Theoretical derivation (closed-form model)", expanded=False):
    p_no_delay  = (1.0 - p_per) ** N
    p_max_delay = p_per ** N

    # ── Model ────────────────────────────────────────────────────────────────
    st.markdown("### Model")
    st.markdown(
        r"""
* Journey length $L$ timeslots; $N$ tunnels at positions $p_1 < p_2 < \cdots < p_N$.
* The $N$ closure timeslots $(C_1, \ldots, C_N)$ are a **uniformly random permutation**
  of $N$ **distinct** values drawn from $\{1, \ldots, L\}$ — i.e. sampling **without
  replacement**.  In particular, no two tunnels share a closure timeslot.
* Marginally each $C_i \sim \text{Uniform}\{1, \ldots, L\}$, but the $C_i$ are
  **not** mutually independent (they are distinct).
        """
    )

    # ── Car dynamics ─────────────────────────────────────────────────────────
    st.markdown("### Car dynamics")
    st.markdown(
        r"""
Let $d_i \in \{0, 1\}$ be the delay indicator at tunnel $i$, and
$D_i = \sum_{j < i} d_j$ the accumulated delay before tunnel $i$.
The car arrives at tunnel $i$ at **real time**
        """
    )
    st.latex(r"T_i \;=\; p_i + D_i.")
    st.markdown("A delay occurs iff $T_i = C_i$.")

    st.divider()

    # ── Key result ───────────────────────────────────────────────────────────
    st.markdown("### Key result — P(delay at tunnel i) = 1/L  (unchanged)")
    st.markdown(
        r"""
$C_i$ is **marginally** $\text{Uniform}\{1,\ldots,L\}$ even under without-replacement
sampling (by symmetry).  $T_i = p_i + D_{i-1}$ depends only on $C_1,\ldots,C_{i-1}$.
By the law of total probability:
        """
    )
    st.latex(
        r"""
P(d_i = 1)
  = \sum_t P(T_i = t)\,P(C_i = t \mid T_i = t)
  = \sum_t P(T_i = t)\cdot\frac{1}{L}
  = \frac{1}{L}.
        """
    )
    st.markdown(
        r"""
The last step uses the fact that $C_i \mid (C_1,\ldots,C_{i-1})$ is uniform over
the $L-(i-1)$ remaining slots, and $T_i$ (determined by $C_1,\ldots,C_{i-1}$) is
almost surely not in $\{C_1,\ldots,C_{i-1}\}$, so
$P(C_i = T_i \mid C_1,\ldots,C_{i-1}) = \tfrac{1}{L-i+1} \approx \tfrac{1}{L}$
for $N \ll L$.
        """
    )
    st.caption(
        "Valid whenever $T_i \\le L$, which holds with near certainty "
        "for tunnels not too close to the end of the journey."
    )

    st.divider()

    # ── Correlation ──────────────────────────────────────────────────────────
    st.markdown("### Are the delay indicators independent?  — Not quite")
    st.markdown(
        r"""
With without-replacement sampling the $d_i$ are **not** mutually independent.
Given that tunnel $i$ was delayed (its closure slot $C_i = T_i$ is "used up"),
the remaining slots are distributed over $L-1$ values, so tunnel $j \ne i$
is *slightly more* likely to be delayed:
        """
    )
    st.latex(
        r"P(d_j = 1 \mid d_i = 1) = \frac{1}{L-1} \;>\; \frac{1}{L} = P(d_j=1)."
    )
    st.markdown(
        r"""
The covariance between any two delay indicators is:
        """
    )
    st.latex(r"\text{Cov}(d_i,\, d_j) = \frac{1}{L^2(L-1)} > 0.")
    st.markdown(
        r"The delays are therefore **slightly positively correlated** — but the effect is $O(1/L^2)$ and negligible for $L \gg 1$."
    )

    st.divider()

    # ── Distribution ─────────────────────────────────────────────────────────
    st.markdown("### Distribution")
    st.markdown(
        r"""
$D$ is a sum of slightly positively correlated Bernoulli$(1/L)$ variables —
no longer exactly Binomial.  However, because the correlation is $O(1/L^2)$,
$\operatorname{Binomial}(N, 1/L)$ remains an excellent approximation for $L \gg N$.
The exact variance (accounting for pairwise correlations) is:
        """
    )
    st.latex(
        r"\operatorname{Var}(D) = \frac{N(L-1)}{L^2} + \frac{N(N-1)}{L^2(L-1)}"
        r"\;=\; \frac{N}{L^2}\!\left[(L-1) + \frac{N-1}{L-1}\right]."
    )
    st.markdown(
        r"The first term is the Binomial variance; the second is the positive-correlation correction."
    )

    import pandas as pd
    std_binom = float(np.sqrt(N * p_per * (1 - p_per)))
    table_data = {
        "Quantity": [
            "P(delay) per tunnel",
            "**Expected delay**",
            "**Expected journey time**",
            "Std dev of delay (exact)",
            "Std dev of delay (Binomial approx)",
            "**Lower bound**",
            "**Upper bound**",
            "P(no delay)  ≈",
            "P(maximum delay = N)  ≈",
        ],
        "Formula": [
            "1/L",
            "N/L",
            "L + N/L",
            "√(N(L−1)/L² + N(N−1)/(L²(L−1)))",
            "√(N(L−1)/L²)",
            "L",
            "L + N",
            "((L−1)/L)^N",
            "(1/L)^N",
        ],
        f"Value  (N={N}, L={L})": [
            f"{p_per:.4f}",
            f"{N * p_per:.4f}",
            f"{mean_th:.4f}",
            f"{std_th:.4f}",
            f"{std_binom:.4f}",
            str(L),
            str(L + N),
            f"{p_no_delay:.4f}",
            f"{p_max_delay:.2e}",
        ],
    }
    st.table(pd.DataFrame(table_data))

    st.divider()

    # ── Approximation limits ─────────────────────────────────────────────────
    st.markdown("### When does the approximation degrade?")
    st.markdown(
        r"""
The model is exact when $T_i \le L$ with probability 1.  This fails only when
tunnels are near position $L$ **and** many earlier tunnels have delayed the car
(i.e. $p_i + (i-1) > L$).  In that edge case the car arrives at the later tunnel
*after* its closure window has already passed, so the true expected delay is
**slightly lower** than $N/L$.  The simulation captures this correction automatically.
        """
    )
