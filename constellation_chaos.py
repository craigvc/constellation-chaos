"""
constellation_chaos.py
======================

A diagnostic for orbital regularity vs chaos based on the principal-component
pair structure of relative-position constellations.

Origin: developed empirically by Craig + Claude, validated against
        Sun-Jupiter-Saturn, Sun-Earth-Moon, Sun-Neptune-Pluto, Sun-Jupiter-Trojan,
        Jupiter+Galilean moons (4:2:1 Laplace resonance), TRAPPIST-1 (7-planet chain),
        a Hill-unstable 2-Jupiter scatter, Kirkwood gap asteroids, Pythagorean chaos.

Related literature: Marchetti 2024 (PCA on FPUT lattice), Ginolfi et al 2026
(entropy on N-body trajectories), Broomhead & King 1986 (SVD of time-delay
embeddings — foundational). The multi-mode + per-pair pair-gap framing here
appears to be a distinct extension.

Core idea
---------
Given the trajectories of N bodies over time:
  1. Build the relative position vectors for all N*(N-1)/2 pairs.
  2. Stack into a state vector at each timestep (position + velocity).
  3. PCA on the trajectory of these state vectors.
  4. For regular orbital motion, principal components come in nearly-degenerate
     PAIRS (cos and sin of each orbital mode). The pair-gap ratio
     `(σ_2k - σ_2k+1) / σ_2k` is a sensitive chaos indicator.

The multimode_analyse() function adds richer per-pair and per-mode statistics.

Empirically-calibrated thresholds (median per-pair gap0):
  < 0.5%   → fully ordered orbital regime
  1 - 10%  → transitional / partially unstable
  > 50%    → uniformly chaotic

CAVEAT: extreme mass-asymmetric pairs (>1000:1 ratio) have poor signal-to-noise
because the heavier body barely moves. Their pair gaps can be artificially large
and reflect numerical noise more than dynamics. Use median (not mean) or filter
extreme-asymmetry pairs.

Public API
----------
  analyse(positions, times)              → ConstellationResult (single SVD)
  multimode_analyse(positions, times, masses=None) → MultimodeResult
  chaos_index(positions, times)          → float in [0, 1)
  hierarchical_depth(positions, times)   → int
  pair_gap_spectrum(positions, times)    → list[float]

Inputs:
  positions: (T, N, 3) array — N bodies, T timesteps, xyz coords
  times:     (T,)       array — strictly increasing
  masses:    (N,)       array, optional — for mass-aware filtering

All inputs are unit-agnostic. Pair gaps are dimensionless ratios.
"""

from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class ConstellationResult:
    """Full output of constellation analysis."""
    singular_values: np.ndarray              # length min(T, state_dim)
    variance_explained: np.ndarray           # σ²/Σσ², same length
    cumulative_variance: np.ndarray          # cumsum of variance_explained
    pair_gaps: List[float]                   # (σ_2k - σ_2k+1)/σ_2k for k = 0,1,2,...
    participation_ratio: float               # (Σσ²)² / Σσ⁴ — fine-grained eff dim
    eff_dim_90: int                          # # PCs to explain 90% variance
    eff_dim_95: int                          # # PCs to explain 95% variance
    eff_dim_99: int                          # # PCs to explain 99% variance
    n_pairs: int                             # N*(N-1)/2 interaction pairs
    n_bodies: int
    state_dim: int                           # full dimensionality of the state vector
    chaos_index: float                       # = pair_gaps[0], summary scalar

    def summary(self) -> str:
        lines = [
            f"Constellation Analysis Summary",
            f"  Bodies: {self.n_bodies}, pairs: {self.n_pairs}, state dim: {self.state_dim}",
            f"  Effective dim:  90%→{self.eff_dim_90}  95%→{self.eff_dim_95}  99%→{self.eff_dim_99}",
            f"  Participation ratio: {self.participation_ratio:.3f}",
            f"  Pair gaps (top 6):   " + ",  ".join(f"{g*100:5.2f}%" for g in self.pair_gaps[:6]),
            f"  Chaos index (pair0): {self.chaos_index*100:.3f}%",
        ]
        return "\n".join(lines)


def _validate(positions: np.ndarray, times: np.ndarray):
    positions = np.asarray(positions, dtype=float)
    times = np.asarray(times, dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError(f"positions must have shape (T, N, 3), got {positions.shape}")
    if times.ndim != 1 or times.shape[0] != positions.shape[0]:
        raise ValueError(f"times must be 1D with length T={positions.shape[0]}, got {times.shape}")
    if positions.shape[0] < 10:
        raise ValueError("Need at least 10 timesteps")
    if positions.shape[1] < 2:
        raise ValueError("Need at least 2 bodies")
    dt = np.diff(times)
    if not np.all(dt > 0):
        raise ValueError("times must be strictly increasing")
    if np.std(dt) / np.mean(dt) > 0.01:
        # Uneven sampling — central differences below assume uniform dt
        # Could resample, but warn for now
        import warnings
        warnings.warn("Times are not uniformly spaced; velocity estimation may be inaccurate.")
    return positions, times


def _build_state(positions: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Build the (T, 6P) state vector: P pair positions + P pair velocities."""
    T, N, _ = positions.shape
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    P = len(pairs)
    rel_pos = np.zeros((T, P, 3))
    for k, (i, j) in enumerate(pairs):
        rel_pos[:, k, :] = positions[:, j, :] - positions[:, i, :]
    # Central-difference velocities (assumes uniform sampling)
    dt = times[1] - times[0]
    rel_vel = np.zeros_like(rel_pos)
    rel_vel[1:-1] = (rel_pos[2:] - rel_pos[:-2]) / (2 * dt)
    rel_vel[0] = (rel_pos[1] - rel_pos[0]) / dt
    rel_vel[-1] = (rel_pos[-1] - rel_pos[-2]) / dt
    return np.concatenate([rel_pos.reshape(T, -1), rel_vel.reshape(T, -1)], axis=1)


def analyse(positions: np.ndarray, times: np.ndarray) -> ConstellationResult:
    """
    Run the full constellation analysis on trajectory data.

    Parameters
    ----------
    positions : array of shape (T, N, 3)
        Cartesian positions of N bodies at T timesteps. Units arbitrary but consistent.
    times : array of shape (T,)
        Timestamps, strictly increasing. Should be roughly uniform.

    Returns
    -------
    ConstellationResult
        Contains singular value spectrum, pair gaps, effective dimensions,
        and the headline chaos index.
    """
    positions, times = _validate(positions, times)
    T, N, _ = positions.shape

    state = _build_state(positions, times)
    state_c = state - state.mean(axis=0)
    _, S, _ = np.linalg.svd(state_c, full_matrices=False)

    var = S ** 2 / (S ** 2).sum()
    cum = np.cumsum(var)
    pr = float((var.sum()) ** 2 / (var ** 2).sum())

    pair_gaps = []
    for k in range(len(S) // 2):
        s1, s2 = S[2 * k], S[2 * k + 1]
        gap = float(abs(s1 - s2) / s1) if s1 > 1e-12 else 0.0
        pair_gaps.append(gap)

    return ConstellationResult(
        singular_values=S,
        variance_explained=var,
        cumulative_variance=cum,
        pair_gaps=pair_gaps,
        participation_ratio=pr,
        eff_dim_90=int(np.searchsorted(cum, 0.90) + 1),
        eff_dim_95=int(np.searchsorted(cum, 0.95) + 1),
        eff_dim_99=int(np.searchsorted(cum, 0.99) + 1),
        n_pairs=N * (N - 1) // 2,
        n_bodies=N,
        state_dim=state.shape[1],
        chaos_index=pair_gaps[0] if pair_gaps else 0.0,
    )


def chaos_index(positions: np.ndarray, times: np.ndarray) -> float:
    """
    Single-number chaos diagnostic: the gap between the first two singular values.

    Returns
    -------
    float in [0, 1)
        ≈ 0    : highly regular orbital motion (tight cos/sin pair in PC1, PC2)
        ~ 0.2  : mild perturbation, identifiable orbital structure
        > 0.5  : significant breaking of orbital pair structure
        ~ 1.0  : chaos / escape / single dominant mode

    Note
    ----
    For systems where one body's mass dominates (test particle around planet),
    pair01 reflects the dominant body and may miss the test particle's chaos.
    Use `pair_gap_spectrum()` and inspect higher pair gaps too.
    """
    return analyse(positions, times).chaos_index


def hierarchical_depth(positions: np.ndarray, times: np.ndarray,
                       gap_threshold: float = 0.05) -> int:
    """
    Estimate the number of nested orbital scales (hierarchical levels).

    Counts how many *consecutive* pair gaps are below `gap_threshold`,
    starting from pair0. Each tight pair corresponds to one orbital scale.

    Examples (validated):
        Sun-Earth-Moon  → 2  (Earth-Sun orbit, Moon-Earth orbit)
        Sun-Jup-Sat     → 4  (Saturn orbit, Jupiter orbit, two coupling modes)

    Parameters
    ----------
    gap_threshold : float
        Pair gap below this value counts as "tight" (default 5%).
    """
    res = analyse(positions, times)
    depth = 0
    for g in res.pair_gaps:
        if g < gap_threshold:
            depth += 1
        else:
            break
    return depth


def pair_gap_spectrum(positions: np.ndarray, times: np.ndarray) -> List[float]:
    """Convenience: return only the pair gap list."""
    return analyse(positions, times).pair_gaps


# ---------------------------------------------------------------------------
# Multimode analysis (mode-wise SVD + per-pair statistics)
# ---------------------------------------------------------------------------

@dataclass
class MultimodeResult:
    """Output of multi-mode tensor decomposition analysis."""
    # Mode-0 (time): global trajectory PCA
    mode0_singular_values: np.ndarray
    mode0_pair_gaps: List[float]
    mode0_participation_ratio: float
    # Mode-1 (pair index)
    mode1_singular_values: np.ndarray
    mode1_participation_ratio: float
    # Mode-2 (spatial pos+vel components)
    mode2_singular_values: np.ndarray
    mode2_participation_ratio: float
    # Per-pair statistics
    per_pair_gap0: np.ndarray           # shape (n_pairs,)
    per_pair_dominant: np.ndarray       # shape (n_pairs,) — σ₀ of each pair
    pairs: List[tuple]                  # list of (i, j) body index tuples
    # Summary statistics
    median_pair_gap0: float
    max_pair_gap0: float
    pair_gap_heterogeneity: float       # std/mean — fragile; prefer median
    n_pairs: int
    n_bodies: int
    # Optional mass-aware filtering
    mass_filtered: bool                 # True if extreme-asymmetric pairs were excluded
    median_filtered: float              # median after mass-asymmetry filter (if applied)

    def summary(self) -> str:
        lines = [
            f"Multimode Constellation Analysis",
            f"  Bodies: {self.n_bodies}, pairs: {self.n_pairs}",
            f"  Mode-0 (time):    PR={self.mode0_participation_ratio:.3f}  "
            f"gap0={self.mode0_pair_gaps[0]*100 if self.mode0_pair_gaps else 0:.2f}%",
            f"  Mode-1 (pair):    PR={self.mode1_participation_ratio:.3f}",
            f"  Mode-2 (spatial): PR={self.mode2_participation_ratio:.3f}",
            f"  Per-pair gap0 stats:  median={self.median_pair_gap0*100:.4f}%  "
            f"max={self.max_pair_gap0*100:.4f}%",
            f"  Heterogeneity (std/mean): {self.pair_gap_heterogeneity*100:.2f}%  (fragile w/ outliers)",
        ]
        if self.mass_filtered:
            lines.append(f"  Median after mass-asymmetry filter: {self.median_filtered*100:.4f}%")
        # Classify
        med = self.median_filtered if self.mass_filtered else self.median_pair_gap0
        if med < 0.005:
            cls = "FULLY ORDERED (median < 0.5%)"
        elif med < 0.10:
            cls = "TRANSITIONAL / PARTIALLY UNSTABLE (median 1-10%)"
        else:
            cls = "CHAOTIC (median > 10%)"
        lines.append(f"  Regime classification: {cls}")
        return "\n".join(lines)


def _build_pair_tensor(positions: np.ndarray, times: np.ndarray):
    """Build (T, P, 6) pair tensor with positions and velocities."""
    T, N, _ = positions.shape
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    P = len(pairs)
    rel_pos = np.zeros((T, P, 3))
    for k, (i, j) in enumerate(pairs):
        rel_pos[:, k, :] = positions[:, j, :] - positions[:, i, :]
    dt = times[1] - times[0]
    rel_vel = np.zeros_like(rel_pos)
    rel_vel[1:-1] = (rel_pos[2:] - rel_pos[:-2]) / (2 * dt)
    rel_vel[0] = (rel_pos[1] - rel_pos[0]) / dt
    rel_vel[-1] = (rel_pos[-1] - rel_pos[-2]) / dt
    return np.concatenate([rel_pos, rel_vel], axis=2), pairs


def _mode_svd(tensor: np.ndarray, mode: int):
    """SVD of mode-`mode` unfolding of the tensor."""
    M = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
    Mc = M - M.mean(axis=1, keepdims=True)
    _, S, _ = np.linalg.svd(Mc, full_matrices=False)
    var = S ** 2 / (S ** 2).sum() if (S ** 2).sum() > 1e-12 else S
    pr = float((var.sum()) ** 2 / (var ** 2).sum())
    pair_gaps = []
    for k in range(len(S) // 2):
        s1, s2 = S[2 * k], S[2 * k + 1]
        if s1 > 1e-12:
            pair_gaps.append(float(abs(s1 - s2) / s1))
    return S, pr, pair_gaps


def multimode_analyse(positions: np.ndarray, times: np.ndarray,
                      masses: np.ndarray = None,
                      mass_ratio_threshold: float = 1000.0) -> MultimodeResult:
    """
    Multi-mode tensor decomposition of the relative-position trajectory tensor.

    Computes:
      - Three mode-wise SVDs (time, pair-index, spatial) giving 3 participation ratios
      - SVD per individual pair, giving per-pair pair_gap[0] for localised diagnostic
      - Summary statistics: median, max, heterogeneity

    Parameters
    ----------
    positions : (T, N, 3) array
    times : (T,) array
    masses : (N,) array, optional
        If provided, applies mass-aware filtering: pairs where the heavier body
        is more than `mass_ratio_threshold` times the lighter are excluded from
        the filtered median (because their SVDs have poor signal-to-noise).
    mass_ratio_threshold : float
        Mass ratio above which a pair is considered too asymmetric (default 1000).

    Returns
    -------
    MultimodeResult
    """
    positions, times = _validate(positions, times)
    pair_tensor, pairs = _build_pair_tensor(positions, times)
    T, P, _ = pair_tensor.shape

    # Mode-wise SVDs
    m0_S, m0_pr, m0_gaps = _mode_svd(pair_tensor, 0)
    m1_S, m1_pr, _ = _mode_svd(pair_tensor, 1)
    m2_S, m2_pr, _ = _mode_svd(pair_tensor, 2)

    # Per-pair statistics
    per_pair_gap0 = np.zeros(P)
    per_pair_dom = np.zeros(P)
    for k in range(P):
        traj = pair_tensor[:, k, :]
        tc = traj - traj.mean(axis=0)
        _, S, _ = np.linalg.svd(tc, full_matrices=False)
        per_pair_dom[k] = S[0]
        if S[0] > 1e-12:
            per_pair_gap0[k] = float(abs(S[0] - S[1]) / S[0])

    median_gap = float(np.median(per_pair_gap0))
    max_gap = float(per_pair_gap0.max())
    if per_pair_gap0.mean() > 0:
        heterogeneity = float(per_pair_gap0.std() / per_pair_gap0.mean())
    else:
        heterogeneity = 0.0

    # Mass-aware filtering
    mass_filtered = False
    median_filtered = median_gap
    if masses is not None:
        masses = np.asarray(masses)
        keep_mask = np.ones(P, dtype=bool)
        for k, (i, j) in enumerate(pairs):
            ratio = max(masses[i], masses[j]) / max(min(masses[i], masses[j]), 1e-30)
            if ratio > mass_ratio_threshold:
                keep_mask[k] = False
        if not keep_mask.all() and keep_mask.any():
            mass_filtered = True
            median_filtered = float(np.median(per_pair_gap0[keep_mask]))

    return MultimodeResult(
        mode0_singular_values=m0_S,
        mode0_pair_gaps=m0_gaps,
        mode0_participation_ratio=m0_pr,
        mode1_singular_values=m1_S,
        mode1_participation_ratio=m1_pr,
        mode2_singular_values=m2_S,
        mode2_participation_ratio=m2_pr,
        per_pair_gap0=per_pair_gap0,
        per_pair_dominant=per_pair_dom,
        pairs=pairs,
        median_pair_gap0=median_gap,
        max_pair_gap0=max_gap,
        pair_gap_heterogeneity=heterogeneity,
        n_pairs=P,
        n_bodies=positions.shape[1],
        mass_filtered=mass_filtered,
        median_filtered=median_filtered,
    )


# ---------------------------------------------------------------------------
# Self-test / demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Self-test: 3 bodies in concentric circular orbits
    print("Self-test: 3 concentric circular orbits around a heavy central mass\n")

    n_steps = 2000
    t = np.linspace(0, 100, n_steps)
    pos = np.zeros((n_steps, 4, 3))
    omega1 = 2 * np.pi / 10
    pos[:, 1, 0] = np.cos(omega1 * t)
    pos[:, 1, 1] = np.sin(omega1 * t)
    omega2 = 2 * np.pi / 28
    pos[:, 2, 0] = 2 * np.cos(omega2 * t)
    pos[:, 2, 1] = 2 * np.sin(omega2 * t)
    omega3 = 2 * np.pi / 55
    pos[:, 3, 0] = 3 * np.cos(omega3 * t)
    pos[:, 3, 1] = 3 * np.sin(omega3 * t)

    res = analyse(pos, t)
    print(res.summary())
    print()
    print("Chaos index:", chaos_index(pos, t))
    print("Hierarchical depth:", hierarchical_depth(pos, t))

    print("\n--- Multimode analysis ---\n")
    masses = np.array([1000.0, 1.0, 1.0, 1.0])   # heavy central body
    mm = multimode_analyse(pos, t, masses=masses)
    print(mm.summary())
    print()
    print(f"Per-pair gap0 (all pairs):  "
          + ", ".join(f"{g*100:.3f}%" for g in mm.per_pair_gap0))
    print(f"Pair labels (i,j):          " + str(mm.pairs))
