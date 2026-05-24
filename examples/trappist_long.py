"""
LONG-DURATION TRAPPIST-1

Unperturbed TRAPPIST-1 has a known Lyapunov time of ~10^4 - 10^5 yr (Tamayo et al).
5 years is far too short to detect this. Run for 1000 years and watch both
MEGNO and pair-gap σ evolve.

If both grow as expected, we validate that pair-gap σ correlates with MEGNO
over the appropriate timescale.
"""

import numpy as np
import rebound
import sys
import os
import time as wallclock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse

M_TRAP1_STAR = 0.0898
M_EARTH = 3.003e-6
planets = [
    ('b', 1.374, 0.01154, 0.00622, 89.728,   0),
    ('c', 1.308, 0.01580, 0.00654, 89.778,  45),
    ('d', 0.388, 0.02227, 0.00837, 89.896,  90),
    ('e', 0.692, 0.02925, 0.00510, 89.793, 135),
    ('f', 1.039, 0.03849, 0.01007, 89.740, 180),
    ('g', 1.321, 0.04683, 0.00208, 89.742, 225),
    ('h', 0.326, 0.06189, 0.00567, 89.805, 270),
]

def build_sim(perturb=None, factor=1.0):
    sim = rebound.Simulation()
    sim.units = ('yr', 'AU', 'Msun')
    sim.add(m=M_TRAP1_STAR)
    for name, m_e, a, e, i_d, M_d in planets:
        m = m_e * M_EARTH
        if perturb == name: m *= factor
        sim.add(m=m, a=a, e=e, inc=np.radians(i_d-90),
                M=np.radians(M_d), Omega=0.0, omega=0.0)
    sim.move_to_com()
    sim.integrator = 'whfast'
    sim.dt = 1.5e-4
    return sim

# Long run: 1000 years
TOTAL_TIME = 1000.0
N_SNAP = 5000           # one snapshot per 0.2 yr
WINDOW_SIZE = 200       # 40 yr per window
STEP_SIZE = 50          # 10 yr step

masses_arr = np.array([M_TRAP1_STAR] + [p[1]*M_EARTH for p in planets])

print("LONG-DURATION TRAPPIST-1 (unperturbed)")
print(f"Total time: {TOTAL_TIME} yr; snapshots: {N_SNAP}")
print(f"Sliding window: {WINDOW_SIZE} snapshots = {WINDOW_SIZE*TOTAL_TIME/N_SNAP} yr per window")
print()

sim = build_sim()
n_bodies = sim.N
sim.init_megno()

snap_times = np.linspace(0, TOTAL_TIME, N_SNAP)
positions = np.zeros((N_SNAP, n_bodies, 3))
megno_history = np.zeros(N_SNAP)

start = wallclock.time()
print("Integrating…")
for i, t in enumerate(snap_times):
    sim.integrate(t)
    for j in range(n_bodies):
        p = sim.particles[j]
        positions[i, j] = [p.x, p.y, p.z]
    megno_history[i] = sim.megno()
    if i % 500 == 0 and i > 0:
        elapsed = wallclock.time() - start
        eta = elapsed * (N_SNAP - i) / i
        print(f"  {i}/{N_SNAP}  t={t:.1f}  MEGNO={megno_history[i]:.3f}  "
              f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

elapsed = wallclock.time() - start
print(f"Done in {elapsed:.0f}s")
print(f"Final MEGNO: {megno_history[-1]:.3f}")

# Estimate Lyapunov time from MEGNO trajectory
if megno_history[-1] > 2.5:
    # Y(t) ≈ λ*t for chaotic — slope = λ
    slope = np.polyfit(snap_times[N_SNAP//2:], megno_history[N_SNAP//2:], 1)[0]
    lyap_time = 1.0 / slope if slope > 0 else np.inf
    print(f"Lyapunov time estimate from MEGNO slope: {lyap_time:.1f} yr")

# Sliding window pair-gap analysis
print("\nComputing sliding-window pair-gap σ…")
starts = list(range(0, N_SNAP - WINDOW_SIZE, STEP_SIZE))
window_t_mid = []
window_median = []
window_max = []

for s in starts:
    e = s + WINDOW_SIZE
    try:
        mm = multimode_analyse(positions[s:e], snap_times[s:e], masses=masses_arr)
        window_t_mid.append(snap_times[s:e].mean())
        window_median.append(mm.median_pair_gap0)
        window_max.append(mm.max_pair_gap0)
    except Exception:
        pass

window_t_mid = np.array(window_t_mid)
window_median = np.array(window_median)
window_max = np.array(window_max)

# Report
print(f"\nSliding-window pair-gap evolution ({len(window_t_mid)} windows):\n")
print(f"  {'t_mid (yr)':>12}  {'MEGNO':>9}  {'median_gap':>12}  {'max_gap':>10}")
sample = np.linspace(0, len(window_t_mid)-1, 20).astype(int)
for i in sample:
    t = window_t_mid[i]
    nearest = np.argmin(np.abs(snap_times - t))
    print(f"  {t:>10.1f}    {megno_history[nearest]:>8.3f}  "
          f"{window_median[i]*100:>11.4f}%  {window_max[i]*100:>9.4f}%")

print(f"\nOverall pair-gap statistics:")
print(f"  median gap0: mean={window_median.mean()*100:.4f}% σ={window_median.std()*100:.4f}%")
print(f"               min={window_median.min()*100:.4f}% max={window_median.max()*100:.4f}%")

# Correlate MEGNO at window midpoints with pair-gap median
megno_at_mid = []
for t in window_t_mid:
    idx = np.argmin(np.abs(snap_times - t))
    megno_at_mid.append(megno_history[idx])
megno_at_mid = np.array(megno_at_mid)

if megno_at_mid.std() > 0 and window_median.std() > 0:
    pearson = np.corrcoef(megno_at_mid, window_median)[0,1]
    spearman = np.corrcoef(
        np.argsort(np.argsort(megno_at_mid)),
        np.argsort(np.argsort(window_median))
    )[0,1]
    print(f"\nCorrelation MEGNO ↔ pair-gap median (over time):")
    print(f"  Pearson:  {pearson:+.4f}")
    print(f"  Spearman: {spearman:+.4f}")

np.savez('./trappist_long.npz',
         snap_times=snap_times,
         megno_history=megno_history,
         window_t=window_t_mid,
         window_median=window_median,
         window_max=window_max)
print("\n✓ Saved ./trappist_long.npz")
