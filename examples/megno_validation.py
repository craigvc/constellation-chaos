"""
GOLD-STANDARD VALIDATION

Using REBOUND with WHFast (symplectic) integration and proper MEGNO computation
via variational equations. Correlate MEGNO (the standard chaos indicator in
celestial mechanics) against our constellation pair-gap σ.

If MEGNO and pair-gap σ correlate strongly, we've validated that our
diagnostic recovers known chaos information.
"""

import numpy as np
import rebound
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse

# TRAPPIST-1 setup
M_TRAP1_STAR = 0.0898   # solar masses
M_EARTH = 3.003e-6

planets = [
    # name, m_earth, a_AU,     e,         i_deg,    M_anom_deg
    ('b',   1.374,   0.01154,  0.00622,   89.728,   0),
    ('c',   1.308,   0.01580,  0.00654,   89.778,   45),
    ('d',   0.388,   0.02227,  0.00837,   89.896,   90),
    ('e',   0.692,   0.02925,  0.00510,   89.793,   135),
    ('f',   1.039,   0.03849,  0.01007,   89.740,   180),
    ('g',   1.321,   0.04683,  0.00208,   89.742,   225),
    ('h',   0.326,   0.06189,  0.00567,   89.805,   270),
]

def build_sim(perturb='e', factor=1.0):
    """Build a REBOUND simulation of TRAPPIST-1 with optional perturbation."""
    sim = rebound.Simulation()
    sim.units = ('yr', 'AU', 'Msun')
    sim.add(m=M_TRAP1_STAR)
    for name, m_e, a, e, i_d, M_d in planets:
        m = m_e * M_EARTH
        if perturb == name:
            m *= factor
        sim.add(m=m, a=a, e=e, inc=np.radians(i_d - 90),
                M=np.radians(M_d), Omega=0.0, omega=0.0)
    sim.move_to_com()
    sim.integrator = 'whfast'
    sim.dt = 1.5e-4   # well under shortest period (planet b at 0.0042 yr = 1.5 days)
    return sim

def compute_megno_and_positions(sim, total_time, n_snapshots, n_bodies):
    """Run sim with MEGNO tracking; return final MEGNO + position history."""
    sim.init_megno()
    # After init_megno, sim.N has doubled (real + variational particles)
    
    snap_times = np.linspace(0, total_time, n_snapshots)
    positions = np.zeros((n_snapshots, n_bodies, 3))
    
    for i, t in enumerate(snap_times):
        sim.integrate(t)
        for j in range(n_bodies):
            p = sim.particles[j]
            positions[i, j] = [p.x, p.y, p.z]
    
    megno_value = sim.megno()
    if megno_value > 2.1:
        lyap_t = sim.t / (megno_value - 2.0) * 2.0
    else:
        lyap_t = np.inf
    
    return megno_value, lyap_t, snap_times, positions

def sliding_window_gap(pos_history, times, masses, window_size, step_size):
    n = len(times)
    starts = list(range(0, n - window_size, step_size))
    series = []
    for s in starts:
        e = s + window_size
        try:
            mm = multimode_analyse(pos_history[s:e], times[s:e], masses=masses)
            series.append(mm.median_pair_gap0)
        except Exception:
            pass
    return np.array(series)

# Build masses array for our diagnostic
masses_arr = np.array([M_TRAP1_STAR] + [p[1]*M_EARTH for p in planets])

# Perturbation sweep
factors = [1.0, 10.0, 30.0, 50.0, 60.0, 70.0, 75.0, 80.0, 90.0,
           100.0, 150.0, 200.0]

print("=" * 90)
print("GOLD-STANDARD VALIDATION: REBOUND MEGNO vs pair-gap σ on TRAPPIST-1 perturbation sweep")
print("=" * 90)

total_time = 5.0  # 5 years
n_snap = 2500

print(f"\nIntegrating each configuration for {total_time} years with WHFast + MEGNO…")
print(f"\n{'factor':>8}  {'MEGNO':>9}  {'Lyap time (yr)':>15}  {'median gap0':>13}  {'σ_gap':>10}  {'σ/base':>8}")
print("-" * 90)

results = []
baseline_sigma = None
baseline_med = None

for f in factors:
    sim = build_sim('e', f)
    n_bodies = sim.N  # capture before init_megno doubles it
    try:
        megno, lyap_t, snap_t, pos_hist = compute_megno_and_positions(sim, total_time, n_snap, n_bodies)
    except Exception as exc:
        print(f"{f:>8.1f}×  FAILED: {exc}")
        continue
    
    # Adjust masses for perturbation
    perturbed_masses = masses_arr.copy()
    for k, p in enumerate(planets):
        if p[0] == 'e':
            perturbed_masses[k+1] = p[1] * M_EARTH * f
            break
    
    # Compute pair-gap diagnostics
    n_bodies = pos_hist.shape[1]
    if n_bodies < 2:
        continue
    mm_global = multimode_analyse(pos_hist, snap_t, masses=perturbed_masses)
    median_gap = mm_global.median_pair_gap0
    
    series = sliding_window_gap(pos_hist, snap_t, perturbed_masses,
                                 window_size=400, step_size=100)
    sigma_g = series.std() if len(series) > 0 else 0
    
    if baseline_sigma is None and f == 1.0:
        baseline_sigma = sigma_g
        baseline_med = median_gap
    
    ratio = sigma_g / baseline_sigma if baseline_sigma else 0
    
    lyap_str = f"{lyap_t:.2f}" if np.isfinite(lyap_t) else "stable"
    print(f"{f:>8.1f}×  {megno:>9.3f}  {lyap_str:>15}  "
          f"{median_gap*100:>12.4f}%  {sigma_g*100:>9.4f}%  {ratio:>7.2f}×")
    
    results.append({
        'factor': f, 'megno': megno, 'lyap_t': lyap_t,
        'median_gap': median_gap, 'sigma_gap': sigma_g, 'ratio': ratio,
    })

# Correlation analysis
print("\n" + "=" * 90)
print("CORRELATION: MEGNO vs pair-gap σ and pair-gap median")
print("=" * 90)

megno_arr = np.array([r['megno'] for r in results])
median_arr = np.array([r['median_gap'] for r in results])
sigma_arr = np.array([r['sigma_gap'] for r in results])
factor_arr = np.array([r['factor'] for r in results])

# Log-transform for correlation since these span orders of magnitude
log_megno = np.log10(np.clip(megno_arr, 2.0, None) - 1.99)  # MEGNO - 2 in log
log_sigma = np.log10(np.clip(sigma_arr, 1e-6, None))
log_median = np.log10(np.clip(median_arr, 1e-6, None))

print(f"\n  Pearson correlation (linear):")
print(f"    MEGNO ↔ pair-gap σ:       {np.corrcoef(megno_arr, sigma_arr)[0,1]:+.4f}")
print(f"    MEGNO ↔ pair-gap median:  {np.corrcoef(megno_arr, median_arr)[0,1]:+.4f}")

print(f"\n  Pearson correlation (log-space):")
print(f"    log(MEGNO-2) ↔ log(σ):    {np.corrcoef(log_megno, log_sigma)[0,1]:+.4f}")
print(f"    log(MEGNO-2) ↔ log(med):  {np.corrcoef(log_megno, log_median)[0,1]:+.4f}")

# Spearman (rank) correlation
rank = lambda x: np.argsort(np.argsort(x))
print(f"\n  Spearman rank correlation:")
print(f"    MEGNO ↔ pair-gap σ:       {np.corrcoef(rank(megno_arr), rank(sigma_arr))[0,1]:+.4f}")
print(f"    MEGNO ↔ pair-gap median:  {np.corrcoef(rank(megno_arr), rank(median_arr))[0,1]:+.4f}")

# Binary classification check
print(f"\n  Binary classification agreement:")
print(f"  (MEGNO > 5 = chaotic; σ/baseline > 2.5 = chaotic)")
print(f"  {'factor':>8}  {'MEGNO chaotic':>14}  {'σ chaotic':>11}  {'agree':>8}")
print("  " + "-" * 50)
for r in results:
    megno_chaotic = r['megno'] > 5.0
    sigma_chaotic = r['ratio'] > 2.5
    agree = "✓" if megno_chaotic == sigma_chaotic else "✗"
    print(f"  {r['factor']:>8.1f}×  {str(megno_chaotic):>13}  {str(sigma_chaotic):>10}     {agree}")

# Save
np.savez('./megno_validation.npz',
         factors=factor_arr,
         megno=megno_arr,
         median_gap=median_arr,
         sigma_gap=sigma_arr,
         ratio=[r['ratio'] for r in results])
print("\n✓ Saved ./megno_validation.npz")
