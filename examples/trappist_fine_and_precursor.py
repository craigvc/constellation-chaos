"""
TRAPPIST-1 STABILITY BOUNDARY — FINE SCAN + PRECURSOR DETECTION

Two questions:
  1. Where exactly is the stability boundary?  Scan factors 30× to 120×.
  2. Can we detect chaos onset BEFORE the scattering event in time-resolved sliding windows?
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse

G_ASTRO = 4 * np.pi**2

def keplerian_to_state(a, e, i_deg, mu, M_anom_deg=0.0):
    i = np.radians(i_deg); M_anom = np.radians(M_anom_deg)
    E = M_anom
    for _ in range(60):
        E = E - (E - e*np.sin(E) - M_anom) / (1 - e*np.cos(E))
    x_op = a * (np.cos(E) - e); y_op = a * np.sqrt(1 - e*e) * np.sin(E)
    n = np.sqrt(mu / a**3)
    vx_op = -a * n * np.sin(E) / (1 - e*np.cos(E))
    vy_op = a * n * np.sqrt(1-e*e) * np.cos(E) / (1 - e*np.cos(E))
    ci, si = np.cos(i), np.sin(i)
    return (np.array([x_op, ci*y_op, si*y_op]),
            np.array([vx_op, ci*vy_op, si*vy_op]))

def compute_forces(positions, masses):
    diff = positions[None,:,:] - positions[:,None,:]
    d2 = (diff*diff).sum(axis=2) + 1e-12
    d = np.sqrt(d2); inv_r3 = 1.0/(d2*d); np.fill_diagonal(inv_r3, 0.0)
    return G_ASTRO * (masses[:,None,None] * masses[None,:,None] * diff * inv_r3[:,:,None]).sum(axis=1)

def run_nbody(positions, velocities, masses, total_time, dt, snapshot_dt):
    n_steps = int(total_time / dt)
    snap_every = max(1, int(snapshot_dt / dt))
    n_snap = n_steps // snap_every + 1
    pos_history = np.zeros((n_snap, len(masses), 3))
    times = np.zeros(n_snap)
    p = positions.copy(); v = velocities.copy()
    F = compute_forces(p, masses); a = F / masses[:,None]
    idx = 0; pos_history[idx] = p; idx += 1
    for step in range(1, n_steps+1):
        p = p + v*dt + 0.5*a*dt*dt
        new_F = compute_forces(p, masses); new_a = new_F / masses[:,None]
        v = v + 0.5*(a+new_a)*dt; a = new_a
        if step % snap_every == 0 and idx < n_snap:
            times[idx] = step*dt; pos_history[idx] = p; idx += 1
    return pos_history[:idx], times[:idx]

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

def build(perturb='e', factor=1.0):
    masses = [M_TRAP1_STAR]
    positions = [[0,0,0]]
    velocities = [[0,0,0]]
    for name, m_e, a, e, i_d, M_d in planets:
        m = m_e * M_EARTH
        if perturb == name: m *= factor
        mu = G_ASTRO * (M_TRAP1_STAR + m)
        r, v = keplerian_to_state(a, e, i_d - 90, mu, M_anom_deg=M_d)
        masses.append(m); positions.append(r); velocities.append(v)
    return np.array(masses), np.array(positions), np.array(velocities)

def sliding_window_gap(pos_history, times, masses, window_size, step_size):
    n = len(times)
    starts = list(range(0, n - window_size, step_size))
    series = []
    t_mid = []
    for s in starts:
        e = s + window_size
        try:
            mm = multimode_analyse(pos_history[s:e], times[s:e], masses=masses)
            series.append(mm.median_pair_gap0)
            t_mid.append(times[s:e].mean())
        except Exception:
            pass
    return np.array(t_mid), np.array(series)

# ============================================================================
# PART 1: Fine-grained boundary scan
# ============================================================================
print("=" * 80)
print("PART 1: FINE SCAN of TRAPPIST-1 stability boundary (factor 30×–120×)")
print("=" * 80)

# Tighter perturbation factors near the boundary
fine_factors = [30, 40, 50, 60, 70, 75, 80, 85, 90, 95, 100, 110, 120]
print(f"\n{'factor':>8} {'max_r':>10} {'mean_gap':>11} {'σ_gap':>11} {'σ/baseline':>12}")
print("-" * 70)

fine_results = []
baseline_sigma = None
for f in fine_factors:
    masses, p0, v0 = build('e', f)
    pos, t = run_nbody(p0, v0, masses, total_time=5.0, dt=0.00005, snapshot_dt=0.002)
    
    # Sanity
    max_r = max(np.linalg.norm(pos[:,i,:] - pos[:,0,:], axis=1).max() for i in range(1, len(masses)))
    
    t_mid, series = sliding_window_gap(pos, t, masses, window_size=600, step_size=150)
    
    if len(series) > 0:
        mean_g = series.mean()
        sigma_g = series.std()
        if baseline_sigma is None and f == 30:
            baseline_sigma = sigma_g
        ratio = sigma_g / baseline_sigma if baseline_sigma else 1.0
    else:
        mean_g = sigma_g = ratio = 0
    
    fine_results.append({'factor': f, 'max_r': max_r,
                         'mean_gap': mean_g, 'sigma_gap': sigma_g,
                         'series': series, 't_mid': t_mid, 'ratio': ratio})
    flag = "← TRANSITION" if max_r > 1.0 else ""
    print(f"{f:>8.1f} {max_r:>10.4f} {mean_g*100:>10.4f}% {sigma_g*100:>10.4f}% "
          f"{ratio:>11.2f}× {flag}")

# ============================================================================
# PART 2: Time-resolved precursor detection at the boundary
# ============================================================================
print("\n\n" + "=" * 80)
print("PART 2: TIME-RESOLVED analysis — detecting chaos onset BEFORE scattering")
print("=" * 80)
print("\nRun TRAPPIST-1 with planet e at 80× mass (just above stable threshold).")
print("Use fine sliding windows to find when pair-gap first deviates from baseline.\n")

masses, p0, v0 = build('e', 80.0)
print(f"Running 80× perturbation for 5 yr…")
pos, t = run_nbody(p0, v0, masses, total_time=5.0, dt=0.00002, snapshot_dt=0.001)
print(f"  {len(t)} snapshots\n")

# Fine sliding windows
t_mid_80, series_80 = sliding_window_gap(pos, t, masses,
                                          window_size=300, step_size=50)

# Also track max_r evolution
max_r_t = np.zeros(len(t))
for i in range(1, len(masses)):
    r = np.linalg.norm(pos[:,i,:] - pos[:,0,:], axis=1)
    max_r_t = np.maximum(max_r_t, r)

print(f"Sliding-window pair-gap trajectory for 80× run ({len(t_mid_80)} windows):\n")
print(f"  {'t_mid':>8}  {'med_gap':>10}  {'max_r(t)':>10}")
sample_idx = np.linspace(0, len(t_mid_80)-1, 20).astype(int)
for i in sample_idx:
    t_val = t_mid_80[i]
    nearest_t_idx = np.argmin(np.abs(t - t_val))
    print(f"  {t_val:>8.3f}  {series_80[i]*100:>9.4f}%  {max_r_t[nearest_t_idx]:>9.4f}")

# Detect the first significant deviation from baseline
if len(series_80) > 5:
    baseline_window = series_80[:5]
    baseline_mean = baseline_window.mean()
    baseline_std = baseline_window.std()
    threshold = baseline_mean + 3 * baseline_std
    
    above_threshold = series_80 > threshold
    if above_threshold.any():
        first_above = np.where(above_threshold)[0][0]
        onset_time = t_mid_80[first_above]
        onset_value = series_80[first_above]
        print(f"\n  First deviation > 3σ from baseline at t = {onset_time:.3f} yr")
        print(f"  Value: {onset_value*100:.4f}%  (baseline: {baseline_mean*100:.4f}% ± {baseline_std*100:.4f}%)")
        
        # When did max_r first exceed 0.1 AU (clear ejection)?
        ejection_idx = np.where(max_r_t > 0.1)[0]
        if len(ejection_idx) > 0:
            ejection_time = t[ejection_idx[0]]
            print(f"  First |r|>0.1 AU (ejection) at t = {ejection_time:.3f} yr")
            lead_time = ejection_time - onset_time
            print(f"  → Precursor lead time: {lead_time:.3f} yr "
                  f"({lead_time/ejection_time*100:.1f}% of ejection timescale)")
    else:
        print("\n  No significant deviation detected in 5-yr window.")

# Save
np.savez('./trappist_fine.npz',
         fine_factors=[r['factor'] for r in fine_results],
         fine_max_r=[r['max_r'] for r in fine_results],
         fine_sigma_gap=[r['sigma_gap'] for r in fine_results],
         time_resolved_t=t_mid_80,
         time_resolved_gap=series_80,
         max_r_evolution_t=t,
         max_r_evolution=max_r_t)
print("\n✓ Saved ./trappist_fine.npz")
