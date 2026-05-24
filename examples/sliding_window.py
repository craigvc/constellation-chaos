"""
SLIDING-WINDOW MULTIMODE ANALYSIS

For systems with transient chaos (scattering events, instability onset),
the trajectory-averaged diagnostic misses the chaos. Solution: apply
multimode_analyse() in sliding time windows and track how the median
pair-gap evolves.

Test cases:
  1. Stable Sun-Jupiter-Saturn → diagnostic should be flat
  2. Marginally stable 3-planet resonant chain → should show fluctuations
  3. 2-Jupiter scatter → should show clear chaos spike before/at scattering
  4. Pythagorean chaos → should show high pair-gap throughout
"""

import numpy as np
import time as wallclock
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse, _build_pair_tensor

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


def sliding_window_analysis(pos_history, times, masses=None,
                            window_size=200, step_size=50):
    """
    Apply multimode_analyse in sliding windows.
    
    Returns a dict of time series:
      'window_t_mid' — time at the center of each window
      'median_gap0' — median per-pair gap0 in each window
      'max_gap0'    — max per-pair gap0 in each window
      'mode0_pr'    — mode-0 PR in each window
      'mode1_pr'    — mode-1 PR in each window
      'max_separation' — max pairwise distance in each window (for context)
    """
    n_snap = len(times)
    starts = list(range(0, n_snap - window_size, step_size))
    
    out = {'window_t_mid': [], 'median_gap0': [], 'max_gap0': [],
           'mode0_pr': [], 'mode1_pr': [], 'max_separation': []}
    
    for s in starts:
        e = s + window_size
        sub_pos = pos_history[s:e]
        sub_times = times[s:e]
        try:
            mm = multimode_analyse(sub_pos, sub_times, masses=masses)
            out['window_t_mid'].append(sub_times[len(sub_times)//2])
            out['median_gap0'].append(mm.median_pair_gap0)
            out['max_gap0'].append(mm.max_pair_gap0)
            out['mode0_pr'].append(mm.mode0_participation_ratio)
            out['mode1_pr'].append(mm.mode1_participation_ratio)
            # Max separation in this window
            max_sep = 0
            n_bodies = sub_pos.shape[1]
            for i in range(n_bodies):
                for j in range(i+1, n_bodies):
                    sep = np.linalg.norm(sub_pos[:,j,:]-sub_pos[:,i,:], axis=1).max()
                    max_sep = max(max_sep, sep)
            out['max_separation'].append(max_sep)
        except Exception as e:
            print(f"  Window {s}: failed ({e})")
    
    for k in out:
        out[k] = np.array(out[k])
    return out


def print_window_series(label, out, n_samples=15):
    print(f"\n--- {label} ---")
    if len(out['window_t_mid']) == 0:
        print("  (no windows analyzed)")
        return
    print(f"  {len(out['window_t_mid'])} windows")
    sample_idx = np.linspace(0, len(out['window_t_mid'])-1, n_samples).astype(int)
    print(f"\n  {'t_mid':>10}  {'med_gap0':>10}  {'max_gap0':>10}  {'mode0_PR':>9}  {'max_sep':>9}")
    for i in sample_idx:
        print(f"  {out['window_t_mid'][i]:>10.2f}  "
              f"{out['median_gap0'][i]*100:>9.4f}%  "
              f"{out['max_gap0'][i]*100:>9.3f}%  "
              f"{out['mode0_pr'][i]:>9.3f}  "
              f"{out['max_separation'][i]:>9.3f}")
    # Statistics
    print(f"\n  median_gap0 over time: mean={out['median_gap0'].mean()*100:.4f}%  "
          f"σ={out['median_gap0'].std()*100:.4f}%  "
          f"min={out['median_gap0'].min()*100:.4f}%  max={out['median_gap0'].max()*100:.4f}%")
    print(f"  max separation:        mean={out['max_separation'].mean():.3f}  "
          f"max={out['max_separation'].max():.3f}")

# ============================================================================
# TEST CASES
# ============================================================================
M_SUN = 1.0
M_JUP = 9.547e-4
M_SAT = 2.858e-4

print("=" * 80)
print("SLIDING-WINDOW MULTIMODE ANALYSIS")
print("=" * 80)

# CASE 1: Stable Sun-Jupiter-Saturn (control)
print("\n\nCASE 1: Sun-Jupiter-Saturn (stable control)")
print("=" * 80)
mu_jup = G_ASTRO * (M_SUN + M_JUP)
mu_sat = G_ASTRO * (M_SUN + M_SAT)
r_j, v_j = keplerian_to_state(5.204, 0.0489, 1.30, mu_jup, M_anom_deg=20)
r_s, v_s = keplerian_to_state(9.583, 0.0565, 2.49, mu_sat, M_anom_deg=317)
pos, t = run_nbody(np.array([[0,0,0], r_j, r_s]),
                   np.array([[0,0,0], v_j, v_s]),
                   np.array([M_SUN, M_JUP, M_SAT]),
                   total_time=2000.0, dt=0.02, snapshot_dt=0.5)
out1 = sliding_window_analysis(pos, t, masses=np.array([M_SUN, M_JUP, M_SAT]),
                                window_size=200, step_size=50)
print_window_series("Sun-Jupiter-Saturn over 2000 yr", out1, n_samples=10)

# CASE 2: 2-Jupiter Hill-unstable system — should show CHAOS SPIKE before scattering
print("\n\nCASE 2: Two Jupiters at 5.0 / 5.5 AU (Hill-unstable scattering case)")
print("=" * 80)
mu_p = G_ASTRO * (M_SUN + M_JUP)
r_p1, v_p1 = keplerian_to_state(5.0, 0.0, 0.0, mu_p, M_anom_deg=0)
r_p2, v_p2 = keplerian_to_state(5.5, 0.0, 0.0, mu_p, M_anom_deg=180)
pos, t = run_nbody(np.array([[0,0,0], r_p1, r_p2]),
                   np.array([[0,0,0], v_p1, v_p2]),
                   np.array([M_SUN, M_JUP, M_JUP]),
                   total_time=500.0, dt=0.002, snapshot_dt=0.05)
out2 = sliding_window_analysis(pos, t, masses=np.array([M_SUN, M_JUP, M_JUP]),
                                window_size=200, step_size=50)
print_window_series("2 Jupiters at 5.0/5.5 over 500 yr", out2, n_samples=15)

# Identify the scattering event — find time of max separation jump
max_sep_per_step = np.zeros(len(t))
for i in range(3):
    for j in range(i+1, 3):
        sep = np.linalg.norm(pos[:,j,:]-pos[:,i,:], axis=1)
        max_sep_per_step = np.maximum(max_sep_per_step, sep)
# When did max_sep exceed 10 AU for the first time?
exceeded = np.where(max_sep_per_step > 10)[0]
if len(exceeded) > 0:
    scatter_time = t[exceeded[0]]
    print(f"\n  → Scattering event detected at t ≈ {scatter_time:.2f} yr "
          f"(max sep first exceeded 10 AU)")
    
    # Find the window with peak chaos
    if len(out2['median_gap0']) > 0:
        peak_chaos_idx = np.argmax(out2['median_gap0'])
        peak_t = out2['window_t_mid'][peak_chaos_idx]
        peak_val = out2['median_gap0'][peak_chaos_idx] * 100
        print(f"  → Peak diagnostic chaos at t ≈ {peak_t:.2f} yr "
              f"(median_gap0 = {peak_val:.3f}%)")
        if abs(peak_t - scatter_time) < 50:
            print(f"  ✓ Diagnostic peak is within 50 yr of scattering event!")
        else:
            print(f"  ✗ Diagnostic peak {abs(peak_t-scatter_time):.1f} yr from scatter time")

# CASE 3: Marginally stable 3-planet near-resonant chain  
print("\n\nCASE 3: Marginally stable 3-planet chain at 1.0 / 1.3 / 1.7 AU")
print("=" * 80)
# Three super-Earths at near-resonant spacing
M_SE = 5.0 * 3.003e-6  # 5 Earth masses
mu_se = G_ASTRO * (M_SUN + M_SE)
r_a, v_a = keplerian_to_state(1.00, 0.01, 0.5, mu_se, M_anom_deg=0)
r_b, v_b = keplerian_to_state(1.30, 0.01, 0.5, mu_se, M_anom_deg=120)
r_c, v_c = keplerian_to_state(1.70, 0.01, 0.5, mu_se, M_anom_deg=240)
pos, t = run_nbody(np.array([[0,0,0], r_a, r_b, r_c]),
                   np.array([[0,0,0], v_a, v_b, v_c]),
                   np.array([M_SUN, M_SE, M_SE, M_SE]),
                   total_time=1000.0, dt=0.001, snapshot_dt=0.05)
out3 = sliding_window_analysis(pos, t, 
                                masses=np.array([M_SUN, M_SE, M_SE, M_SE]),
                                window_size=400, step_size=100)
print_window_series("3 super-Earths at 1.0/1.3/1.7 AU over 1000 yr", out3, n_samples=12)

# CASE 4: Pythagorean chaos — diagnostic should be high throughout
print("\n\nCASE 4: Pythagorean 3-body chaos (always-chaotic control)")
print("=" * 80)
pos, t = run_nbody(
    np.array([[1.0, 3.0, 0.0],[-2.0, -1.0, 0.0],[1.0, -1.0, 0.0]]),
    np.zeros((3,3)),
    np.array([3.0, 4.0, 5.0]),
    total_time=2.0, dt=0.00005, snapshot_dt=0.002)
out4 = sliding_window_analysis(pos, t, window_size=100, step_size=25)
print_window_series("Pythagorean 3-body over 2 time units", out4, n_samples=10)

# ============================================================================
# SUMMARY
# ============================================================================
print("\n\n" + "=" * 80)
print("SUMMARY — Sliding window detects transient chaos that averaged diagnostic misses")
print("=" * 80)

cases = [
    ("Sun-Jupiter-Saturn (stable)",          out1),
    ("2 Jupiters Hill-unstable (scatter)",   out2),
    ("3 super-Earths marginal",              out3),
    ("Pythagorean chaos",                    out4),
]
print(f"\n{'Case':40} {'mean gap':>10} {'σ gap':>10} {'max gap':>10} {'min gap':>10}")
print("-" * 80)
for nm, o in cases:
    if len(o['median_gap0']) == 0:
        print(f"{nm:40}   no data")
        continue
    print(f"{nm:40} "
          f"{o['median_gap0'].mean()*100:>9.4f}% "
          f"{o['median_gap0'].std()*100:>9.4f}% "
          f"{o['median_gap0'].max()*100:>9.4f}% "
          f"{o['median_gap0'].min()*100:>9.4f}%")

print(f"\nKey discriminator: σ_gap (variability over time)")
print(f"  Stable systems should have low σ — diagnostic is stationary")
print(f"  Unstable systems with transient chaos should have HIGH σ — visible spike")
print(f"  Chaotic systems should have uniformly high values — high mean, low σ_relative")

# Save full window data
np.savez('./sliding_window_results.npz',
         case1_t=out1['window_t_mid'], case1_gap=out1['median_gap0'],
         case2_t=out2['window_t_mid'], case2_gap=out2['median_gap0'],
         case3_t=out3['window_t_mid'], case3_gap=out3['median_gap0'],
         case4_t=out4['window_t_mid'], case4_gap=out4['median_gap0'])
print("\n✓ Saved ./sliding_window_results.npz")
