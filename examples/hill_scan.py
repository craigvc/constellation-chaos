"""
STABILITY BOUNDARY SCAN

Two Jupiter-mass planets around a solar-mass star.
Vary the mutual separation Δa from very tight (unstable) to wide (stable).
Hill stability boundary is at ~3.5 mutual Hill radii.

For 2 Jupiters at a~5 AU around 1 M_sun:
  Mutual Hill radius R_H = a_mean * ((m1+m2)/(3 M_sun))^(1/3)
                        ≈ 5.0 * (2*9.5e-4/3)^(1/3) ≈ 0.42 AU
  Hill-stable separation:  Δa > 3.5 R_H ≈ 1.5 AU

The diagnostic should show a clear transition at this boundary if it works.
"""

import numpy as np
import time as wallclock
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse

G_ASTRO = 4 * np.pi**2
M_SUN = 1.0
M_JUP = 9.547e-4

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

# Compute Hill radius and stability boundary
a_inner = 5.0
mutual_Hill_radius = a_inner * (2*M_JUP/(3*M_SUN))**(1/3)
hill_stability_boundary = 3.5 * mutual_Hill_radius

print(f"Setup: Sun + two Jupiter-mass planets, inner at a = {a_inner} AU")
print(f"Mutual Hill radius:           {mutual_Hill_radius:.3f} AU")
print(f"Hill stability boundary (3.5 R_H): {hill_stability_boundary:.3f} AU")
print()

# Scan mutual separation
separations = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40,
                       1.60, 1.80, 2.00, 2.50, 3.00])
results = []

print(f"Scanning {len(separations)} configurations…\n")
print(f"{'Δa (AU)':>8}  {'in R_H':>7}  {'med gap0':>10}  {'max sep':>9}  {'classification':>20}")
print("-" * 70)

for delta_a in separations:
    a_outer = a_inner + delta_a
    mu_planet = G_ASTRO * (M_SUN + M_JUP)
    r1, v1 = keplerian_to_state(a_inner, 0.0, 0.0, mu_planet, M_anom_deg=0)
    r2, v2 = keplerian_to_state(a_outer, 0.0, 0.0, mu_planet, M_anom_deg=180)
    
    # Run long enough for instability to manifest if present
    # Use ~500 yr (~45 Jupiter orbits)
    masses = np.array([M_SUN, M_JUP, M_JUP])
    pos_hist, times = run_nbody(
        np.array([[0,0,0], r1, r2]),
        np.array([[0,0,0], v1, v2]),
        masses, total_time=500.0, dt=0.005, snapshot_dt=0.1)
    
    # Sanity: did either planet get ejected?
    max_sep = 0
    for i in range(3):
        for j in range(i+1, 3):
            sep = np.linalg.norm(pos_hist[:,i,:]-pos_hist[:,j,:], axis=1).max()
            max_sep = max(max_sep, sep)
    
    # Compute diagnostic
    mm = multimode_analyse(pos_hist, times, masses=masses)
    
    in_RH = delta_a / mutual_Hill_radius
    if mm.median_pair_gap0 < 0.005:
        cls = "ORDERED"
    elif mm.median_pair_gap0 < 0.10:
        cls = "TRANSITIONAL"
    else:
        cls = "CHAOTIC"
    
    print(f"{delta_a:>8.3f}  {in_RH:>6.2f}  {mm.median_pair_gap0*100:>9.4f}%  "
          f"{max_sep:>8.2f}  {cls:>20}")
    
    results.append({
        'delta_a': delta_a,
        'in_RH': in_RH,
        'median_gap0': mm.median_pair_gap0,
        'max_pair_gap0': mm.max_pair_gap0,
        'mode0_pr': mm.mode0_participation_ratio,
        'max_sep': max_sep,
        'classification': cls,
    })

# Find transition
print()
print("=" * 70)
print("TRANSITION ANALYSIS")
print("=" * 70)
gaps = np.array([r['median_gap0'] for r in results])
seps = np.array([r['delta_a'] for r in results])

# Find first separation where gap drops below 1%
ordered_mask = gaps < 0.01
if ordered_mask.any():
    first_ordered_idx = np.where(ordered_mask)[0][0]
    transition_sep = seps[first_ordered_idx]
    print(f"\nFirst ordered configuration: Δa = {transition_sep:.3f} AU")
    print(f"                              in Hill radii: {transition_sep/mutual_Hill_radius:.2f}")
    print(f"\nHill stability prediction: Δa > {hill_stability_boundary:.3f} AU "
          f"(3.5 R_H)")
    print(f"Observed boundary:         Δa ≈ {transition_sep:.3f} AU "
          f"({transition_sep/mutual_Hill_radius:.2f} R_H)")
    print(f"\nRatio (observed/predicted): {transition_sep/hill_stability_boundary:.2f}")
else:
    print("All configurations were unstable in 500 yr")

# Save
np.savez('./hill_scan.npz',
         delta_a=seps,
         median_gap0=gaps,
         hill_radius=mutual_Hill_radius,
         hill_boundary=hill_stability_boundary)
print("\n✓ Saved to ./hill_scan.npz")
