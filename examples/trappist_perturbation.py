"""
TRAPPIST-1 PERTURBATION EXPERIMENT

Take the published TRAPPIST-1 system (8 bodies: star + 7 planets in a stable
resonance chain). Perturb one planet's mass by a factor f, where:
  f = 1.0   → unperturbed (the actual stable system)
  f > 1.5   → progressively breaking the resonance chain

For each f, apply the sliding-window multimode diagnostic and track:
  - mean median_gap0 over time
  - σ of median_gap0 over time (the transient-chaos detector)

If the diagnostic shows a clean transition through a known instability
threshold, this is a real validation against an empirically-anchored
exoplanet system.
"""

import numpy as np
import time as wallclock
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

def sliding_window_diagnostic(pos_history, times, masses,
                              window_size=400, step_size=100):
    n_snap = len(times)
    starts = list(range(0, n_snap - window_size, step_size))
    medians, maxes = [], []
    for s in starts:
        e = s + window_size
        try:
            mm = multimode_analyse(pos_history[s:e], times[s:e], masses=masses)
            medians.append(mm.median_pair_gap0)
            maxes.append(mm.max_pair_gap0)
        except Exception:
            pass
    return np.array(medians), np.array(maxes)

# TRAPPIST-1 initial conditions (Agol et al. 2021 best-fit)
M_TRAP1_STAR = 0.0898   # solar masses
M_EARTH = 3.003e-6      # solar masses

planets = [
    # name,  m_earth,  a_AU,     e,         i_deg,   M_anom_deg
    ('b',    1.374,    0.01154,  0.00622,   89.728,  0),
    ('c',    1.308,    0.01580,  0.00654,   89.778,  45),
    ('d',    0.388,    0.02227,  0.00837,   89.896,  90),
    ('e',    0.692,    0.02925,  0.00510,   89.793,  135),
    ('f',    1.039,    0.03849,  0.01007,   89.740,  180),
    ('g',    1.321,    0.04683,  0.00208,   89.742,  225),
    ('h',    0.326,    0.06189,  0.00567,   89.805,  270),
]

def build_trappist(perturb_planet=None, factor=1.0):
    """Build TRAPPIST-1 state. Optionally multiply the mass of one planet."""
    masses = [M_TRAP1_STAR]
    positions = [[0,0,0]]
    velocities = [[0,0,0]]
    for idx, (name, m_e, a, e, i_d, M_d) in enumerate(planets):
        m = m_e * M_EARTH
        if perturb_planet == name:
            m *= factor
        mu = G_ASTRO * (M_TRAP1_STAR + m)
        r, v = keplerian_to_state(a, e, i_d - 90, mu, M_anom_deg=M_d)
        masses.append(m); positions.append(r); velocities.append(v)
    return np.array(masses), np.array(positions), np.array(velocities)

# Run the perturbation scan
perturbation_factors = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
# Which planet to perturb — try planet e (middle of chain, biggest impact)
PERTURB = 'e'

print(f"TRAPPIST-1 PERTURBATION SCAN")
print(f"Perturbing planet {PERTURB} by factors: {perturbation_factors}")
print(f"Original mass of {PERTURB}: {next(p for p in planets if p[0]==PERTURB)[1]} Earth masses")
print()

# Run time: 5 years; the outermost planet (h) period is 18.77 days = 0.051 yr
# 5 years = ~98 h-orbits, ~225 d-orbits, ~3000 b-orbits
results = []
for f in perturbation_factors:
    masses, p0, v0 = build_trappist(perturb_planet=PERTURB, factor=f)
    print(f"\nFactor {f:6.1f}× — planet {PERTURB} mass = {masses[1+[p[0] for p in planets].index(PERTURB)]/M_EARTH:.3f} M_earth")
    start = wallclock.time()
    pos_hist, times = run_nbody(p0, v0, masses, total_time=5.0, dt=0.00005, snapshot_dt=0.002)
    elapsed = wallclock.time() - start
    
    # Check sanity: did anything escape?
    n_bodies = len(masses)
    max_r = 0
    for i in range(1, n_bodies):
        r_t = np.linalg.norm(pos_hist[:,i,:] - pos_hist[:,0,:], axis=1).max()
        max_r = max(max_r, r_t)
    
    medians, maxes = sliding_window_diagnostic(pos_hist, times, masses,
                                                window_size=600, step_size=150)
    
    mean_med = medians.mean()
    sigma_med = medians.std()
    peak_med = medians.max()
    
    print(f"  {elapsed:.1f}s run, max r from star = {max_r:.4f} AU")
    print(f"  sliding window stats over {len(medians)} windows:")
    print(f"    mean median_gap0 = {mean_med*100:.4f}%")
    print(f"    σ   median_gap0 = {sigma_med*100:.4f}%")
    print(f"    peak median_gap0 = {peak_med*100:.4f}%")
    
    results.append({
        'factor': f, 'max_r': max_r,
        'mean_gap': mean_med, 'sigma_gap': sigma_med, 'peak_gap': peak_med,
    })

# Report
print("\n" + "=" * 80)
print(f"TRAPPIST-1 PERTURBATION RESPONSE — varying mass of planet {PERTURB}")
print("=" * 80)
print()
print(f"{'factor':>8} {'mean_gap':>11} {'σ_gap':>11} {'peak_gap':>11} {'max_r (AU)':>12}")
print("-" * 60)
for r in results:
    print(f"{r['factor']:>8.1f}× {r['mean_gap']*100:>10.4f}% {r['sigma_gap']*100:>10.4f}% "
          f"{r['peak_gap']*100:>10.4f}% {r['max_r']:>11.4f}")

# Identify transition
print()
factors = np.array([r['factor'] for r in results])
mean_gaps = np.array([r['mean_gap'] for r in results])
sigma_gaps = np.array([r['sigma_gap'] for r in results])

print("Onset of detectable chaos (>5× baseline σ):")
baseline_sigma = sigma_gaps[0]
above = sigma_gaps > 5 * baseline_sigma
if above.any():
    first_above = factors[above][0]
    print(f"  → Detected at factor {first_above}× (baseline σ = {baseline_sigma*100:.4f}%)")
else:
    print(f"  → No clear chaos onset within tested range (baseline σ = {baseline_sigma*100:.4f}%)")

# Save
np.savez('./trappist_perturbation.npz',
         factors=factors,
         mean_gap=mean_gaps,
         sigma_gap=sigma_gaps,
         peak_gap=[r['peak_gap'] for r in results],
         max_r=[r['max_r'] for r in results],
         perturbed_planet=PERTURB)
print("\n✓ Saved ./trappist_perturbation.npz")
