"""
SHADOW-TRAJECTORY LYAPUNOV VALIDATION

For each TRAPPIST-1 perturbation factor:
  1. Run main trajectory
  2. Run shadow trajectory with tiny IC offset (1e-10 AU in planet b's position)
  3. Track |δr|(t) = separation between main and shadow
  4. Compute Lyapunov-like growth rate: slope of log|δr| vs t
  5. Compare to pair-gap σ from sliding-window analysis

This validates whether pair-gap σ correlates with the standard chaos indicator.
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

def run_with_shadow(positions, velocities, masses, total_time, dt, snapshot_dt,
                    shadow_offset=1e-10, offset_body=1, offset_dim=0):
    """Run main + shadow trajectory in parallel; track their separation."""
    n_steps = int(total_time / dt)
    snap_every = max(1, int(snapshot_dt / dt))
    n_snap = n_steps // snap_every + 1
    
    pos_main = np.zeros((n_snap, len(masses), 3))
    pos_shadow = np.zeros((n_snap, len(masses), 3))
    separations = np.zeros(n_snap)
    times = np.zeros(n_snap)
    
    # Main
    pM = positions.copy(); vM = velocities.copy()
    FM = compute_forces(pM, masses); aM = FM / masses[:,None]
    
    # Shadow — offset planet b's x-coord by tiny amount
    pS = positions.copy(); vS = velocities.copy()
    pS[offset_body, offset_dim] += shadow_offset
    FS = compute_forces(pS, masses); aS = FS / masses[:,None]
    
    idx = 0
    pos_main[idx] = pM
    pos_shadow[idx] = pS
    separations[idx] = np.linalg.norm(pM - pS)
    idx += 1
    
    for step in range(1, n_steps+1):
        # Main step
        pM = pM + vM*dt + 0.5*aM*dt*dt
        new_FM = compute_forces(pM, masses); new_aM = new_FM / masses[:,None]
        vM = vM + 0.5*(aM + new_aM)*dt; aM = new_aM
        # Shadow step
        pS = pS + vS*dt + 0.5*aS*dt*dt
        new_FS = compute_forces(pS, masses); new_aS = new_FS / masses[:,None]
        vS = vS + 0.5*(aS + new_aS)*dt; aS = new_aS
        
        if step % snap_every == 0 and idx < n_snap:
            times[idx] = step*dt
            pos_main[idx] = pM
            pos_shadow[idx] = pS
            separations[idx] = np.linalg.norm(pM - pS)
            idx += 1
    
    return (pos_main[:idx], pos_shadow[:idx], times[:idx], separations[:idx])

def lyapunov_estimate(separations, times, fit_start_frac=0.1, fit_end_frac=0.8):
    """Estimate maximal Lyapunov exponent from log-separation growth rate."""
    if separations.min() <= 0: return np.nan
    log_sep = np.log(separations)
    n = len(times)
    fit_start = int(n * fit_start_frac)
    fit_end = int(n * fit_end_frac)
    t_fit = times[fit_start:fit_end]
    log_fit = log_sep[fit_start:fit_end]
    if len(t_fit) < 5: return np.nan
    slope, intercept = np.polyfit(t_fit, log_fit, 1)
    return float(slope)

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

# TRAPPIST-1 setup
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

# Run on TRAPPIST-1 at several perturbation factors
test_factors = [1.0, 30.0, 60.0, 75.0, 80.0, 95.0, 100.0, 150.0, 200.0]

print("=" * 80)
print("SHADOW-TRAJECTORY LYAPUNOV ANALYSIS")
print("=" * 80)
print(f"\nFor each perturbation factor, run main + shadow with 1e-10 AU offset")
print(f"in planet b's x-position. Track divergence rate.\n")

print(f"{'factor':>8} {'max_r':>10} {'final |δr|':>12} {'λ_est':>10} {'σ_gap':>11} {'σ/base':>9}")
print("-" * 80)

results = []
baseline_sigma = None
for f in test_factors:
    masses, p0, v0 = build('e', f)
    pos_m, pos_s, t, sep = run_with_shadow(p0, v0, masses,
                                            total_time=3.0, dt=0.0001, snapshot_dt=0.005,
                                            shadow_offset=1e-10)
    
    # Sanity
    max_r = max(np.linalg.norm(pos_m[:,i,:] - pos_m[:,0,:], axis=1).max() for i in range(1, len(masses)))
    
    # Lyapunov estimate
    lyap = lyapunov_estimate(sep, t)
    
    # Pair-gap σ
    series = sliding_window_gap(pos_m, t, masses, window_size=300, step_size=75)
    sigma_g = series.std() if len(series) > 0 else 0
    if baseline_sigma is None and f == 1.0:
        baseline_sigma = sigma_g
    ratio = sigma_g / baseline_sigma if baseline_sigma else 0
    
    flag = ""
    if max_r > 1.0: flag = "← ejection"
    elif lyap > 1.0: flag = "← chaotic"
    
    print(f"{f:>8.1f}× {max_r:>9.4f} {sep[-1]:>12.3e} {lyap:>9.3f}  "
          f"{sigma_g*100:>10.4f}% {ratio:>8.2f}× {flag}")
    
    results.append({
        'factor': f, 'max_r': max_r, 'final_sep': sep[-1],
        'lyapunov': lyap, 'sigma_gap': sigma_g, 'ratio': ratio,
    })

# Correlation between Lyapunov and pair-gap σ
print("\n" + "=" * 80)
print("CORRELATION: Lyapunov exponent vs pair-gap σ")
print("=" * 80)

lyap_arr = np.array([r['lyapunov'] for r in results])
sigma_arr = np.array([r['sigma_gap'] for r in results])
factor_arr = np.array([r['factor'] for r in results])

# Drop NaN
valid = ~np.isnan(lyap_arr)
lyap_v = lyap_arr[valid]
sigma_v = sigma_arr[valid]

if len(lyap_v) > 1:
    pearson = np.corrcoef(lyap_v, sigma_v)[0, 1]
    spearman_rank = lambda x: np.argsort(np.argsort(x))
    spearman = np.corrcoef(spearman_rank(lyap_v), spearman_rank(sigma_v))[0, 1]
    print(f"\n  Pearson r:   {pearson:+.4f}")
    print(f"  Spearman ρ:  {spearman:+.4f}")
    print()
    if abs(pearson) > 0.7:
        print("  → STRONG correlation. pair-gap σ tracks the Lyapunov exponent.")
        print("    The diagnostic is essentially a cheap Lyapunov proxy.")
    elif abs(pearson) > 0.4:
        print("  → MODERATE correlation. They share some signal but capture different aspects.")
    else:
        print("  → WEAK correlation. The diagnostics measure complementary properties.")
    print()

# Show binary classification agreement
print("  Binary classification agreement:")
print(f"  {'factor':>8} {'λ>0.5':>8} {'σ>2.5×':>10} {'agree':>10}")
print("  " + "-" * 40)
for r in results:
    lam_chaotic = r['lyapunov'] > 0.5 if not np.isnan(r['lyapunov']) else False
    sig_chaotic = r['ratio'] > 2.5
    agree = "✓" if lam_chaotic == sig_chaotic else "✗"
    print(f"  {r['factor']:>8.1f}× {str(lam_chaotic):>7} {str(sig_chaotic):>9}     {agree}")

# Save
np.savez('./lyapunov_validation.npz',
         factors=factor_arr,
         lyapunov=lyap_arr,
         sigma_gap=sigma_arr,
         ratio=[r['ratio'] for r in results],
         max_r=[r['max_r'] for r in results])
print("\n✓ Saved ./lyapunov_validation.npz")
