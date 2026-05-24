"""
KIRKWOOD GAP TEST

The asteroid belt has 'Kirkwood gaps' at mean-motion resonances with Jupiter:
  3:1 at 2.50 AU    (most famous)
  5:2 at 2.82 AU
  7:3 at 2.95 AU
  2:1 at 3.28 AU

Asteroids in these gaps undergo chaotic evolution and get cleared out over
millions of years. Asteroids at non-resonant semi-major axes are stable.

If the pair-gap diagnostic is real, it should peak at the resonance gaps
and dip in the stable zones — without us telling it where the resonances are.
"""

import numpy as np
import time as wallclock

G_ASTRO = 4 * np.pi**2   # AU³ / (M_sun · yr²)
M_SUN = 1.0
M_JUP = 9.547e-4
A_JUP = 5.204
T_JUP = 2 * np.pi * np.sqrt(A_JUP**3 / G_ASTRO / (M_SUN + M_JUP))

def keplerian_to_state(a, e, i_deg, mu, M_anom_deg=0.0):
    i = np.radians(i_deg)
    M_anom = np.radians(M_anom_deg)
    E = M_anom
    for _ in range(50):
        E = E - (E - e*np.sin(E) - M_anom) / (1 - e*np.cos(E))
    x_op = a * (np.cos(E) - e)
    y_op = a * np.sqrt(1 - e*e) * np.sin(E)
    r_op = a * (1 - e*np.cos(E))
    n = np.sqrt(mu / a**3)
    vx_op = -a * n * np.sin(E) / (1 - e*np.cos(E))
    vy_op = a * n * np.sqrt(1-e*e) * np.cos(E) / (1 - e*np.cos(E))
    r = np.array([x_op, y_op*np.cos(i), y_op*np.sin(i)])
    v = np.array([vx_op, vy_op*np.cos(i), vy_op*np.sin(i)])
    return r, v

def compute_forces(positions, masses):
    diff = positions[None,:,:] - positions[:,None,:]
    d2 = (diff*diff).sum(axis=2) + 1e-12
    d = np.sqrt(d2)
    inv_r3 = 1.0 / (d2 * d)
    np.fill_diagonal(inv_r3, 0.0)
    F = G_ASTRO * (masses[:,None,None] * masses[None,:,None] * diff * inv_r3[:,:,None]).sum(axis=1)
    return F

def run_nbody(positions, velocities, masses, total_time, dt, snapshot_dt):
    n_steps = int(total_time / dt)
    snap_every = max(1, int(snapshot_dt / dt))
    n_snap = n_steps // snap_every + 1
    pos_history = np.zeros((n_snap, len(masses), 3))
    times = np.zeros(n_snap)
    energies = np.zeros(n_snap)
    p = positions.copy(); v = velocities.copy()
    F = compute_forces(p, masses); a = F / masses[:,None]
    def energy(p, v, m):
        KE = 0.5 * (m * (v*v).sum(axis=1)).sum()
        PE = 0.0
        for i in range(len(m)):
            for j in range(i+1, len(m)):
                PE -= G_ASTRO * m[i]*m[j] / np.linalg.norm(p[i]-p[j])
        return KE + PE
    idx = 0
    times[idx] = 0; pos_history[idx] = p; energies[idx] = energy(p, v, masses); idx += 1
    for step in range(1, n_steps+1):
        p = p + v*dt + 0.5*a*dt*dt
        new_F = compute_forces(p, masses)
        new_a = new_F / masses[:,None]
        v = v + 0.5*(a+new_a)*dt
        a = new_a
        if step % snap_every == 0 and idx < n_snap:
            times[idx] = step*dt; pos_history[idx] = p
            energies[idx] = energy(p, v, masses); idx += 1
    return pos_history[:idx], times[:idx], energies[:idx]

def constellation_analysis(pos_history, times):
    T = len(pos_history); n = pos_history.shape[1]
    pairs = [(i,j) for i in range(n) for j in range(i+1, n)]
    rel_pos = np.zeros((T, len(pairs), 3))
    for p_idx, (i,j) in enumerate(pairs):
        rel_pos[:,p_idx,:] = pos_history[:,j,:] - pos_history[:,i,:]
    dt = times[1] - times[0]
    rel_vel = np.zeros_like(rel_pos)
    rel_vel[1:-1] = (rel_pos[2:] - rel_pos[:-2]) / (2*dt)
    rel_vel[0] = (rel_pos[1] - rel_pos[0]) / dt
    rel_vel[-1] = (rel_pos[-1] - rel_pos[-2]) / dt
    state = np.concatenate([rel_pos.reshape(T,-1), rel_vel.reshape(T,-1)], axis=1)
    state_c = state - state.mean(axis=0)
    _, S, _ = np.linalg.svd(state_c, full_matrices=False)
    var = S**2 / (S**2).sum()
    cum = np.cumsum(var)
    pr = (var.sum())**2 / (var**2).sum()
    pair_gaps = []
    for k in range(min(8, len(S)//2)):
        s1, s2 = S[2*k], S[2*k+1]
        gap = abs(s1-s2)/s1 if s1 > 1e-9 else 0
        pair_gaps.append(gap)
    return {
        'S': S, 'pair_gaps': pair_gaps, 'pr': pr,
        'eff90': np.searchsorted(cum, 0.90)+1,
        'eff95': np.searchsorted(cum, 0.95)+1,
    }

# ---------- Set up Jupiter ----------
mu_jup = G_ASTRO * (M_SUN + M_JUP)
r_jup, v_jup = keplerian_to_state(A_JUP, 0.0489, 1.30, mu_jup, M_anom_deg=0)

# ---------- Scan asteroid semi-major axes ----------
# Expected resonance locations:
# Resonance n:m means T_asteroid * n = T_jupiter * m, so a_ast = (m/n)^(2/3) * a_jup
RESONANCES = {
    '4:1': (1/4)**(2/3) * A_JUP,    # 2.064 AU
    '3:1': (1/3)**(2/3) * A_JUP,    # 2.501 AU
    '5:2': (2/5)**(2/3) * A_JUP,    # 2.824 AU
    '7:3': (3/7)**(2/3) * A_JUP,    # 2.957 AU
    '2:1': (1/2)**(2/3) * A_JUP,    # 3.278 AU
}

print(f"Jupiter:  a = {A_JUP:.3f} AU,  T = {T_JUP:.3f} yr")
print(f"Known Kirkwood gaps:")
for name, a in RESONANCES.items():
    print(f"  {name} resonance at a = {a:.3f} AU")
print()

# Sweep semi-major axis across the asteroid belt
a_values = np.arange(2.00, 3.40, 0.025)  # 56 asteroids
m_ast = 1e-12  # test particle mass

results = []
print(f"Running {len(a_values)} asteroid trajectories…")
start = wallclock.time()
for k, a_ast in enumerate(a_values):
    # Small starting eccentricity so we can detect chaos-driven excitation
    mu_ast = G_ASTRO * (M_SUN + m_ast)
    r_ast, v_ast = keplerian_to_state(a_ast, 0.05, 0.5, mu_ast, M_anom_deg=180)
    
    positions = np.array([[0,0,0], r_jup, r_ast])
    velocities = np.array([[0,0,0], v_jup, v_ast])
    masses = np.array([M_SUN, M_JUP, m_ast])
    
    # Run for ~150 Jupiter orbits (~1800 yr)
    pos_hist, times, energies = run_nbody(positions, velocities, masses,
                                           total_time=1800.0, dt=0.01, snapshot_dt=0.5)
    
    # Did the asteroid stay bound?
    r_ast_t = np.linalg.norm(pos_hist[:,2,:] - pos_hist[:,0,:], axis=1)
    r_min, r_max, r_mean = r_ast_t.min(), r_ast_t.max(), r_ast_t.mean()
    # Eccentricity rough estimate from max/min radial distance
    a_apparent = (r_min + r_max) / 2
    e_apparent = (r_max - r_min) / (r_max + r_min) if (r_max+r_min) > 0 else 1.0
    
    res = constellation_analysis(pos_hist, times)
    res['a_initial'] = a_ast
    res['r_mean'] = r_mean
    res['r_min'] = r_min
    res['r_max'] = r_max
    res['e_apparent'] = e_apparent
    res['ejected'] = r_max > 10 * a_ast  # rough escape criterion
    results.append(res)
    
    if (k+1) % 10 == 0:
        elapsed = wallclock.time() - start
        print(f"  {k+1}/{len(a_values)}  ({elapsed:.0f}s elapsed)")

elapsed = wallclock.time() - start
print(f"Done in {elapsed:.0f}s\n")

# ---------- Report ----------
print("=" * 80)
print("KIRKWOOD SCAN RESULTS")
print("=" * 80)
print(f"\n{'a_init':>8}  {'pair01':>8}  {'pair23':>8}  {'pair45':>8}  {'PR':>6}  "
      f"{'e_app':>6}  {'r_max':>7}  {'flag':>10}")
print("-" * 80)
for r in results:
    a = r['a_initial']
    # Flag asteroids near resonances
    closest_res = min(RESONANCES.items(), key=lambda kv: abs(kv[1]-a))
    near_res = abs(closest_res[1] - a) < 0.05
    flag = f"~{closest_res[0]}" if near_res else ""
    if r['ejected']: flag += " EJECT"
    
    print(f"  {a:>6.3f}  {r['pair_gaps'][0]*100:>7.2f}%  "
          f"{r['pair_gaps'][1]*100:>7.2f}%  {r['pair_gaps'][2]*100:>7.2f}%  "
          f"{r['pr']:>5.2f}  {r['e_apparent']:>5.3f}  "
          f"{r['r_max']:>6.2f}  {flag:>10}")

# Find peaks in pair01
pair01_vals = np.array([r['pair_gaps'][0] for r in results])
e_app_vals = np.array([r['e_apparent'] for r in results])

# Mark resonance locations
print("\n" + "=" * 80)
print("VALIDATION: do pair-gap PEAKS coincide with KIRKWOOD RESONANCES?")
print("=" * 80)
print()
print("Resonance     a_expected   pair01_local_max   eccentricity_local_max")
print("-" * 70)
for res_name, a_res in RESONANCES.items():
    # Find asteroids within ±0.05 AU of this resonance
    nearby_mask = np.abs(a_values - a_res) < 0.075
    if not nearby_mask.any():
        continue
    pair01_local = pair01_vals[nearby_mask].max() * 100
    e_local = e_app_vals[nearby_mask].max()
    # Compare to far-from-resonance baseline
    far_mask = ~np.any(np.abs(a_values[:,None] - np.array(list(RESONANCES.values()))[None,:]) < 0.075, axis=1)
    baseline = pair01_vals[far_mask].mean() * 100 if far_mask.any() else 0
    ratio = pair01_local / baseline if baseline > 0 else float('inf')
    print(f"  {res_name:8}    {a_res:6.3f}      {pair01_local:6.3f}%             {e_local:.4f}     (×{ratio:.1f} vs baseline)")

baseline_pair01 = pair01_vals[far_mask].mean() * 100
print(f"\nBaseline pair01 (non-resonant asteroids): {baseline_pair01:.3f}%")
print(f"Peak pair01 across all asteroids:         {pair01_vals.max()*100:.3f}%")

# Save data
np.savez('./kirkwood_scan.npz',
         a_values=a_values,
         pair01=pair01_vals,
         e_apparent=e_app_vals,
         resonances=list(RESONANCES.values()),
         resonance_names=list(RESONANCES.keys()))
print("\n✓ Saved as ./kirkwood_scan.npz")
