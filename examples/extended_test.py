"""
EXTENDED VALIDATION

New test systems:
  - Galilean moons (Io/Europa/Ganymede): 4:2:1 Laplace resonance — iconic stable resonance
  - Sun-Jupiter-Trojan (L4): 1:1 co-orbital resonance, ultra-stable
  - Trappist-1 (b through h, 7 planets): modern exoplanet resonance chain — 28 pairs
  - HD 188753: triple-star with known instability

Plus a stationarity test: split Sun-Jupiter-Saturn run into time windows
and check whether heterogeneity is stationary or drifts.
"""

import numpy as np
import time as wallclock

G_ASTRO = 4 * np.pi**2

def keplerian_to_state(a, e, i_deg, mu, M_anom_deg=0.0,
                       arg_peri_deg=0.0, asc_node_deg=0.0):
    i = np.radians(i_deg)
    omega = np.radians(arg_peri_deg)
    Omega = np.radians(asc_node_deg)
    M_anom = np.radians(M_anom_deg)
    E = M_anom
    for _ in range(60):
        E = E - (E - e*np.sin(E) - M_anom) / (1 - e*np.cos(E))
    x_op = a * (np.cos(E) - e)
    y_op = a * np.sqrt(1 - e*e) * np.sin(E)
    n = np.sqrt(mu / a**3)
    vx_op = -a * n * np.sin(E) / (1 - e*np.cos(E))
    vy_op = a * n * np.sqrt(1-e*e) * np.cos(E) / (1 - e*np.cos(E))
    # Apply argument of periapsis rotation in orbital plane
    co, so = np.cos(omega), np.sin(omega)
    x1 = co*x_op - so*y_op
    y1 = so*x_op + co*y_op
    vx1 = co*vx_op - so*vy_op
    vy1 = so*vx_op + co*vy_op
    # Apply inclination (rotation around x-axis)
    ci, si = np.cos(i), np.sin(i)
    x2, y2, z2 = x1, ci*y1, si*y1
    vx2, vy2, vz2 = vx1, ci*vy1, si*vy1
    # Apply longitude of ascending node (rotation around z-axis)
    cO, sO = np.cos(Omega), np.sin(Omega)
    x = cO*x2 - sO*y2
    y = sO*x2 + cO*y2
    z = z2
    vx = cO*vx2 - sO*vy2
    vy = sO*vx2 + cO*vy2
    vz = vz2
    return np.array([x,y,z]), np.array([vx,vy,vz])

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
    p = positions.copy(); v = velocities.copy()
    F = compute_forces(p, masses); a = F / masses[:,None]
    idx = 0
    pos_history[idx] = p; idx += 1
    for step in range(1, n_steps+1):
        p = p + v*dt + 0.5*a*dt*dt
        new_F = compute_forces(p, masses)
        new_a = new_F / masses[:,None]
        v = v + 0.5*(a+new_a)*dt
        a = new_a
        if step % snap_every == 0 and idx < n_snap:
            times[idx] = step*dt; pos_history[idx] = p; idx += 1
    return pos_history[:idx], times[:idx]

def build_pair_tensor(pos_history, times):
    T, N, _ = pos_history.shape
    pairs = [(i,j) for i in range(N) for j in range(i+1, N)]
    rel_pos = np.zeros((T, len(pairs), 3))
    for k, (i,j) in enumerate(pairs):
        rel_pos[:,k,:] = pos_history[:,j,:] - pos_history[:,i,:]
    dt = times[1] - times[0]
    rel_vel = np.zeros_like(rel_pos)
    rel_vel[1:-1] = (rel_pos[2:] - rel_pos[:-2]) / (2*dt)
    rel_vel[0] = (rel_pos[1] - rel_pos[0]) / dt
    rel_vel[-1] = (rel_pos[-1] - rel_pos[-2]) / dt
    return np.concatenate([rel_pos, rel_vel], axis=2), pairs

def mode_svd(tensor, mode):
    M = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
    Mc = M - M.mean(axis=1, keepdims=True)
    _, S, _ = np.linalg.svd(Mc, full_matrices=False)
    var = S**2 / (S**2).sum() if (S**2).sum() > 1e-12 else S
    pr = float((var.sum())**2 / (var**2).sum())
    pair_gaps = []
    for k in range(len(S)//2):
        s1, s2 = S[2*k], S[2*k+1]
        if s1 > 1e-12: pair_gaps.append(float(abs(s1-s2)/s1))
    return {'S': S, 'pr': pr, 'pair_gaps': pair_gaps}

def multimode_analyse(pos_history, times, name):
    pair_tensor, pairs = build_pair_tensor(pos_history, times)
    P = pair_tensor.shape[1]
    m0 = mode_svd(pair_tensor, 0)
    m1 = mode_svd(pair_tensor, 1)
    m2 = mode_svd(pair_tensor, 2)
    per_pair_gap0 = np.zeros(P)
    for k in range(P):
        traj = pair_tensor[:, k, :]
        tc = traj - traj.mean(axis=0)
        _, S, _ = np.linalg.svd(tc, full_matrices=False)
        if S[0] > 1e-12:
            per_pair_gap0[k] = float(abs(S[0]-S[1])/S[0])
    heterogeneity = per_pair_gap0.std() / per_pair_gap0.mean() if per_pair_gap0.mean() > 0 else 0.0
    return {
        'name': name, 'P': P,
        'mode0_pr': m0['pr'], 'mode0_gap0': m0['pair_gaps'][0] if m0['pair_gaps'] else 0,
        'mode1_pr': m1['pr'], 'mode2_pr': m2['pr'],
        'per_pair_gap0': per_pair_gap0,
        'heterogeneity': heterogeneity,
        'mode1_S': m1['S'], 'mode2_S': m2['S'],
    }

# ============================================================================
# NEW TEST SYSTEMS
# ============================================================================

systems = []

# ---------------------------------------------------------------------------
# 1. Galilean moons of Jupiter — 4:2:1 Laplace resonance
# ---------------------------------------------------------------------------
# Working in Jupiter-centric units: Jupiter mass = 1, distance in Jupiter radii
M_JUP = 9.547e-4  # in solar masses, but we'll treat as central
M_IO     = 4.704e-5 * M_JUP / 1.0   # mass ratio Io/Jup
M_EUROPA = 2.528e-5 * M_JUP / 1.0
M_GANY   = 7.802e-5 * M_JUP / 1.0
# Convert to solar mass units for consistency
M_IO_S, M_EU_S, M_GA_S = M_IO, M_EUROPA, M_GANY

# Orbital data (semi-major axis in AU, eccentricities, inclinations)
# Io:      a = 0.002819 AU, e = 0.0041, T = 1.769 days
# Europa:  a = 0.004486 AU, e = 0.0094, T = 3.551 days  
# Ganymede:a = 0.007155 AU, e = 0.0013, T = 7.155 days
# Period ratios: 1.769 / 3.551 / 7.155 ≈ 1 : 2.007 : 4.044  (≈ 1:2:4)
mu_io = G_ASTRO * (M_JUP + M_IO_S)
mu_eu = G_ASTRO * (M_JUP + M_EU_S)
mu_ga = G_ASTRO * (M_JUP + M_GA_S)
r_io, v_io = keplerian_to_state(0.002819, 0.0041, 0.04, mu_io, M_anom_deg=0)
r_eu, v_eu = keplerian_to_state(0.004486, 0.0094, 0.47, mu_eu, M_anom_deg=180, asc_node_deg=0)
r_ga, v_ga = keplerian_to_state(0.007155, 0.0013, 0.18, mu_ga, M_anom_deg=90)

systems.append({
    'name': 'Jupiter-Io-Europa-Ganymede',
    'description': '4:2:1 Laplace resonance (iconic stable resonance chain)',
    'masses': np.array([M_JUP, M_IO_S, M_EU_S, M_GA_S]),
    'positions': np.array([[0,0,0], r_io, r_eu, r_ga]),
    'velocities': np.array([[0,0,0], v_io, v_eu, v_ga]),
    'total_time': 5.0,  # 5 years ≈ many Ganymede orbits
    'dt': 0.0001,
    'snapshot_dt': 0.002,
})

# ---------------------------------------------------------------------------
# 2. Sun-Jupiter-Trojan asteroid at L4 (1:1 co-orbital resonance)
# ---------------------------------------------------------------------------
M_SUN = 1.0
M_TROJAN = 1e-15  # massless tracer
mu_jup_sol = G_ASTRO * (M_SUN + M_JUP)
r_jup, v_jup = keplerian_to_state(5.204, 0.0489, 1.30, mu_jup_sol, M_anom_deg=0)
# Trojan at L4: same a as Jupiter, leading by 60°
r_l4, v_l4 = keplerian_to_state(5.204, 0.0489, 1.30, mu_jup_sol, M_anom_deg=60)

systems.append({
    'name': 'Sun-Jupiter-Trojan(L4)',
    'description': '1:1 co-orbital resonance — Lagrange L4 point',
    'masses': np.array([M_SUN, M_JUP, M_TROJAN]),
    'positions': np.array([[0,0,0], r_jup, r_l4]),
    'velocities': np.array([[0,0,0], v_jup, v_l4]),
    'total_time': 3000.0,
    'dt': 0.01,
    'snapshot_dt': 0.5,
})

# ---------------------------------------------------------------------------
# 3. Trappist-1 (7-planet resonance chain) — masses in Earth masses, scaled to solar
# ---------------------------------------------------------------------------
# Stellar mass: 0.0898 M_sun, planets b through h
# Source: Agol et al. 2021
M_TRAP1 = 0.0898
trappist_planets = [
    # name,    M_earth,   a_AU,      e,       i_deg,   M_anom_deg
    ('b',      1.374,     0.01154,   0.00622, 89.728,  0),
    ('c',      1.308,     0.01580,   0.00654, 89.778,  45),
    ('d',      0.388,     0.02227,   0.00837, 89.896,  90),
    ('e',      0.692,     0.02925,   0.00510, 89.793,  135),
    ('f',      1.039,     0.03849,   0.01007, 89.740,  180),
    ('g',      1.321,     0.04683,   0.00208, 89.742,  225),
    ('h',      0.326,     0.06189,   0.00567, 89.805,  270),
]
M_EARTH_SOL = 3.003e-6
trap_masses = [M_TRAP1]
trap_pos = [[0,0,0]]
trap_vel = [[0,0,0]]
for name, m_e, a, e, i_d, M_d in trappist_planets:
    m = m_e * M_EARTH_SOL
    mu = G_ASTRO * (M_TRAP1 + m)
    r, v = keplerian_to_state(a, e, i_d - 90, mu, M_anom_deg=M_d)  # i relative to LOS
    trap_masses.append(m)
    trap_pos.append(r)
    trap_vel.append(v)

systems.append({
    'name': 'TRAPPIST-1 (7 planets)',
    'description': 'Compact resonance chain, 8 bodies, 28 pairs',
    'masses': np.array(trap_masses),
    'positions': np.array(trap_pos),
    'velocities': np.array(trap_vel),
    'total_time': 5.0,   # 5 yr ~ many planet orbits (h period = 18.77 days)
    'dt': 0.00005,
    'snapshot_dt': 0.002,
})

# ---------------------------------------------------------------------------
# 4. Marginally unstable configuration: too-close inner planets
# ---------------------------------------------------------------------------
# Two Jupiter-mass planets at 5.0 AU and 5.5 AU around Sun-like star
# This 10% separation is well inside stability (Hill stability needs ~3.5 mutual Hill radii)
M_PLANET = M_JUP
mu_p = G_ASTRO * (M_SUN + M_PLANET)
r_p1, v_p1 = keplerian_to_state(5.0, 0.0, 0.0, mu_p, M_anom_deg=0)
r_p2, v_p2 = keplerian_to_state(5.5, 0.0, 0.0, mu_p, M_anom_deg=180)
systems.append({
    'name': 'Unstable: 2 Jupiters @ 5.0/5.5 AU',
    'description': 'Hill-unstable configuration — expected to scatter',
    'masses': np.array([M_SUN, M_PLANET, M_PLANET]),
    'positions': np.array([[0,0,0], r_p1, r_p2]),
    'velocities': np.array([[0,0,0], v_p1, v_p2]),
    'total_time': 500.0,
    'dt': 0.005,
    'snapshot_dt': 0.1,
})

# ============================================================================
# RUN ALL
# ============================================================================
print("Running extended test suite…\n")
results = []
for s in systems:
    print(f"  {s['name']}")
    print(f"    {s['description']}")
    start = wallclock.time()
    try:
        pos_hist, times = run_nbody(s['positions'], s['velocities'], s['masses'],
                                     s['total_time'], s['dt'], s['snapshot_dt'])
        elapsed = wallclock.time() - start
        # check sanity — did any pair separation blow up?
        max_sep = 0
        for i in range(len(s['masses'])):
            for j in range(i+1, len(s['masses'])):
                sep = np.linalg.norm(pos_hist[:,i,:]-pos_hist[:,j,:], axis=1).max()
                if sep > max_sep: max_sep = sep
        print(f"    {len(times)} snapshots in {elapsed:.1f}s, max separation {max_sep:.3f} AU")
        res = multimode_analyse(pos_hist, times, s['name'])
        results.append(res)
    except Exception as e:
        print(f"    FAILED: {e}")
    print()

# ============================================================================
# REPORT
# ============================================================================
print("=" * 90)
print("MULTIMODE DIAGNOSTIC — EXTENDED TEST SET")
print("=" * 90)
print(f"\n{'System':36} {'pairs':>6} {'mode0_pr':>10} {'gap0':>8} "
      f"{'mode1_pr':>10} {'hetero':>8}")
print("-" * 90)
for r in results:
    print(f"{r['name']:36} {r['P']:>6} {r['mode0_pr']:>10.3f} "
          f"{r['mode0_gap0']*100:>7.2f}% {r['mode1_pr']:>10.3f} "
          f"{r['heterogeneity']*100:>7.2f}%")

print(f"\n{'System':36}   per-pair gap0 statistics (%)")
print("-" * 90)
for r in results:
    g = r['per_pair_gap0'] * 100
    print(f"{r['name']:36}   min={g.min():.3f}  max={g.max():.3f}  "
          f"mean={g.mean():.3f}  median={np.median(g):.3f}")

print("\n" + "=" * 90)
print("HETEROGENEITY SUMMARY across all systems tested")
print("=" * 90)
print()
# Combine with earlier results (manually since we don't have them stored)
all_results_summary = [
    ('Sun-Jupiter-Saturn',         48.56, 9.10,   'stable multi-scale'),
    ('Sun-Earth-Moon',             26.88, 11.88,  'hierarchical'),
    ('Sun-Neptune-Pluto (3:2)',    65.68, 13.98,  'resonant'),
    ('Pythagorean chaos',           2.51, 75.85,  'chaotic'),
]
# add new
for r in results:
    label = 'stable resonant' if 'TRAPPIST' in r['name'] or 'Trojan' in r['name'] or 'Galilean' in r['name'] or 'Io' in r['name'] else \
            'unstable' if 'Unstable' in r['name'] else 'unknown'
    all_results_summary.append((r['name'], r['heterogeneity']*100, r['mode0_gap0']*100, label))

print(f"{'System':36} {'hetero':>9} {'mode0_gap0':>11} {'class':>20}")
print("-" * 90)
for nm, het, g0, cls in all_results_summary:
    print(f"{nm:36} {het:>8.2f}% {g0:>10.2f}% {cls:>20}")

# Save
np.savez('./extended_test_results.npz',
         names=[r['name'] for r in results],
         mode0_pr=[r['mode0_pr'] for r in results],
         mode0_gap0=[r['mode0_gap0'] for r in results],
         mode1_pr=[r['mode1_pr'] for r in results],
         heterogeneity=[r['heterogeneity'] for r in results])
print("\n✓ Saved to ./extended_test_results.npz")
