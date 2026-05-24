"""
TESTING THE PAIR-GAP DIAGNOSTIC ON REAL ORBITAL SYSTEMS

Real systems, real masses, real orbital elements, astronomical units.
G = 4π² AU³ / (M_sun · yr²) when using AU, year, M_sun units.

Systems tested:
  1. Sun-Jupiter-Saturn        — classic, near 5:2 resonance, very stable
  2. Sun-Earth-Mars            — close, no resonance, perturbative
  3. Sun-Neptune-Pluto         — 3:2 mean motion resonance, Pluto eccentric+inclined
  4. Sun-Jupiter-Trojan(L4)    — Lagrange point, ultra-stable
  5. Three-body chaotic control — comparable masses, no Sun-dominance
"""

import numpy as np
import time as wallclock

# Units: AU, years, solar masses
G_ASTRO = 4 * np.pi**2   # in AU³ / (M_sun · yr²)

def vec(x, y, z=0.0):
    return np.array([x, y, z], dtype=float)

def keplerian_to_state(a, e, i_deg, mu, M_anom_deg=0.0):
    """
    Convert Keplerian orbital elements to position and velocity vectors.
    Returns (r, v) in the orbital plane tilted by inclination i.
    Uses argument of periapsis = 0, longitude of ascending node = 0 for simplicity.
    
    a: semi-major axis (AU)
    e: eccentricity (0 = circular)
    i_deg: inclination (degrees)
    mu: G*(M_central + m_body)
    M_anom_deg: mean anomaly (degrees) — starting position along orbit
    """
    i = np.radians(i_deg)
    M_anom = np.radians(M_anom_deg)
    
    # Solve Kepler's equation: M = E - e·sin(E) for eccentric anomaly E
    E = M_anom
    for _ in range(50):
        E = E - (E - e*np.sin(E) - M_anom) / (1 - e*np.cos(E))
    
    # Position in orbital plane (x = perihelion direction)
    x_op = a * (np.cos(E) - e)
    y_op = a * np.sqrt(1 - e*e) * np.sin(E)
    
    # Velocity in orbital plane
    r_op = a * (1 - e*np.cos(E))
    n = np.sqrt(mu / a**3)   # mean motion
    vx_op = -a * n * np.sin(E) / (1 - e*np.cos(E))
    vy_op = a * n * np.sqrt(1-e*e) * np.cos(E) / (1 - e*np.cos(E))
    
    # Tilt by inclination around x-axis
    r = vec(x_op, y_op*np.cos(i), y_op*np.sin(i))
    v = vec(vx_op, vy_op*np.cos(i), vy_op*np.sin(i))
    return r, v

# ---------- Generalized N-body simulator ----------
def compute_forces_general(positions, masses):
    """Forces on each body from all others. Vectorized."""
    n = len(masses)
    diff = positions[None, :, :] - positions[:, None, :]   # (n, n, 3)
    d2 = (diff*diff).sum(axis=2) + 1e-12                   # (n, n)
    d = np.sqrt(d2)
    inv_r3 = 1.0 / (d2 * d)
    np.fill_diagonal(inv_r3, 0.0)
    # Force on i from j: G * m_i * m_j * (r_j - r_i) / |r|³
    F = G_ASTRO * (masses[:, None, None] * masses[None, :, None] * diff * inv_r3[:, :, None]).sum(axis=1)
    return F

def run_nbody(positions, velocities, masses, total_time, dt, snapshot_dt):
    """Velocity Verlet integration. Returns position history and time array."""
    n_bodies = len(masses)
    n_steps = int(total_time / dt)
    snap_every = max(1, int(snapshot_dt / dt))
    n_snap = n_steps // snap_every + 1
    
    pos_history = np.zeros((n_snap, n_bodies, 3))
    times = np.zeros(n_snap)
    energies = np.zeros(n_snap)
    
    p = positions.copy(); v = velocities.copy()
    F = compute_forces_general(p, masses)
    a = F / masses[:, None]
    
    def energy(p, v, m):
        KE = 0.5 * (m * (v*v).sum(axis=1)).sum()
        PE = 0.0
        for i in range(len(m)):
            for j in range(i+1, len(m)):
                PE -= G_ASTRO * m[i]*m[j] / np.linalg.norm(p[i]-p[j])
        return KE + PE
    
    idx = 0
    times[idx] = 0
    pos_history[idx] = p
    energies[idx] = energy(p, v, masses)
    idx += 1
    
    for step in range(1, n_steps+1):
        p = p + v*dt + 0.5*a*dt*dt
        new_F = compute_forces_general(p, masses)
        new_a = new_F / masses[:, None]
        v = v + 0.5*(a + new_a)*dt
        a = new_a
        if step % snap_every == 0 and idx < n_snap:
            times[idx] = step*dt
            pos_history[idx] = p
            energies[idx] = energy(p, v, masses)
            idx += 1
    
    return pos_history[:idx], times[:idx], energies[:idx]

def constellation_analysis(pos_history, times):
    """
    Build the relative-position 4D tensor for all pairs, do PCA,
    return pair-gap diagnostic and effective dimensionality.
    """
    T = len(pos_history)
    n = pos_history.shape[1]
    
    # Build all pairwise relative position vectors: pair (i,j) for i<j → n*(n-1)/2 pairs
    pairs = [(i,j) for i in range(n) for j in range(i+1, n)]
    n_pairs = len(pairs)
    rel_pos = np.zeros((T, n_pairs, 3))
    for p_idx, (i, j) in enumerate(pairs):
        rel_pos[:, p_idx, :] = pos_history[:, j, :] - pos_history[:, i, :]
    
    # Velocities by central difference
    dt = times[1] - times[0]
    rel_vel = np.zeros_like(rel_pos)
    rel_vel[1:-1] = (rel_pos[2:] - rel_pos[:-2]) / (2*dt)
    rel_vel[0] = (rel_pos[1] - rel_pos[0]) / dt
    rel_vel[-1] = (rel_pos[-1] - rel_pos[-2]) / dt
    
    # Stack into state vector: (T, n_pairs*6)
    state = np.concatenate([rel_pos.reshape(T, -1), rel_vel.reshape(T, -1)], axis=1)
    state_c = state - state.mean(axis=0)
    
    # SVD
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
        'S': S, 'var': var, 'cum': cum, 'pr': pr,
        'eff90': np.searchsorted(cum, 0.90)+1,
        'eff95': np.searchsorted(cum, 0.95)+1,
        'eff99': np.searchsorted(cum, 0.99)+1,
        'pair_gaps': pair_gaps,
        'n_pairs': n_pairs,
        'state_dim': state.shape[1],
    }

# ============================================================
#  REAL ORBITAL SYSTEMS
# ============================================================

# Solar masses
M_SUN = 1.0
M_JUP = 9.547e-4
M_SAT = 2.858e-4
M_NEP = 5.149e-5
M_PLU = 6.58e-9
M_EAR = 3.003e-6
M_MAR = 3.227e-7
M_MOON = 3.694e-8

systems = []

# ---------- 1. Sun-Jupiter-Saturn ----------
# Real elements: a_jup=5.204, e=0.0489, i=1.30°, T=11.86 yr
#                a_sat=9.583, e=0.0565, i=2.49°, T=29.46 yr
mu_jup = G_ASTRO * (M_SUN + M_JUP)
mu_sat = G_ASTRO * (M_SUN + M_SAT)
r_j, v_j = keplerian_to_state(5.204, 0.0489, 1.30, mu_jup, M_anom_deg=20)
r_s, v_s = keplerian_to_state(9.583, 0.0565, 2.49, mu_sat, M_anom_deg=317)

systems.append({
    'name': 'Sun-Jupiter-Saturn',
    'masses': np.array([M_SUN, M_JUP, M_SAT]),
    'positions': np.array([[0,0,0], r_j, r_s]),
    'velocities': np.array([[0,0,0], v_j, v_s]),
    'total_time': 3000.0,    # ~100 Saturn orbits
    'dt': 0.01,
    'snapshot_dt': 0.5,
    'description': 'Classic test bed, near 5:2 mean-motion resonance, very stable',
})

# ---------- 2. Sun-Earth-Mars ----------
# a_ear=1.000, e=0.0167, i=0°, T=1.00 yr
# a_mar=1.524, e=0.0934, i=1.85°, T=1.88 yr
mu_ear = G_ASTRO * (M_SUN + M_EAR)
mu_mar = G_ASTRO * (M_SUN + M_MAR)
r_e, v_e = keplerian_to_state(1.000, 0.0167, 0.0, mu_ear, M_anom_deg=358)
r_m, v_m = keplerian_to_state(1.524, 0.0934, 1.85, mu_mar, M_anom_deg=19)

systems.append({
    'name': 'Sun-Earth-Mars',
    'masses': np.array([M_SUN, M_EAR, M_MAR]),
    'positions': np.array([[0,0,0], r_e, r_m]),
    'velocities': np.array([[0,0,0], v_e, v_m]),
    'total_time': 300.0,     # ~160 Mars orbits
    'dt': 0.001,
    'snapshot_dt': 0.05,
    'description': 'Closely-spaced inner planets, no resonance',
})

# ---------- 3. Sun-Neptune-Pluto (3:2 resonance) ----------
# a_nep=30.07, e=0.00859, i=1.77°, T=164.79 yr
# a_plu=39.48, e=0.2488, i=17.16°, T=247.94 yr
mu_nep = G_ASTRO * (M_SUN + M_NEP)
mu_plu = G_ASTRO * (M_SUN + M_PLU)
r_n, v_n = keplerian_to_state(30.07, 0.00859, 1.77, mu_nep, M_anom_deg=259)
r_p, v_p = keplerian_to_state(39.48, 0.2488, 17.16, mu_plu, M_anom_deg=14)

systems.append({
    'name': 'Sun-Neptune-Pluto',
    'masses': np.array([M_SUN, M_NEP, M_PLU]),
    'positions': np.array([[0,0,0], r_n, r_p]),
    'velocities': np.array([[0,0,0], v_n, v_p]),
    'total_time': 25000.0,   # ~100 Pluto orbits
    'dt': 0.1,
    'snapshot_dt': 5.0,
    'description': '3:2 mean motion resonance, Pluto eccentric+inclined',
})

# ---------- 4. Sun-Earth-Moon (hierarchical) ----------
# Moon orbits Earth at ~0.00257 AU with period ~0.0748 yr
# Earth orbits Sun at 1 AU
r_e2, v_e2 = keplerian_to_state(1.000, 0.0167, 0.0, mu_ear, M_anom_deg=0)
mu_em = G_ASTRO * (M_EAR + M_MOON)
r_moon_local, v_moon_local = keplerian_to_state(0.00257, 0.0549, 5.145, mu_em, M_anom_deg=0)
# Place moon relative to earth
r_moon = r_e2 + r_moon_local
v_moon = v_e2 + v_moon_local

systems.append({
    'name': 'Sun-Earth-Moon',
    'masses': np.array([M_SUN, M_EAR, M_MOON]),
    'positions': np.array([[0,0,0], r_e2, r_moon]),
    'velocities': np.array([[0,0,0], v_e2, v_moon]),
    'total_time': 50.0,      # 50 years, ~670 lunar months
    'dt': 0.0005,
    'snapshot_dt': 0.02,
    'description': 'Hierarchical: Moon orbits Earth, Earth orbits Sun',
})

# ---------- 5. Three-body chaotic control: comparable masses ----------
# Three stars of equal mass, mildly perturbative configuration
# Burrau's Pythagorean problem scaled to AU/year units
# Masses 3, 4, 5 solar; positions in 3-4-5 triangle, starting from rest
systems.append({
    'name': 'Pythagorean 3-body chaos',
    'masses': np.array([3.0, 4.0, 5.0]),
    'positions': np.array([[1.0, 3.0, 0.0],
                           [-2.0, -1.0, 0.0],
                           [1.0, -1.0, 0.0]]),
    'velocities': np.zeros((3, 3)),
    'total_time': 10.0,       # short: chaos develops quickly
    'dt': 0.0001,
    'snapshot_dt': 0.005,
    'description': 'Classical chaotic 3-body (Burrau\'s Pythagorean problem)',
})

# ============================================================
#  RUN ALL SYSTEMS
# ============================================================
results = []
for sys in systems:
    print(f"\n{'=' * 78}")
    print(f"SYSTEM: {sys['name']}")
    print(f"  {sys['description']}")
    print(f"  Bodies: {len(sys['masses'])}, masses = {sys['masses']}")
    print(f"  Total time: {sys['total_time']} yr, dt: {sys['dt']} yr")
    print(f"{'=' * 78}")
    
    start = wallclock.time()
    pos_history, times, energies = run_nbody(
        sys['positions'], sys['velocities'], sys['masses'],
        sys['total_time'], sys['dt'], sys['snapshot_dt']
    )
    elapsed = wallclock.time() - start
    print(f"  Run: {len(times)} snapshots in {elapsed:.1f}s")
    print(f"  Energy drift: {(energies[-1]-energies[0])/abs(energies[0])*100:+.4f}%  "
          f"(max {(energies.max()-energies[0])/abs(energies[0])*100:+.4f}%)")
    
    # Body separations (sanity check)
    n = len(sys['masses'])
    for i in range(n):
        for j in range(i+1, n):
            dists = np.linalg.norm(pos_history[:, j, :] - pos_history[:, i, :], axis=1)
            print(f"  Body{i}↔Body{j}:  mean {dists.mean():.4f}  range [{dists.min():.4f}, {dists.max():.4f}] AU")
    
    # Constellation analysis
    res = constellation_analysis(pos_history, times)
    res['name'] = sys['name']
    res['energy_drift'] = (energies[-1]-energies[0])/abs(energies[0])
    results.append(res)
    
    print(f"\n  CONSTELLATION ANALYSIS:")
    print(f"    Pairs: {res['n_pairs']}    State dim: {res['state_dim']}")
    print(f"    Effective dim (95% var): {res['eff95']}")
    print(f"    Participation ratio:     {res['pr']:.3f}")
    print(f"    Pair gaps (PC0↔1, 2↔3, 4↔5, 6↔7):  "
          + ",  ".join(f"{g*100:5.2f}%" for g in res['pair_gaps'][:4]))
    print(f"    Top 8 singular values: " + 
          ", ".join(f"{s:.2e}" for s in res['S'][:8]))

# ============================================================
#  COMPARISON TABLE
# ============================================================
print(f"\n{'=' * 78}")
print("PAIR-GAP DIAGNOSTIC — COMPARATIVE TABLE")
print(f"{'=' * 78}")
print()
print(f"{'System':30}  {'eff95':>6}  {'PR':>6}  {'pair01':>8}  {'pair23':>8}  {'pair45':>8}  {'pair67':>8}")
print("-" * 78)
for res in results:
    pg = res['pair_gaps']
    row = f"{res['name']:30}  {res['eff95']:>6}  {res['pr']:>6.2f}  "
    for k in range(4):
        if k < len(pg):
            row += f"{pg[k]*100:>7.2f}%"
        else:
            row += f"{'-':>8}"
    print(row)

print()
print("INTERPRETATION:")
print("  - Stable, organized systems: tight pair gaps (low %), pairs near-degenerate")
print("  - Chaotic systems: pair gap blows up, single dominant PC")
print("  - Resonant systems: should show very tight pairs")

# Save
np.savez('./real_systems.npz',
         **{f"{r['name'].replace(' ','_').replace('-','_')}_S": r['S'] for r in results})
print("\n✓ Saved as ./real_systems.npz")
