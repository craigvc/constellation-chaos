"""
Two quick follow-ups:
1. Which TRAPPIST-1 pair is the outlier with 8% pair_gap?
2. Stationarity check: is per-pair gap0 stationary in sliding windows?
"""

import numpy as np
import time as wallclock

G_ASTRO = 4 * np.pi**2

def keplerian_to_state(a, e, i_deg, mu, M_anom_deg=0.0,
                       arg_peri_deg=0.0, asc_node_deg=0.0):
    i = np.radians(i_deg); omega = np.radians(arg_peri_deg); Omega = np.radians(asc_node_deg)
    M_anom = np.radians(M_anom_deg)
    E = M_anom
    for _ in range(60):
        E = E - (E - e*np.sin(E) - M_anom) / (1 - e*np.cos(E))
    x_op = a * (np.cos(E) - e); y_op = a * np.sqrt(1 - e*e) * np.sin(E)
    n = np.sqrt(mu / a**3)
    vx_op = -a * n * np.sin(E) / (1 - e*np.cos(E))
    vy_op = a * n * np.sqrt(1-e*e) * np.cos(E) / (1 - e*np.cos(E))
    co, so = np.cos(omega), np.sin(omega)
    x1, y1 = co*x_op - so*y_op, so*x_op + co*y_op
    vx1, vy1 = co*vx_op - so*vy_op, so*vx_op + co*vy_op
    ci, si = np.cos(i), np.sin(i)
    x2, y2, z2 = x1, ci*y1, si*y1
    vx2, vy2, vz2 = vx1, ci*vy1, si*vy1
    cO, sO = np.cos(Omega), np.sin(Omega)
    return (np.array([cO*x2 - sO*y2, sO*x2 + cO*y2, z2]),
            np.array([cO*vx2 - sO*vy2, sO*vx2 + cO*vy2, vz2]))

def compute_forces(positions, masses):
    diff = positions[None,:,:] - positions[:,None,:]
    d2 = (diff*diff).sum(axis=2) + 1e-12
    d = np.sqrt(d2)
    inv_r3 = 1.0/(d2*d); np.fill_diagonal(inv_r3, 0.0)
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

def per_pair_gaps(pos_history, times):
    T, N, _ = pos_history.shape
    pairs = [(i,j) for i in range(N) for j in range(i+1, N)]
    dt = times[1] - times[0]
    gaps = []
    for (i,j) in pairs:
        pos = pos_history[:,j,:] - pos_history[:,i,:]
        vel = np.zeros_like(pos)
        vel[1:-1] = (pos[2:] - pos[:-2])/(2*dt)
        vel[0] = (pos[1]-pos[0])/dt; vel[-1] = (pos[-1]-pos[-2])/dt
        traj = np.concatenate([pos, vel], axis=1)
        tc = traj - traj.mean(axis=0)
        _, S, _ = np.linalg.svd(tc, full_matrices=False)
        gap = abs(S[0]-S[1])/S[0] if S[0]>1e-12 else 0
        gaps.append((i, j, gap, S[0], S[1]))
    return gaps, pairs

# ============================================================================
# 1. TRAPPIST-1 — which pair is the outlier?
# ============================================================================
print("=" * 80)
print("TRAPPIST-1: identify the outlier pair")
print("=" * 80)

M_SUN = 1.0
M_EARTH_SOL = 3.003e-6
M_TRAP1 = 0.0898
planets = [
    ('TRAPPIST-1', M_TRAP1,   None, None, None, None),
    ('b',          1.374,     0.01154, 0.00622, 89.728, 0),
    ('c',          1.308,     0.01580, 0.00654, 89.778, 45),
    ('d',          0.388,     0.02227, 0.00837, 89.896, 90),
    ('e',          0.692,     0.02925, 0.00510, 89.793, 135),
    ('f',          1.039,     0.03849, 0.01007, 89.740, 180),
    ('g',          1.321,     0.04683, 0.00208, 89.742, 225),
    ('h',          0.326,     0.06189, 0.00567, 89.805, 270),
]
trap_masses = [M_TRAP1]
trap_pos = [[0,0,0]]
trap_vel = [[0,0,0]]
labels = ['Star']
for name, m_e, a, e, i_d, M_d in planets[1:]:
    m = m_e * M_EARTH_SOL
    mu = G_ASTRO * (M_TRAP1 + m)
    r, v = keplerian_to_state(a, e, i_d - 90, mu, M_anom_deg=M_d)
    trap_masses.append(m); trap_pos.append(r); trap_vel.append(v)
    labels.append(name)

trap_masses = np.array(trap_masses)
print(f"Running TRAPPIST-1…")
pos_hist, times = run_nbody(np.array(trap_pos), np.array(trap_vel), trap_masses,
                            total_time=5.0, dt=0.00005, snapshot_dt=0.002)
print(f"  {len(times)} snapshots\n")

gaps, pairs = per_pair_gaps(pos_hist, times)
# Sort by gap descending
gaps_sorted = sorted(gaps, key=lambda x: -x[2])

print(f"{'Pair':20} {'gap0':>9}  {'σ₀':>10}  {'σ₁':>10}")
print("-" * 60)
for (i, j, gap, s0, s1) in gaps_sorted:
    name = f"{labels[i]} ↔ {labels[j]}"
    flag = "  ← OUTLIER" if gap > 0.02 else ""
    print(f"{name:20} {gap*100:>8.3f}% {s0:>10.4f} {s1:>10.4f}{flag}")

# ============================================================================
# 2. Stationarity check on Sun-Jupiter-Saturn
# ============================================================================
print()
print("=" * 80)
print("STATIONARITY CHECK — does per-pair gap0 drift over time?")
print("=" * 80)

M_JUP = 9.547e-4
M_SAT = 2.858e-4
mu_jup = G_ASTRO * (M_SUN + M_JUP)
mu_sat = G_ASTRO * (M_SUN + M_SAT)
r_j, v_j = keplerian_to_state(5.204, 0.0489, 1.30, mu_jup, M_anom_deg=20)
r_s, v_s = keplerian_to_state(9.583, 0.0565, 2.49, mu_sat, M_anom_deg=317)

print("\nRunning Sun-Jupiter-Saturn for 10,000 years (~340 Saturn orbits)…")
pos_hist, times = run_nbody(
    np.array([[0,0,0], r_j, r_s]),
    np.array([[0,0,0], v_j, v_s]),
    np.array([M_SUN, M_JUP, M_SAT]),
    total_time=10000.0, dt=0.02, snapshot_dt=1.0)
print(f"  {len(times)} snapshots\n")

# Compute per-pair gap0 in sliding windows
WINDOW = 1000        # 1000 snapshots = 1000 yr
STEP = 200           # 200 yr steps
n_w = (len(times) - WINDOW) // STEP

print(f"Sliding window analysis: {n_w} windows × {WINDOW} snapshots each")
print(f"\n{'t_mid (yr)':>12} {'Sun-Jup gap':>13} {'Sun-Sat gap':>13} {'Jup-Sat gap':>13}")
print("-" * 60)

drift_data = []
for wi in range(n_w):
    w_start = wi * STEP
    w_end = w_start + WINDOW
    sub_pos = pos_hist[w_start:w_end]
    sub_times = times[w_start:w_end]
    gaps, _ = per_pair_gaps(sub_pos, sub_times)
    t_mid = sub_times[len(sub_times)//2]
    drift_data.append((t_mid, gaps[0][2], gaps[1][2], gaps[2][2]))

# Print a subset
sample_idx = np.linspace(0, len(drift_data)-1, 12).astype(int)
for idx in sample_idx:
    t_mid, g01, g02, g12 = drift_data[idx]
    print(f"{t_mid:>12.1f} {g01*100:>12.4f}% {g02*100:>12.4f}% {g12*100:>12.4f}%")

# Linear drift
drift_data = np.array(drift_data)
t_arr = drift_data[:,0]
print("\nLinear drift over 10,000 yr:")
for i, name in enumerate(['Sun-Jup', 'Sun-Sat', 'Jup-Sat']):
    y = drift_data[:, i+1]
    slope, intercept = np.polyfit(t_arr, y, 1)
    cum_change = slope * (t_arr[-1] - t_arr[0])
    rel_change = cum_change / y.mean() * 100 if y.mean() > 0 else 0
    print(f"  {name:10}  slope={slope:+.2e}/yr  cumulative={cum_change*100:+.5f}%  ({rel_change:+.2f}% of mean)")

print()
print("Statistics over sliding windows:")
for i, name in enumerate(['Sun-Jup', 'Sun-Sat', 'Jup-Sat']):
    y = drift_data[:, i+1]
    print(f"  {name:10}  mean={y.mean()*100:.4f}%  σ={y.std()*100:.4f}%  "
          f"σ/mean={y.std()/y.mean()*100:.2f}%")

print()
print("Conclusion:")
print("  If σ/mean is small (<10%), per-pair gap is stationary over 10kyr.")
print("  If linear drift is large, the orbital structure is secular-drifting.")

np.savez('./stationarity.npz', drift_data=drift_data,
         labels=labels[:len(labels)])
