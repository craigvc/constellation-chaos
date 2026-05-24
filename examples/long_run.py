"""
LONG RUN — what happens over many orbits?

Run case A (light, stable orbits) for 6000 time units:
  - 30+ full orbits of the outermost body (period 196)
  - 477 reference frame rotations (period 12.566)
  - 120 sliding analysis windows of 50 units each
  
Vectorized force calc for speed. Then track:
  - Effective dimensionality in each window over time
  - PC pairing fidelity over time (the chaos diagnostic)
  - Secular drift in orbital parameters
  - Constellation centroid evolution
"""

import numpy as np
import time as wallclock

G = 1.0
DT = 0.005
TOTAL_TIME = 6000.0
STEPS = int(TOTAL_TIME / DT)        # 1.2M steps
SNAPSHOT_INTERVAL = 40              # snapshot every 40 steps → 30,000 snapshots, log_dt=0.2

REF_RADIUS = 3.0
REF_OMEGA = 0.5
REF_PERIOD = 2 * np.pi / REF_OMEGA

angles = np.array([0.0, 2*np.pi/3, 4*np.pi/3])
REF_LOCAL = np.column_stack([REF_RADIUS*np.cos(angles), REF_RADIUS*np.sin(angles), np.zeros(3)])
TILT_AXIS = np.array([0.2, 0.15, 1.0]); TILT_AXIS /= np.linalg.norm(TILT_AXIS)
REF_MASSES = np.array([2.0, 2.0, 2.0])
M_REF_TOTAL = REF_MASSES.sum()

def rotmat(axis, angle):
    a = np.cos(angle/2.0); b,c,d = -axis*np.sin(angle/2.0)
    aa,bb,cc,dd = a*a,b*b,c*c,d*d
    bc,ad,ac,ab,bd,cd = b*c,a*d,a*c,a*b,b*d,c*d
    return np.array([[aa+bb-cc-dd,2*(bc+ad),2*(bd-ac)],
                     [2*(bc-ad),aa+cc-bb-dd,2*(cd+ab)],
                     [2*(bd+ac),2*(cd-ab),aa+dd-bb-cc]])

def ref_pos(t):
    R = rotmat(TILT_AXIS, REF_OMEGA*t)
    return REF_LOCAL @ R.T

TEST_MASSES = np.array([0.01, 0.01, 0.01])
r_list = [10.0, 14.0, 18.0]
v_list = [np.sqrt(G*M_REF_TOTAL/r) for r in r_list]

# ---------- VECTORIZED force computation ----------
def forces_vec(test_p, ref_p):
    """Vectorized: forces on all test bodies from refs + each other."""
    # Test-Ref: shape (3 test, 3 ref, 3 xyz)
    diff_tr = ref_p[None,:,:] - test_p[:,None,:]      # (3,3,3)
    d2_tr = (diff_tr*diff_tr).sum(axis=2) + 0.01       # (3,3)
    d_tr = np.sqrt(d2_tr)                              # (3,3)
    inv_tr = 1.0 / (d2_tr * d_tr)                      # (3,3)
    f_tr = G * TEST_MASSES[:,None,None] * REF_MASSES[None,:,None] * diff_tr * inv_tr[:,:,None]
    F = f_tr.sum(axis=1)                               # (3, 3)
    # Test-Test
    diff_tt = test_p[None,:,:] - test_p[:,None,:]      # (3,3,3)
    d2_tt = (diff_tt*diff_tt).sum(axis=2) + 0.01       # (3,3)
    d_tt = np.sqrt(d2_tt)
    inv_tt = 1.0 / (d2_tt * d_tt)
    np.fill_diagonal(inv_tt, 0.0)
    f_tt = G * TEST_MASSES[:,None,None] * TEST_MASSES[None,:,None] * diff_tt * inv_tt[:,:,None]
    F += f_tt.sum(axis=1)
    return F

# ---------- Initial conditions ----------
test_pos = np.array([[r_list[0],0,0],[0,r_list[1],0],[0,0,r_list[2]]], dtype=float)
test_vel = np.array([[0,v_list[0],0],[0,0,v_list[1]],[v_list[2],0,0]], dtype=float)

T_kepler = [2*np.pi*np.sqrt(r**3/M_REF_TOTAL) for r in r_list]
print(f"Long run: {TOTAL_TIME} time units")
print(f"  Kepler periods: {T_kepler[0]:.2f} / {T_kepler[1]:.2f} / {T_kepler[2]:.2f}")
print(f"  Reference period: {REF_PERIOD:.2f}")
print(f"  Orbits: {TOTAL_TIME/T_kepler[0]:.1f} / {TOTAL_TIME/T_kepler[1]:.1f} / {TOTAL_TIME/T_kepler[2]:.1f}")
print(f"  Reference rotations: {TOTAL_TIME/REF_PERIOD:.1f}")
print(f"  Steps: {STEPS:,}\n")

# ---------- Storage ----------
n_snap = STEPS // SNAPSHOT_INTERVAL + 1
rel_pos_4d = np.zeros((n_snap, 3, 3, 3), dtype=np.float32)
energies = np.zeros(n_snap)
times = np.zeros(n_snap)

def compute_energy(test_p, test_v, rp):
    KE = 0.5 * (TEST_MASSES * (test_v*test_v).sum(axis=1)).sum()
    PE = 0.0
    for i in range(3):
        for j in range(3):
            PE -= G*TEST_MASSES[i]*REF_MASSES[j]/np.linalg.norm(test_p[i]-rp[j])
    for i in range(3):
        for j in range(i+1, 3):
            PE -= G*TEST_MASSES[i]*TEST_MASSES[j]/np.linalg.norm(test_p[i]-test_p[j])
    return KE + PE

# ---------- Velocity Verlet ----------
t = 0.0
rp = ref_pos(t)
F = forces_vec(test_pos, rp)
accel = F / TEST_MASSES[:, None]
idx = 0
times[idx] = t
rel_pos_4d[idx] = (test_pos[:, None, :] - rp[None, :, :]).astype(np.float32)
energies[idx] = compute_energy(test_pos, test_vel, rp)
idx += 1

start = wallclock.time()
print("Running…")
for step in range(1, STEPS+1):
    test_pos = test_pos + test_vel*DT + 0.5*accel*DT*DT
    t = step*DT
    rp = ref_pos(t)
    new_F = forces_vec(test_pos, rp)
    new_accel = new_F / TEST_MASSES[:, None]
    test_vel = test_vel + 0.5*(accel + new_accel)*DT
    accel = new_accel

    if step % SNAPSHOT_INTERVAL == 0 and idx < n_snap:
        times[idx] = t
        rel_pos_4d[idx] = (test_pos[:, None, :] - rp[None, :, :]).astype(np.float32)
        energies[idx] = compute_energy(test_pos, test_vel, rp)
        idx += 1

    if step % 240000 == 0:
        elapsed = wallclock.time() - start
        eta = elapsed * (STEPS - step) / step
        print(f"  {step/STEPS*100:5.1f}%  elapsed {elapsed:.0f}s  ETA {eta:.0f}s")

elapsed = wallclock.time() - start
print(f"\nDone. Wall time: {elapsed:.0f}s")
print(f"Snapshots: {idx}")

rel_pos_4d = rel_pos_4d[:idx]
times = times[:idx]
energies = energies[:idx]
log_dt = DT * SNAPSHOT_INTERVAL

# ---------- Sanity ----------
print(f"\nEnergy: initial {energies[0]:.6f}, final {energies[-1]:.6f}")
print(f"  Drift: {(energies[-1]-energies[0])/abs(energies[0])*100:+.3f}%")
print(f"  Max drift: {(energies.max()-energies[0])/abs(energies[0])*100:+.3f}%")
print(f"  Min drift: {(energies.min()-energies[0])/abs(energies[0])*100:+.3f}%")

# Orbital radius stability
radii = np.linalg.norm(rel_pos_4d[:, :, 0, :].astype(np.float64) + 
                       ref_pos(times[0])[0], axis=2)  # approx — use first ref body position
# Better: compute body positions back from rel_pos
print("\nOrbital radii from reference 0 over time:")
r_from_ref0 = np.linalg.norm(rel_pos_4d[:, :, 0, :].astype(np.float64), axis=2)  # (T, 3 bodies)
for i in range(3):
    print(f"  Body {i+1}: mean |r-Ref0|={r_from_ref0[:,i].mean():.3f}  "
          f"σ={r_from_ref0[:,i].std():.3f}  "
          f"range [{r_from_ref0[:,i].min():.3f}, {r_from_ref0[:,i].max():.3f}]")

# ---------- SLIDING WINDOW ANALYSIS ----------
print("\n" + "=" * 78)
print("SLIDING WINDOW ANALYSIS — diagnostics over time")
print("=" * 78)

WINDOW_SIZE = 500    # snapshots per window (= 100 time units)
STEP_SIZE = 100      # slide by this many snapshots (= 20 time units)

window_starts = list(range(0, idx - WINDOW_SIZE, STEP_SIZE))
n_windows = len(window_starts)
print(f"Windows: {n_windows}  ×  {WINDOW_SIZE*log_dt:.1f} time units each (overlap)")

# Track per-window
win_t_mid = np.zeros(n_windows)
win_eff90 = np.zeros(n_windows, dtype=int)
win_eff95 = np.zeros(n_windows, dtype=int)
win_pr = np.zeros(n_windows)
win_chaos_idx = np.zeros(n_windows)   # PC pairing gap, our diagnostic
win_pair01 = np.zeros(n_windows)
win_pair23 = np.zeros(n_windows)
win_pair45 = np.zeros(n_windows)

# Build state vectors lazily inside window
for w_idx, w_start in enumerate(window_starts):
    w_end = w_start + WINDOW_SIZE
    win_t_mid[w_idx] = times[(w_start + w_end)//2]
    
    # Compute velocity within window via central differences
    pos_win = rel_pos_4d[w_start:w_end].astype(np.float64)
    vel_win = np.zeros_like(pos_win)
    vel_win[1:-1] = (pos_win[2:] - pos_win[:-2]) / (2*log_dt)
    vel_win[0] = (pos_win[1] - pos_win[0])/log_dt
    vel_win[-1] = (pos_win[-1] - pos_win[-2])/log_dt
    
    state_pos = pos_win.reshape(WINDOW_SIZE, -1)
    state_vel = vel_win.reshape(WINDOW_SIZE, -1)
    state = np.concatenate([state_pos, state_vel], axis=1)
    state_c = state - state.mean(axis=0)
    _, S, _ = np.linalg.svd(state_c, full_matrices=False)
    var = S**2 / (S**2).sum()
    cum = np.cumsum(var)
    win_eff90[w_idx] = np.searchsorted(cum, 0.90)+1
    win_eff95[w_idx] = np.searchsorted(cum, 0.95)+1
    win_pr[w_idx] = (var.sum())**2 / (var**2).sum()
    win_chaos_idx[w_idx] = (S[0]-S[1])/S[0] if S[0]>1e-9 else 0
    win_pair01[w_idx] = abs(S[0]-S[1])/S[0] if S[0]>1e-9 else 0
    win_pair23[w_idx] = abs(S[2]-S[3])/S[2] if S[2]>1e-9 else 0
    win_pair45[w_idx] = abs(S[4]-S[5])/S[4] if S[4]>1e-9 else 0

# ---------- Report ----------
print(f"\nEffective dim (95% var) — should be ~6-7 throughout if orbital structure persists:")
print(f"  Min: {win_eff95.min()}    Max: {win_eff95.max()}    Mean: {win_eff95.mean():.2f}")
print(f"  σ: {win_eff95.std():.3f}")
print(f"  Constant: {'YES ✓' if win_eff95.std() < 0.5 else 'NO'}")

print(f"\nParticipation ratio — fine-grained effective dim:")
print(f"  Min: {win_pr.min():.2f}    Max: {win_pr.max():.2f}    Mean: {win_pr.mean():.2f}")
print(f"  σ: {win_pr.std():.4f}    σ/mean: {win_pr.std()/win_pr.mean()*100:.2f}%")

print(f"\nPC0↔PC1 pair gap (chaos diagnostic):")
print(f"  Min: {win_pair01.min()*100:.2f}%    Max: {win_pair01.max()*100:.2f}%    Mean: {win_pair01.mean()*100:.2f}%")
print(f"  σ: {win_pair01.std()*100:.3f}%")

print(f"\nPC2↔PC3 pair gap:")
print(f"  Mean: {win_pair23.mean()*100:.2f}%   σ: {win_pair23.std()*100:.3f}%")

print(f"\nPC4↔PC5 pair gap:")
print(f"  Mean: {win_pair45.mean()*100:.2f}%   σ: {win_pair45.std()*100:.3f}%")

# ---------- Time series of diagnostics ----------
print("\n" + "=" * 78)
print("DIAGNOSTICS OVER TIME (sampled at 10 evenly-spaced windows)")
print("=" * 78)
print(f"\n{'t_mid':>10}  {'eff95':>6}  {'PR':>6}  {'pair01':>8}  {'pair23':>8}  {'pair45':>8}")
sample_w = np.linspace(0, n_windows-1, 10).astype(int)
for w in sample_w:
    print(f"  {win_t_mid[w]:>8.1f}  {win_eff95[w]:>6}  {win_pr[w]:>6.3f}  "
          f"{win_pair01[w]*100:>7.2f}%  {win_pair23[w]*100:>7.2f}%  {win_pair45[w]*100:>7.2f}%")

# ---------- Secular drift check ----------
print("\n" + "=" * 78)
print("SECULAR DRIFT CHECK — do diagnostics drift linearly?")
print("=" * 78)

def linear_drift(t, y):
    """Linear fit y = a*t + b; return slope and slope/mean (relative drift rate)."""
    coef = np.polyfit(t, y, 1)
    return coef[0], coef[0]/y.mean() if abs(y.mean())>1e-9 else 0

slope_eff95, rel_eff95 = linear_drift(win_t_mid, win_eff95.astype(float))
slope_pr, rel_pr = linear_drift(win_t_mid, win_pr)
slope_p01, rel_p01 = linear_drift(win_t_mid, win_pair01)

print(f"\nEffective dim (95%) drift: {slope_eff95:+.2e} per time unit ({rel_eff95*100:+.4f}%/unit)")
print(f"Participation ratio drift: {slope_pr:+.2e} per time unit ({rel_pr*100:+.4f}%/unit)")
print(f"Pair01 gap drift:          {slope_p01:+.2e} per time unit ({rel_p01*100:+.4f}%/unit)")

# Over the full run, what's the cumulative change?
print(f"\nCumulative change over {TOTAL_TIME} time units:")
print(f"  eff95: {slope_eff95*TOTAL_TIME:+.3f}")
print(f"  PR:    {slope_pr*TOTAL_TIME:+.4f}")
print(f"  Pair01:{slope_p01*TOTAL_TIME*100:+.4f}%")

# ---------- Energy over long timescale ----------
print("\n" + "=" * 78)
print("ENERGY DRIFT TIMELINE")
print("=" * 78)
n_chunks = 10
chunk_size = idx // n_chunks
print(f"\n{'t_mid':>10}  {'energy':>12}  {'drift %':>10}")
for c in range(n_chunks):
    c_idx = c * chunk_size + chunk_size // 2
    e = energies[c_idx]
    drift = (e - energies[0]) / abs(energies[0]) * 100
    print(f"  {times[c_idx]:>8.1f}  {e:>12.6f}  {drift:>+9.3f}%")

# Save it all
np.savez('./long_run.npz',
         times=times,
         rel_pos_4d=rel_pos_4d,
         energies=energies,
         win_t_mid=win_t_mid,
         win_eff95=win_eff95,
         win_pr=win_pr,
         win_pair01=win_pair01,
         win_pair23=win_pair23,
         win_pair45=win_pair45)
print(f"\n✓ Saved as ./long_run.npz")
print(f"  rel_pos_4d float32: {rel_pos_4d.nbytes/1024/1024:.1f} MB")
