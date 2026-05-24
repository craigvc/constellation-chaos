"""
Confirm the bounded-chaos calibration: run KNOWN ultra-stable systems
for the same 1000-yr window with REBOUND/WHFast and see if their
pair-gap median stays at ~0.1% (vs TRAPPIST-1's ~1.3%).
"""

import numpy as np
import rebound
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse

def keplerian_to_state_args(a, e, i_deg, M_anom_deg):
    return dict(a=a, e=e, inc=np.radians(i_deg),
                M=np.radians(M_anom_deg), Omega=0.0, omega=0.0)

def run_with_megno(sim, total_time, n_snap, masses_arr,
                   window_size=200, step_size=50):
    n_bodies = sim.N
    sim.init_megno()
    snap_times = np.linspace(0, total_time, n_snap)
    positions = np.zeros((n_snap, n_bodies, 3))
    megno_history = np.zeros(n_snap)
    for i, t in enumerate(snap_times):
        sim.integrate(t)
        for j in range(n_bodies):
            p = sim.particles[j]
            positions[i, j] = [p.x, p.y, p.z]
        megno_history[i] = sim.megno()
    
    # Sliding window pair-gap
    starts = list(range(0, n_snap - window_size, step_size))
    medians = []
    for s in starts:
        e = s + window_size
        try:
            mm = multimode_analyse(positions[s:e], snap_times[s:e], masses=masses_arr)
            medians.append(mm.median_pair_gap0)
        except Exception:
            pass
    return snap_times, megno_history, np.array(medians)

# Define test systems
systems = []

# Sun-Jupiter-Saturn
M_SUN = 1.0
M_JUP = 9.547e-4
M_SAT = 2.858e-4
sim1 = rebound.Simulation()
sim1.units = ('yr', 'AU', 'Msun')
sim1.add(m=M_SUN)
sim1.add(m=M_JUP, **keplerian_to_state_args(5.204, 0.0489, 1.30, 20))
sim1.add(m=M_SAT, **keplerian_to_state_args(9.583, 0.0565, 2.49, 317))
sim1.move_to_com()
sim1.integrator = 'whfast'
sim1.dt = 0.01
systems.append(('Sun-Jupiter-Saturn', sim1, np.array([M_SUN, M_JUP, M_SAT]), 1000.0))

# Sun-Neptune-Pluto (3:2 resonance)
M_NEP = 5.149e-5
M_PLU = 6.58e-9
sim2 = rebound.Simulation()
sim2.units = ('yr', 'AU', 'Msun')
sim2.add(m=M_SUN)
sim2.add(m=M_NEP, **keplerian_to_state_args(30.07, 0.00859, 1.77, 259))
sim2.add(m=M_PLU, **keplerian_to_state_args(39.48, 0.2488, 17.16, 14))
sim2.move_to_com()
sim2.integrator = 'whfast'
sim2.dt = 0.05
systems.append(('Sun-Neptune-Pluto', sim2, np.array([M_SUN, M_NEP, M_PLU]), 5000.0))

# Galilean moons
M_JUP_CENTRAL = 9.547e-4
sim3 = rebound.Simulation()
sim3.units = ('yr', 'AU', 'Msun')
sim3.add(m=M_JUP_CENTRAL)
sim3.add(m=4.488e-8 * M_JUP_CENTRAL/1, **keplerian_to_state_args(0.002819, 0.0041, 0.04, 0))
sim3.add(m=2.413e-8 * M_JUP_CENTRAL/1, **keplerian_to_state_args(0.004486, 0.0094, 0.47, 180))
sim3.add(m=7.447e-8 * M_JUP_CENTRAL/1, **keplerian_to_state_args(0.007155, 0.0013, 0.18, 90))
sim3.move_to_com()
sim3.integrator = 'whfast'
sim3.dt = 0.00005
systems.append(('Galilean (Jup+Io+Eu+Ga)', sim3,
                np.array([M_JUP_CENTRAL,
                          4.488e-8*M_JUP_CENTRAL,
                          2.413e-8*M_JUP_CENTRAL,
                          7.447e-8*M_JUP_CENTRAL]),
                10.0))

print("CALIBRATION: ultra-stable systems with REBOUND/WHFast + MEGNO")
print("=" * 80)
print(f"\n{'System':30}  {'time':>8}  {'MEGNO':>10}  {'median gap':>14}  {'σ gap':>10}")
print("-" * 80)

for name, sim, masses, total_time in systems:
    n_snap = 5000
    snap_t, megno_h, medians = run_with_megno(sim, total_time, n_snap, masses)
    print(f"{name:30}  {total_time:>7.0f}y  {megno_h[-1]:>10.4f}  "
          f"{medians.mean()*100:>12.4f}% ±{medians.std()*100:.3f}%  "
          f"{medians.std()*100:>9.4f}%")

# Compare with TRAPPIST-1 from earlier
print(f"\n{'(TRAPPIST-1 from earlier)':30}  {'1000y':>8}  {'86.485':>10}  "
      f"  {'1.3022%':>12} ±0.183%       0.1833%")

print("\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)
print("""
If MEGNO ≈ 2 (regular) AND pair-gap median small (< 0.2%): truly ordered system
If MEGNO grows linearly AND pair-gap median elevated (~1-2%): bounded chaos
If MEGNO grows fast AND pair-gap median large (>5%): active chaos/scattering

The MEDIAN level reveals the bounded-chaos REGIME of a system,
even when σ of the median appears flat (because the chaos has saturated).
""")
