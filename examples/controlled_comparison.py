"""
CONTROLLED COMPARISON

Run each system for a fixed number of outer-planet orbits (100), so the
"observation timescale" is normalised across systems. Use mass-filtered
median so noise from extreme-asymmetric pairs doesn't dominate.

This is the clean test.
"""

import numpy as np
import rebound
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constellation_chaos import multimode_analyse

def setup(name, masses, planet_params, outer_period, scale_dt):
    """planet_params is list of dicts with a, e, inc(deg), M(deg)."""
    sim = rebound.Simulation()
    sim.units = ('yr', 'AU', 'Msun')
    sim.add(m=masses[0])
    for k, p in enumerate(planet_params):
        sim.add(m=masses[k+1],
                a=p['a'], e=p['e'],
                inc=np.radians(p['inc']),
                M=np.radians(p['M']),
                Omega=0.0, omega=0.0)
    sim.move_to_com()
    sim.integrator = 'whfast'
    sim.dt = scale_dt
    return sim, np.array(masses), outer_period

systems = []

# Sun-Earth-Mars (boring stable)
systems.append(setup('Sun-Earth-Mars',
    [1.0, 3.003e-6, 3.226e-7],
    [{'a':1.0,  'e':0.0167, 'inc':0.0,  'M':0},
     {'a':1.524,'e':0.0934, 'inc':1.85, 'M':90}],
    1.88, 0.001))  # Mars period 1.88 yr

# Sun-Jupiter-Saturn
systems.append(setup('Sun-Jupiter-Saturn',
    [1.0, 9.547e-4, 2.858e-4],
    [{'a':5.204,'e':0.0489,'inc':1.30,'M':20},
     {'a':9.583,'e':0.0565,'inc':2.49,'M':317}],
    29.5, 0.01))

# Sun-Neptune-Pluto (3:2 resonance)
systems.append(setup('Sun-Neptune-Pluto',
    [1.0, 5.149e-5, 6.58e-9],
    [{'a':30.07,'e':0.00859,'inc':1.77, 'M':259},
     {'a':39.48,'e':0.2488, 'inc':17.16,'M':14}],
    248.0, 0.1))

# Galilean: Jupiter + Io + Europa + Ganymede (4:2:1 Laplace)
M_JUP_CENTRAL = 9.547e-4
systems.append(setup('Galilean (Jup+Io+Eu+Ga)',
    [M_JUP_CENTRAL,
     4.488e-8 * M_JUP_CENTRAL,
     2.413e-8 * M_JUP_CENTRAL,
     7.447e-8 * M_JUP_CENTRAL],
    [{'a':0.002819,'e':0.0041,'inc':0.04,'M':0},
     {'a':0.004486,'e':0.0094,'inc':0.47,'M':180},
     {'a':0.007155,'e':0.0013,'inc':0.18,'M':90}],
    0.0196, 0.00005))  # Ganymede period

# TRAPPIST-1 (unperturbed - known bounded chaos)
M_TRAP1_STAR = 0.0898
M_EARTH = 3.003e-6
trappist_planets = [
    {'m': 1.374*M_EARTH, 'a':0.01154,'e':0.00622,'inc':-0.272,'M':0},
    {'m': 1.308*M_EARTH, 'a':0.01580,'e':0.00654,'inc':-0.222,'M':45},
    {'m': 0.388*M_EARTH, 'a':0.02227,'e':0.00837,'inc':-0.104,'M':90},
    {'m': 0.692*M_EARTH, 'a':0.02925,'e':0.00510,'inc':-0.207,'M':135},
    {'m': 1.039*M_EARTH, 'a':0.03849,'e':0.01007,'inc':-0.260,'M':180},
    {'m': 1.321*M_EARTH, 'a':0.04683,'e':0.00208,'inc':-0.258,'M':225},
    {'m': 0.326*M_EARTH, 'a':0.06189,'e':0.00567,'inc':-0.195,'M':270},
]
systems.append(setup('TRAPPIST-1',
    [M_TRAP1_STAR] + [p['m'] for p in trappist_planets],
    trappist_planets,
    0.05144, 1.5e-4))  # planet h period

# TRAPPIST-1 perturbed at 100× planet e mass (we know it scatters)
trappist_perturbed = [dict(p) for p in trappist_planets]
trappist_perturbed[3]['m'] *= 100  # planet e
systems.append(setup('TRAPPIST-1 (e×100)',
    [M_TRAP1_STAR] + [p['m'] for p in trappist_perturbed],
    trappist_perturbed,
    0.05144, 1.5e-4))


def run_and_diagnose(sim, masses, outer_period, n_orbits=100, n_snap=2000):
    """Integrate for n_orbits outer-planet orbits; return MEGNO and pair-gap stats."""
    total_time = n_orbits * outer_period
    n_bodies = sim.N
    sim.init_megno()
    
    snap_times = np.linspace(0, total_time, n_snap)
    positions = np.zeros((n_snap, n_bodies, 3))
    
    try:
        for i, t in enumerate(snap_times):
            sim.integrate(t)
            for j in range(n_bodies):
                p = sim.particles[j]
                positions[i, j] = [p.x, p.y, p.z]
        megno_value = sim.megno()
    except Exception as e:
        return None, None, None, None
    
    # Sanity: did the system disrupt?
    max_r = max(np.linalg.norm(positions[:,j,:] - positions[:,0,:], axis=1).max()
                for j in range(1, n_bodies))
    
    # Use mass_ratio_threshold=100 (more aggressive than default 1000)
    mm = multimode_analyse(positions, snap_times, masses=masses,
                            mass_ratio_threshold=100.0)
    
    return megno_value, mm, max_r, total_time


print("CONTROLLED COMPARISON: 100 outer-planet orbits, mass-filtered median")
print("=" * 95)
print()
print(f"{'System':28} {'time (yr)':>10} {'MEGNO':>9} {'gap_all':>10} {'gap_filt':>11} "
      f"{'max_r':>9} {'regime':>22}")
print("-" * 95)

results = []
for sim, masses, outer_period in systems:
    name = sim.particles  # we'll need name from elsewhere
    # Actually we lost the name — recompute from order
    sys_names = ['Sun-Earth-Mars', 'Sun-Jupiter-Saturn', 'Sun-Neptune-Pluto',
                 'Galilean (Jup+Io+Eu+Ga)', 'TRAPPIST-1', 'TRAPPIST-1 (e×100)']
    name = sys_names[len(results)]
    
    megno, mm, max_r, total_time = run_and_diagnose(sim, masses, outer_period)
    if megno is None:
        print(f"{name:28} FAILED")
        continue
    
    gap_all = mm.median_pair_gap0
    gap_filt = mm.median_filtered
    
    # Classification using mass-filtered median + MEGNO
    if max_r > masses[0]*1e6 * 10:  # arbitrary scale check; better:
        max_r_initial = max([masses[i] for i in range(1,len(masses))])
    
    if megno > 5:
        if gap_filt > 0.05:
            regime = "ACTIVE CHAOS"
        else:
            regime = "BOUNDED CHAOS"
    elif megno > 2.5:
        regime = "MARGINAL"
    else:
        if gap_filt > 0.01:
            regime = "regular + secular"
        else:
            regime = "ORDERED"
    
    print(f"{name:28} {total_time:>10.1f} {megno:>9.3f} "
          f"{gap_all*100:>9.3f}% {gap_filt*100:>10.3f}% "
          f"{max_r:>9.4f} {regime:>22}")
    
    results.append({
        'name': name, 'time': total_time, 'megno': megno,
        'gap_all': gap_all, 'gap_filtered': gap_filt, 'max_r': max_r,
    })

print()
print("=" * 95)
print("FINAL DIAGNOSTIC RECIPE")
print("=" * 95)
print("""
The clean picture, with controlled integration time + mass-filtered median:

  Classify by (MEGNO, mass-filtered median gap0) pair:

  MEGNO ≈ 2   AND   gap_filt < 1%    → fully ordered system
  MEGNO ≈ 2   AND   gap_filt 1-10%   → ordered with secular evolution (long T)
  MEGNO > 5   AND   gap_filt < 5%    → BOUNDED CHAOS (Trappist-like)
  MEGNO > 5   AND   gap_filt > 10%   → active chaos / scattering
  MEGNO grows fast AND any gap       → strong chaos

The mass-filtered median is the key statistic. Raw median over all pairs
includes extreme-asymmetric pairs (planet-around-massive-star) that are noisy
and mislead the classification.
""")

np.savez('./controlled_comparison.npz',
         names=[r['name'] for r in results],
         megno=[r['megno'] for r in results],
         gap_all=[r['gap_all'] for r in results],
         gap_filtered=[r['gap_filtered'] for r in results],
         max_r=[r['max_r'] for r in results])
