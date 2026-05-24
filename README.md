# constellation-chaos

A structural diagnostic for orbital regularity vs chaos in N-body systems,
based on principal-component analysis of relative-position trajectories.

> Started as an intuition while driving through mountains. Ended as a
> validated-but-modest contribution to dynamical chaos diagnostics.
> Built in one evening with Claude as a co-pilot. Probably won't change
> celestial mechanics. Was fun.

## What this is

Take an N-body simulation — planets, moons, whatever. Stack the positions of
all the bodies over time. Now look at the relative positions between every
pair of bodies. For each pair, do a singular value decomposition of its
trajectory.

For a clean Keplerian orbit, the first two singular values are nearly equal
(they're the cos and sin components of the orbit). The gap between them,
`(σ₀ - σ₁) / σ₀`, is small.

For chaotic motion, the orbit doesn't have this nice 2D structure. The
singular values are all different. The gap is large.

So: **the per-pair pair-gap statistic is a chaos indicator that needs only
position data.** No equations of motion. No variational equations. Just
positions over time.

That's the basic idea. The interesting question was: does this actually work?

## What it does, after honest validation

The diagnostic is **complementary to MEGNO**, not a replacement.

When combined with MEGNO, it gives a clean two-axis classifier:

| MEGNO  | pair_gap (mass-filtered) | Regime                          |
|--------|--------------------------|---------------------------------|
| ≈ 2    | < 0.5%                   | Fully ordered (Kepler-dominated)|
| ≈ 2    | 0.5–3%                   | Ordered + secular evolution     |
| 5–30   | < 5%                     | Bounded chaos (Trappist-like)   |
| > 30   | any                      | Active chaos / scattering       |

The catch is that *on its own*, pair-gap confounds chaos with secular precession
in regular systems. So you need MEGNO (or some other companion diagnostic) to
disambiguate.

## What it adds over MEGNO

1. **Model-free.** Works from positions alone. MEGNO needs the equations of
   motion and variational equations. So if you have TTV-measured exoplanet
   positions but no forward model, pair-gap is computable. MEGNO isn't.
2. **Spatial localization.** Per-pair breakdown tells you *which pair* is
   chaotic, not just whether the system is. MEGNO is one global number.
3. **Computational cost.** ~10× cheaper than MEGNO for typical N-body systems.
4. **The σ/baseline ratio** specifically detects ejection-level structural
   breakdown, which is qualitatively different from MEGNO's bounded-chaos
   sensitivity.

## What it does NOT do

- Replace MEGNO. It really doesn't.
- Detect bounded chaos cleanly on its own. Needs MEGNO companion.
- Distinguish chaos from secular precession at long timescales.
- Work well on systems with extreme mass asymmetry without mass-aware filtering.

## Install

```bash
pip install numpy
# Optional for MEGNO validation scripts:
pip install rebound
```

## Quick example

```python
import numpy as np
from constellation_chaos import multimode_analyse

# positions: (T, N, 3) array — N bodies, T timesteps, xyz coords
# times:     (T,) array
# masses:    (N,) array

result = multimode_analyse(positions, times, masses=masses,
                            mass_ratio_threshold=100)

print(result.summary())
# Multimode Constellation Analysis
#   Bodies: 8, pairs: 28
#   Mode-0 (time):    PR=10.303  gap0=0.16%
#   Mode-1 (pair):    PR=5.198
#   Mode-2 (spatial): PR=2.062
#   Per-pair gap0 stats:  median=0.111%  max=8.104%
#   Median after mass-asymmetry filter: 0.160%
#   Regime classification: FULLY ORDERED (median < 0.5%)
```

## Validation results

Tested with REBOUND/WHFast (symplectic integration, 100 outer-planet orbits):

| System                    | MEGNO  | pair_gap_filt | Classification         |
|---------------------------|--------|----------------|------------------------|
| Sun-Earth-Mars            |  2.01  | 0.06%          | ordered ✓              |
| Sun-Jupiter-Saturn        |  2.00  | 0.10%          | ordered ✓              |
| Galilean (4:2:1 Laplace)  |  2.01  | 0.12%          | ordered ✓              |
| TRAPPIST-1 (unperturbed)  |  2.01  | 0.16%          | ordered ✓              |
| Sun-Neptune-Pluto (3:2)   |  2.01  | 1.55%          | ordered + secular ✓    |
| TRAPPIST-1 (planet e×100) | 26.08  | 0.25%          | bounded chaos ✓        |
| TRAPPIST-1 1000 yr        | 86.49  | 1.30%          | bounded chaos ✓        |
| Pythagorean 3-body        |   —    | 68%            | active chaos ✓         |

Direct Spearman correlation between MEGNO and pair-gap σ across a
TRAPPIST-1 perturbation sweep: **+0.62** (moderate). They share information
but capture different aspects of chaos.

## Repository structure

```
constellation_chaos.py       The library — single file, NumPy only
examples/
  real_systems.py            Tests on Sun-Jupiter-Saturn, Earth-Moon, etc.
  trappist_perturbation.py   Mass-perturbation sweep on TRAPPIST-1
  sliding_window.py          Time-resolved chaos detection
  megno_validation.py        REBOUND-based gold-standard comparison
  controlled_comparison.py   The clean controlled comparison
  hill_scan.py               (Failed) Hill stability boundary scan
docs/
  METHODOLOGY.md             The full technical writeup
```

## Origin story

I was driving through mountains thinking about airplanes and somehow ended up
wondering whether the chaos in the n-body problem might be a coordinate-frame
artifact. Like, maybe if you looked at the system in the right basis the
"chaos" would resolve into clean structure.

It doesn't. Chaos is intrinsic to the coupled differential equations. That
strong-form intuition was wrong.

But chasing the idea produced this thing, which is a real (if modest)
contribution to chaos diagnostics. The "find structure by looking at
constellation patterns of relative positions" framing turns out to be useful,
just not for the reason I originally thought.

The whole thing was built over one evening with Claude as a research
collaborator — alternating between writing code, running simulations,
hitting limitations, finding workarounds, and being honest when results
contradicted earlier claims. The repo includes the failed Hill scan because
that's part of the actual story.

## Prior art (which I belatedly discovered)

- **Broomhead & King 1986** — Foundational SVD on time-delay embeddings.
  What I'm doing is a special case of Singular Spectrum Analysis.
- **Marchetti 2024** ([arXiv:2411.02058](https://arxiv.org/abs/2411.02058))
  — PCA on FPUT lattice trajectories with participation ratio.
  Closest prior art to what's here.
- **Ginolfi et al 2026** — Entropy-based diagnostics for N-body chaos.
  Complementary statistic, similar spirit.

The specific contributions here (mass-aware filtering based on barycenter
SNR, per-pair pair-gap statistic, σ/baseline as ejection detector, application
to N-body orbital systems) appear novel as a combination. As a standalone
claim of novelty, the constellation framing is modest.

## License

MIT. Do whatever you want with it.

## Credits

Craig (intuition, direction, vibes) and Claude (Anthropic) (implementation,
literature checks, honest pushback on overstated claims).
