# Distance predicts worm poke responses better than wiring, but wiring still doubles the odds

When one neuron in the worm is stimulated with light, which others respond? This checks two simple
predictors against the public signal propagation atlas (Randi et al. 2023): how close the two neurons
are, and whether they are directly wired.

![Share of pairs that respond, by distance, for wired and unwired pairs](figure.png)

**1. Distance is the better single predictor.** AUROC is the chance that a responding pair is ranked
above a non-responding one; 0.5 is a coin flip.

| Predictor | AUROC | 95% interval |
| --- | --- | --- |
| distance | 0.741 | 0.718 to 0.763 |
| two-step wiring paths | 0.616 | 0.591 to 0.642 |
| any direct wiring | 0.582 | 0.567 to 0.596 |

14,685 wild-type pairs with at least 3 observations; 863 respond.

**2. Wiring still matters at the same distance.** Wired pairs respond 14.6% of the time, unwired 4.9%.
Among the closest sixth of pairs it is 25.5% against 13.1%. Comparing only pairs at the same distance
from the same stimulated neuron, wiring multiplies the odds of a response by 2.07 (1.66 to 2.63).
Without left/right partner pairs, and matched on number of observations, it is 1.75 (1.41 to 2.15).

**3. Why this can look like "wiring adds nothing".** Only about 10% of pairs are wired, so wiring can
barely move an AUROC taken over all pairs.

| Recipe | AUROC gained by adding wiring to distance |
| --- | --- |
| this script, neurons the model never saw | +0.007 (0.002 to 0.013) |
| the worm-graph-dynamics recipe | -0.0004 (-0.006 to 0.007) |
| the same recipe with log distance | +0.004 (-0.001 to 0.010) |

On the second recipe's own set of pairs, the odds ratio is still 2.00 (1.62 to 2.44). So the two results
do not conflict: the gain in ranking is tiny or nil, the difference in odds is not.

## Who showed this first

- **Distance beats wiring in this atlas:** [worm-graph-dynamics](https://github.com/rohit-ravi2/worm-graph-dynamics)
  (October 2026; distance 0.727, wiring 0.566). It also tests how much could be an optical artifact.
  Section 5 of the script redoes its comparison and agrees with it. The numbers differ slightly because this
  script leaves out pairs with the two AWC cells (23,384 pairs here, 23,902 there).
- **Wired pairs respond more often; agreement with anatomy is still fairly poor:**
  [Randi et al. 2023](https://doi.org/10.1038/s41586-023-06683-4), the source of the response data. It also
  reports response against distance.
- **Two-step paths beat direct synapses:** [Sale and Richardson 2026](https://doi.org/10.64898/2026.11.03.762695), preprint.
- **A shuffled wiring diagram does much worse in a fitted model:**
  [Creamer, Leifer and Pillow 2024](https://doi.org/10.1101/2024.09.22.614271), preprint.

This is a check on that work, not a first.

## Limits

- Distance is between cell bodies in one reference atlas, not in each animal, and the package gives no unit.
  Neurites are long, so this is a rough measure ([Dvali et al.](https://arxiv.org/abs/2412.14498) make this point).
- Distance helps mostly at short range. Leaving out pairs closer than 0.2 atlas units, it scores 0.561 and direct wiring 0.559.
- Light reaching neighbouring cells could cause part of the distance effect. Nothing here rules that out.
- A "response" is the paper's own call (q below 0.05). Pairs seen more often are called more easily
  (number of observations alone scores 0.664).
- The middle and far groups in the figure hold few wired responders (5 to 14 each).
- Intervals redraw whole stimulated neurons, not single pairs.

## An open question, not a result

In the unc-31 mutant, distance ranks the responders less well than in wild type on the same 1,937 pairs (0.622
against 0.721). But that rests on 43 stimulated neurons. The interval includes zero when responding neurons are
redrawn too (-0.02 to 0.24), and the gap vanishes with equal trials and a simple size rule (-0.02, interval -0.11
to 0.08). The two strains were also stimulated for different lengths of time. It says nothing firm about chemical signalling.

## Run it

```
pip install wormneuroatlas scikit-learn
python worm_distance.py
```

Takes a few minutes. Output is in `results.txt`. Tested with wormneuroatlas 0.0.7.3, numpy 2.5.4, h5py 3.16.0,
scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2.

Wiring is matched by neuron name from the package's four tables. The package's ready-made table assigns
partners outside the atlas to VD9 and leaves AWC empty ([known issue](https://github.com/francescorandi/wormneuroatlas/issues/15));
using it instead barely changes these numbers.

## Data

Please cite the originals: [Randi et al. 2023](https://doi.org/10.1038/s41586-023-06683-4) (responses),
[White et al. 1986](https://doi.org/10.1098/rstb.1986.0056) and [Witvliet et al. 2021](https://doi.org/10.1038/s41586-021-03778-8)
(wiring), and [wormneuroatlas](https://github.com/francescorandi/wormneuroatlas) by Francesco Randi (GPL-3.0). No data are copied here.

The analysis was written and checked with an AI assistant (Claude). No one outside has reviewed it.
