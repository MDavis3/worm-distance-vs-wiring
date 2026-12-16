"""Distance vs wiring as predictors of who responds in the worm signal propagation atlas.

  pip install wormneuroatlas scikit-learn
  python worm_distance.py                  (finds the data inside the installed package)
  python worm_distance.py path/to/data     (or point at the package's data folder)

Prints every number used in README.md and writes figure.png. Takes a few minutes, under 1 GB.

Data: Randi et al. 2023 (responses), White et al. 1986 and Witvliet et al. 2021 (wiring),
all as shipped in wormneuroatlas. Matrices here are [responding neuron, stimulated neuron].
"""
import csv, importlib.util, os, sys
import h5py
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if len(sys.argv) > 1:
    DATA = sys.argv[1]
else:
    spec = importlib.util.find_spec("wormneuroatlas")
    if spec is None:
        sys.exit("wormneuroatlas is not installed: pip install wormneuroatlas")
    DATA = os.path.join(os.path.dirname(spec.origin), "data")
HERE = os.path.dirname(os.path.abspath(__file__))
WIRING = ["aconnectome_white_1986_whole.csv", "aconnectome_white_1986_L4.csv",
          "aconnectome_witvliet_2020_7.csv", "aconnectome_witvliet_2020_8.csv"]
MIN_OBS, Q, BOOT = 3, 0.05, 1000
rng = np.random.default_rng(0)

atlas = h5py.File(os.path.join(DATA, "funatlas.h5"), "r")
ids = [x.decode() for x in atlas["neuron_ids"][:]]
index = {name: i for i, name in enumerate(ids)}
N = len(ids)

# --- positions -------------------------------------------------------------------------
with open(os.path.join(DATA, "anatlas_neuron_positions.txt")) as fh:
    names = fh.readline().lstrip("#").split()
    xyz = np.array([[float(v) for v in line.split()] for line in fh if line.strip()])
assert len(names) == len(xyz)
where = dict(zip(names, xyz))
# The two AWC cells are left out of the pairs: the atlas names them ON/OFF, which is not a side.
POS = np.array([where.get(n, [np.nan] * 3) for n in ids])
DIST = np.linalg.norm(POS[:, None] - POS[None], axis=-1)


# --- wiring, matched by neuron name ------------------------------------------------------
def wiring_by_name():
    """Sum of the four wiring tables. Partners outside the atlas (muscle, glia) are skipped."""
    awc = {"AWCL": "AWCOF", "AWCR": "AWCON"}      # the package's convention; its file cuts AWCOFF to five letters
    assert all(n in index for n in awc.values()), "AWC names"
    chem, gap, skipped = np.zeros((N, N)), np.zeros((N, N)), set()
    for fn in WIRING:
        c, g = np.zeros((N, N)), np.zeros((N, N))
        with open(os.path.join(DATA, fn)) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                pre, post = (awc.get(row[k], row[k]) for k in ("pre", "post"))
                if pre not in index or post not in index:
                    skipped |= {x for x in (pre, post) if x not in index}
                    continue
                (c if row["type"] == "chemical" else g)[index[post], index[pre]] += float(row["synapses"])
        chem += c
        gap += np.maximum(g, g.T)
    return chem, gap, skipped


CHEM, GAP, skipped = wiring_by_name()
assert CHEM[index["AVAL"], index["ASHL"]] > 0 and CHEM[index["ASHL"], index["AVAL"]] == 0, "direction"
with h5py.File(os.path.join(DATA, "aconnectome_default.h5"), "r") as h:
    PCHEM, PGAP = h["chem"][:], h["gap"][:]


def features(chem, gap):
    wired = ((chem + gap) > 0).astype(float)
    np.fill_diagonal(wired, 0)
    return dict(count=np.log1p(chem + gap), wired=wired, hop2=np.log1p(wired @ wired))


NAMED, PACKAGE = features(CHEM, GAP), features(PCHEM, PGAP)


# --- helpers -----------------------------------------------------------------------------
def auroc(score, label):
    label = np.asarray(label, bool)
    p, n = label.sum(), (~label).sum()
    return np.nan if p == 0 or n == 0 else (rankdata(score)[label].sum() - p * (p + 1) / 2) / (p * n)


def ci(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"


def resample(groups):
    """Row numbers after redrawing whole stimulated neurons with replacement."""
    rows = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    keys = list(rows)
    for _ in range(BOOT):
        yield np.concatenate([rows[keys[k]] for k in rng.integers(0, len(keys), len(keys))])


def load(strain, min_obs=MIN_OBS):
    g = atlas[strain]
    q, obs, amp = g["q"][:], g["occ1"][:], g["dFF"][:]
    ok = (obs >= min_obs) & np.isfinite(q) & np.isfinite(amp) & np.isfinite(DIST) & ~np.eye(N, dtype=bool)
    return ok, q < Q, obs


def odds_ratio(y, x, strata):
    """Mantel-Haenszel odds ratio: compares wired and unwired pairs only inside each stratum."""
    k = strata.max() + 1
    cnt = lambda m: np.bincount(strata[m], minlength=k).astype(float)
    a, b, c, d = cnt(x & y), cnt(x & ~y), cnt(~x & y), cnt(~x & ~y)
    n = np.maximum(a + b + c + d, 1)
    return (a * d / n).sum() / (b * c / n).sum()


def bins(v, k):
    return np.searchsorted(np.quantile(v, np.linspace(0, 1, k + 1))[1:-1], v, side="right")


# --- 1. distance against wiring ------------------------------------------------------------
ok, responds, obs = load("wt")
resp, stim = np.where(ok)
y, d, n = responds[ok], DIST[ok], obs[ok]
w = {k: v[ok] for k, v in NAMED.items()}
wired = w["wired"] > 0
draws = list(resample(stim))
print(f"wild type: {len(y)} pairs with at least {MIN_OBS} observations, {y.sum()} responders, "
      f"{len(np.unique(stim))} stimulated neurons, {wired.sum()} wired pairs")
print(f"wiring names outside the atlas, skipped: {len(skipped)}")
print("\n1. AUROC, 0.5 = chance [95% interval, redrawing stimulated neurons]")
for label, s in (("distance (closer = more likely)", -d), ("any direct wiring", w["wired"]),
                 ("synapse + gap junction count", w["count"]), ("two-step paths", w["hop2"]),
                 ("number of observations", n)):
    print(f"   {label:34s} {auroc(s, y):.3f} {ci([auroc(s[i], y[i]) for i in draws])}")

print("\n2. Share of pairs that respond")
rate = lambda m: 100 * y[m].mean()
print(f"   wired {rate(wired):.1f}%  unwired {rate(~wired):.1f}%  ratio {rate(wired) / rate(~wired):.2f} "
      f"{ci([y[i][wired[i]].mean() / y[i][~wired[i]].mean() for i in draws])}")
six = bins(d, 6)
table = []
for b in range(6):
    m = six == b
    row = [np.median(d[m])]
    for grp in (wired, ~wired):
        s = m & grp
        bs = [100 * y[i][s[i]].mean() if s[i].any() else np.nan for i in draws]
        row += [int(s.sum()), int(y[s].sum()), rate(s), *np.nanpercentile(bs, [2.5, 97.5])]
    table.append(row)
    print(f"   sixth {b + 1}, median distance {row[0]:.3f}: wired {row[3]:.1f}% ({row[2]}/{row[1]})  "
          f"unwired {row[8]:.1f}% ({row[7]}/{row[6]})")
print("   odds ratio, wired vs unwired:")
partner = np.array([ids[a][:-1] == ids[b][:-1] and {ids[a][-1], ids[b][-1]} == {"L", "R"}
                    for a, b in zip(resp, stim)])
for label, strata, keep in (("same distance (20 bins)", bins(d, 20), np.ones(len(y), bool)),
                            ("same distance and observations", bins(d, 20) * 5 + bins(n, 5), np.ones(len(y), bool)),
                            ("same distance and stimulated neuron", bins(d, 20) + 20 * stim, np.ones(len(y), bool)),
                            ("same distance and observations, no left/right partners", bins(d, 20) * 5 + bins(n, 5), ~partner)):
    f = lambda i: odds_ratio(y[i], wired[i], strata[i])
    print(f"   {label:54s} {f(np.where(keep)[0]):.2f} {ci([f(i[keep[i]]) for i in draws])}")


def held_out(cols, y, groups):
    """Scores for stimulated neurons the model never saw."""
    X, out = np.column_stack(cols), np.zeros(len(y))
    for tr, te in GroupKFold(10).split(X, y, groups):
        out[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000)).fit(X[tr], y[tr]).decision_function(X[te])
    return out


print("\n3. Does wiring add to distance? AUROC on stimulated neurons the model never saw")
base = held_out([np.log(d)], y, stim)
for label, ft in (("wiring matched by name", NAMED), ("package's combined table", PACKAGE)):
    cols = [ft["count"][ok], ft["wired"][ok], ft["hop2"][ok]]
    only, both = held_out(cols, y, stim), held_out([np.log(d)] + cols, y, stim)
    gain = [auroc(both[i], y[i]) - auroc(base[i], y[i]) for i in draws]
    print(f"   {label:26s} distance {auroc(base, y):.4f}  wiring {auroc(only, y):.4f}  both {auroc(both, y):.4f}  "
          f"gain {auroc(both, y) - auroc(base, y):+.4f} {ci(gain)}")

print("\n4. Leaving out close pairs (atlas units)")
for cut in (0, .05, .1, .15, .2):
    m = d >= cut
    print(f"   distance >= {cut:<4} {m.sum():6d} pairs  distance {auroc(-d[m], y[m]):.3f}  wired {auroc(w['wired'][m], y[m]):.3f}"
          f"  two-step {auroc(w['hop2'][m], y[m]):.3f}")

# --- 5. the recipe used in worm-graph-dynamics (pq07_predictors.py), redone ------------------
print("\n5. Same question with the worm-graph-dynamics recipe (AUROC inside each stimulated neuron, averaged;")
print("   every pair seen at least once; linear distance; leave one stimulated neuron out)")
q = atlas["wt/q"][:]
ok1 = np.isfinite(q) & np.isfinite(DIST) & ~np.eye(N, dtype=bool)
st1, y1 = np.where(ok1)[1], (q < Q)[ok1]
src = [s for s in np.unique(st1) if 0 < y1[st1 == s].sum() < (st1 == s).sum()]


def z(x):
    out = np.zeros(len(x))
    for s in np.unique(st1):
        m = st1 == s
        out[m] = (x[m] - x[m].mean()) / x[m].std() if x[m].std() > 0 else 0
    return out


def per_source(cols):
    X, v = np.column_stack(cols), []
    for s in src:
        te = st1 == s
        v.append(auroc(LogisticRegression(max_iter=1000).fit(X[~te], y1[~te]).decision_function(X[te]), y1[te]))
    return np.array(v)


print(f"   {ok1.sum()} pairs, {y1.sum()} responders, {len(src)} stimulated neurons")
zd = z(DIST[ok1])
b0 = per_source([zd])
pick = rng.integers(0, len(src), (BOOT, len(src)))
for label, ft in (("package's combined table", PACKAGE), ("wiring matched by name", NAMED)):
    zc, zh = z(ft["count"][ok1]), z(ft["hop2"][ok1])
    direct = np.mean([auroc(ft["count"][ok1][st1 == s], y1[st1 == s]) for s in src])
    g1, g2 = per_source([zd, zc]) - b0, per_source([zd, zc, zh]) - b0
    print(f"   {label:26s} distance {b0.mean():.3f}  wiring {direct:.3f}  gain {g1.mean():+.4f} {ci(g1[pick].mean(1))}"
          f"  gain with two-step paths {g2.mean():+.4f} {ci(g2[pick].mean(1))}")

d1, w1 = DIST[ok1], NAMED["wired"][ok1] > 0
strata1 = bins(d1, 20) + 20 * st1
f = lambda i: odds_ratio(y1[i], w1[i], strata1[i])
print(f"   same pairs, wired vs unwired at the same distance and stimulated neuron: odds ratio "
      f"{f(np.arange(len(y1))):.2f} {ci([f(i) for i in resample(st1)])}")
zl, zc = z(np.log(d1)), z(NAMED["count"][ok1])
bl = per_source([zl])
g = per_source([zl, zc]) - bl
print(f"   same recipe with log distance: distance {bl.mean():.3f}  gain {g.mean():+.4f} {ci(g[pick].mean(1))}")

# --- 6. unc-31 ------------------------------------------------------------------------------
print("\n6. Wild type and unc-31 on the same pairs")
oku, respu, obsu = load("unc31")
B = ok & oku
r2, s2 = np.where(B)
dd, yw, yu = DIST[B], responds[B], respu[B]
diff = lambda i: auroc(-dd[i], yw[i]) - auroc(-dd[i], yu[i])
every = np.arange(len(dd))
print(f"   {len(dd)} pairs, {len(np.unique(s2))} stimulated neurons, responders {yw.sum()} and {yu.sum()}, "
      f"median observations {np.median(obs[B]):g} and {np.median(obsu[B]):g}")
print(f"   the paper's calls: distance AUROC {auroc(-dd, yw):.3f} and {auroc(-dd, yu):.3f}, gap {diff(every):+.3f}")
print(f"     redrawing stimulated neurons {ci([diff(i) for i in resample(s2)])}")
two = []
us, ur = np.unique(s2), np.unique(r2)
for _ in range(BOOT):   # weight each pair by how often both of its neurons were drawn
    ws = np.bincount(rng.choice(us, len(us)), minlength=N)[s2] * np.bincount(rng.choice(ur, len(ur)), minlength=N)[r2]
    two.append(diff(np.repeat(every, ws)))
print(f"     redrawing stimulated and responding neurons {ci(two)}")
trials = {s: atlas[s]["dFF_all"][:] for s in ("wt", "unc31")}


def values(strain, a, b):
    v = np.asarray(trials[strain][a, b], float).ravel()
    return v[np.isfinite(v)]


pairs = [(values("wt", a, b), values("unc31", a, b)) for a, b in zip(r2, s2)]
keep = np.array([min(len(a), len(b)) >= 3 for a, b in pairs])
pairs, dk, sk = [p for p, k in zip(pairs, keep) if k], dd[keep], s2[keep]


def equal_trials():
    """Cut both strains to the same number of trials per pair; return |mean response|."""
    out = []
    for a, b in pairs:
        k = min(len(a), len(b))
        out.append([abs(rng.choice(a, k, replace=False).mean()), abs(rng.choice(b, k, replace=False).mean())])
    return np.array(out).T


def top_gap(amp, i):
    v = [auroc(-dk[i], a[i] >= np.sort(a[i])[-int(.0625 * len(i))]) for a in amp]
    return v[0], v[1], v[0] - v[1]


point = np.mean([top_gap(equal_trials(), np.arange(len(dk))) for _ in range(50)], 0)
spread = [top_gap(equal_trials(), i)[2] for i, _ in zip(resample(sk), range(400))]
print(f"   equal trials, top 6% by response size ({len(dk)} pairs): {point[0]:.3f} and {point[1]:.3f}, "
      f"gap {point[2]:+.3f} {ci(spread)}")

# --- figure ---------------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("\n(matplotlib missing: no figure)")
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12})
ink, soft, grid = "#1f1f1e", "#5f5e5a", "#e6e5e0"
fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=200)
x = np.arange(1, 7)
for off, colour, label, mark in ((1, "#2a78d6", "Wired pairs", "o"), (6, "#8a8984", "Unwired pairs", "s")):
    v, lo, hi = (np.array([r[off + k] for r in table]) for k in (2, 3, 4))
    ax.vlines(x + (-.04 if off == 1 else .04), lo, hi, color=colour, lw=1.5, alpha=.55)
    ax.plot(x + (-.04 if off == 1 else .04), v, color=colour, lw=2, marker=mark, ms=8, mec="white", mew=1.5)
    ax.annotate(label, (1.2, 26) if off == 1 else (.5, 7.6), color=ink, weight="bold")
    ax.annotate(f"{v[0]:.0f}%", (1, v[0]), xytext=(-12, 0), textcoords="offset points", ha="right", va="center", color=ink)
ax.annotate("14 of 122", (5.9, table[5][3]), ha="right", va="bottom", color=soft, size=11)
ax.set(xlim=(.4, 6.3), ylim=(0, None), xticks=x)
ax.set_xticklabels(["closest\nsixth", "2", "3", "4", "5", "farthest\nsixth"])
ax.set_xlabel("Distance between the two neurons (all pairs split into six equal groups)", color=soft)
ax.set_ylabel("Pairs that respond (%)", color=soft)
ax.grid(axis="y", color=grid, lw=1)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#b9b8b2")
ax.tick_params(colors=soft, length=0)
fig.suptitle("Close pairs respond more, and wired pairs more still", x=.02, ha="left", weight="bold", size=15, color=ink)
fig.text(.02, .895, f"Worm signal propagation atlas, wild type, {len(y):,} pairs. Bars: 95% intervals.", color=soft, size=11)
fig.subplots_adjust(left=.1, right=.98, top=.85, bottom=.16)
fig.savefig(os.path.join(HERE, "figure.png"))
print("\nwrote figure.png")
