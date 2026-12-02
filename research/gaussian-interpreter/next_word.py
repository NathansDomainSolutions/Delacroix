"""Next content word from Galileo geometry, and a Mantel test.

The space is built from the first 80% of the sentences only. Settings are tuned
on the 70-80% slice and every model is scored on the last 20%:

  - frequency only
  - a Gaussian around the current word, using the full Galileo distances
  - the memorized word-order (bigram) table
  - that table smoothed with a Gaussian kernel over Galileo distance, so that
    nearby concepts share what tends to follow them

Mantel test: is the difference in two words' sentence-position habits related
to their Galileo distance? Permutation null with 2000 shuffles.
"""
import re, sys, collections, numpy as np
from scipy.linalg import eigh
rng = np.random.default_rng(7)
if len(sys.argv) < 2:
    sys.exit("usage: python3 next_word.py BOOK.txt [EXCLUDE_RS] [NEURONS=120]")
book = sys.argv[1]
exclude_rs = sys.argv[2] if len(sys.argv) > 2 else "delacroix-rs/crates/delacroix-core/src/exclude.rs"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 120
body = re.search(r'pub const EXCLUDE: &str = "(.*?)";', open(exclude_rs).read(), re.S).group(1)
EXCL = set(body.replace("\\\n", " ").replace("\\", " ").split())
text = open(book, encoding="utf-8").read().replace("’", "'").replace("‘", "'")
tok = lambda s: re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower())
sents = [t for t in (tok(s) for s in re.split(r"(?<=[.!?])[\"”]?\s+|\n\s*\n", text)) if len(t) >= 4]
content = lambda w: w not in EXCL and len(w) > 1
cut = int(0.8 * len(sents)); val = int(0.7 * len(sents))
# build the space from TRAINING text only (no peeking at the held-out part)
freq = collections.Counter(w for s in sents[:cut] for w in s if content(w))
vocab = [w for w, _ in freq.most_common(N)]; idx = {w: i for i, w in enumerate(vocab)}
stream = [w for s in sents[:cut] for w in s if content(w)]
co = np.zeros((N, N))
for t, w in enumerate(stream):
    i = idx.get(w)
    if i is None: continue
    for v in stream[t + 1:t + 7]:
        j = idx.get(v)
        if j is not None and j != i: co[i, j] += 1; co[j, i] += 1
f = np.array([freq[w] for w in vocab], float)
A = co / np.sqrt(np.outer(f, f)); D = 100 * (1 - A / A.max()); np.fill_diagonal(D, 0)

def pairs_of(ss, off=0):
    out = []
    for si, s in enumerate(ss):
        ns = [idx[w] for w in s if w in idx]
        out += [(si + off, a, b) for a, b in zip(ns, ns[1:]) if a != b]
    return np.array(out)
fit, vl, te = pairs_of(sents[:val]), pairs_of(sents[val:cut], val), pairs_of(sents[cut:], cut)
trn = np.vstack([fit, vl])

def bigram(P):
    big = np.full((N, N), 0.5)
    for _, a, b in P: big[a, b] += 1
    np.fill_diagonal(big, 0); return big / big.sum(1, keepdims=True)
def prior(P):
    c = np.bincount(P[:, 2], minlength=N) + 1.0; return np.log(c / c.sum())
def evaluate(logp_fn, P):
    rs, ll = [], []
    for _, a, b in P:
        lp = logp_fn(a).copy(); lp[a] = -np.inf
        lp -= np.logaddexp.reduce(lp[np.isfinite(lp)])
        rs.append((lp > lp[b]).sum() + 1); ll.append(lp[b])
    rs = np.array(rs); return np.median(rs), np.mean(rs <= 10), -np.mean(ll) / np.log(2)

def models(P):
    lpr, big = prior(P), bigram(P)
    return lpr, big
# tune on validation (fit on `fit`), report on test (fit on all training)
lpr, big = models(fit)
best_beta = max(np.linspace(0, 0.004, 41), key=lambda b: -evaluate(lambda a: lpr - b * D[a] ** 2, vl)[2])
def smooth(big, h):
    Kw = np.exp(-D ** 2 / (2 * h * h)); Kw /= Kw.sum(1, keepdims=True); return Kw @ big
grid = [(h, lam) for h in [10, 20, 30, 40, 60] for lam in [0.0, 0.25, 0.5, 0.75]]
best_h, best_l = max(grid, key=lambda g: -evaluate(
    lambda a: np.log((1 - g[1]) * big[a] + g[1] * smooth(big, g[0])[a] + 1e-12), vl)[2])
lpr, big = models(trn); sm = smooth(big, best_h)
print(f"space from training text only; {len(te)} held-out steps; tuned beta={best_beta:.4f}, h={best_h}, mix={best_l}")
rows = {
    "frequency only": lambda a: lpr,
    "Gaussian around current word (full distances)": lambda a: lpr - best_beta * D[a] ** 2,
    "bigram table (memorized)": lambda a: np.log(big[a] + 1e-12),
    "bigram + Gaussian-kernel smoothing in Galileo space": lambda a: np.log((1 - best_l) * big[a] + best_l * sm[a] + 1e-12),
}
for name, fn in rows.items():
    med, top10, bits = evaluate(fn, te)
    print(f"  {name:52s} median rank {med:5.1f}  top-10 {top10:5.1%}  {bits:.3f} bits/word")

# Mantel: do geometric neighbours share a position habit?
relpos = collections.defaultdict(list)
for s in sents[:cut]:
    for k, w in enumerate(s):
        if w in idx: relpos[idx[w]].append(k / (len(s) - 1))
y = np.array([np.mean(relpos[i]) for i in range(N)])
iu = np.triu_indices(N, 1)
dy = np.abs(y[:, None] - y[None, :])[iu]; dd = D[iu]
r = np.corrcoef(dy, dd)[0, 1]
null = []
for _ in range(2000):
    p = rng.permutation(N); null.append(np.corrcoef(np.abs(y[p][:, None] - y[p][None, :])[iu], dd)[0, 1])
null = np.array(null)
print(f"\nMantel test, position-habit difference vs Galileo distance: r = {r:.3f}, "
      f"null 99th pct {np.quantile(null, .99):.3f}, p = {(1 + (null >= r).sum()) / 2001:.4f}")
