"""Does a word's place in Galileo space predict where it goes in a sentence?

Builds a CATPAC-style space from a training text (7-word window over content
words, direct normalized association, classical MDS), then runs three tests,
each against a null that would catch apophenia (seeing patterns in noise):

  A. Smoothness: do geometric neighbours share a position-in-sentence habit?
     Gaussian-process regression of each word's mean sentence position on its
     coordinates, leave-one-out R^2, versus a frequency-only model and versus
     shuffled positions.
  B. Flow: do sentences travel in a consistent direction through the space?
     Mean step between consecutive content words, versus random reversal.
  C. Next word: how well does a Gaussian around the current word (and a
     linear-Gaussian, Kalman-style transition) rank the true next content word
     on held-out text, versus frequency alone and versus a bigram table?
"""
import re, sys, collections, warnings
import numpy as np
from scipy.linalg import eigh
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C

warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)
EXCLUDE_RS = "delacroix-rs/crates/delacroix-core/src/exclude.rs"
if len(sys.argv) < 2:
    sys.exit("usage: python3 geometry_vs_syntax.py BOOK.txt [EXCLUDE_RS] [NEURONS=120] [AXES=10]")
book = sys.argv[1]
exclude_rs = sys.argv[2] if len(sys.argv) > 2 else EXCLUDE_RS
N = int(sys.argv[3]) if len(sys.argv) > 3 else 120
K = int(sys.argv[4]) if len(sys.argv) > 4 else 10

src = open(exclude_rs).read()
body = re.search(r'pub const EXCLUDE: &str = "(.*?)";', src, re.S).group(1)
EXCL = set(body.replace("\\\n", " ").replace("\\", " ").split())

text = open(book, encoding="utf-8").read().replace("’", "'").replace("‘", "'")
raw_sents = re.split(r"(?<=[.!?])[\"”]?\s+|\n\s*\n", text)
tok = lambda s: re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower())
sents = [t for t in (tok(s) for s in raw_sents) if len(t) >= 4]
content = lambda w: w not in EXCL and len(w) > 1

freq = collections.Counter(w for s in sents for w in s if content(w))
vocab = [w for w, _ in freq.most_common(N)]
idx = {w: i for i, w in enumerate(vocab)}

# --- CATPAC-style co-occurrence over the content-word stream (window 7) ---
stream = [w for s in sents for w in s if content(w)]
co = np.zeros((N, N))
for t, w in enumerate(stream):
    i = idx.get(w)
    if i is None:
        continue
    for v in stream[t + 1:t + 7]:
        j = idx.get(v)
        if j is not None and j != i:
            co[i, j] += 1
            co[j, i] += 1
f = np.array([freq[w] for w in vocab], float)
A = co / np.sqrt(np.outer(f, f))
D = 100 * (1 - A / A.max())
np.fill_diagonal(D, 0)
J = np.eye(N) - 1 / N
B = -0.5 * J @ (D ** 2) @ J
lam, V = eigh(B)
order = np.argsort(lam)[::-1]
lam, V = lam[order], V[:, order]
pos = lam[lam > 0]
warp = pos.sum() / lam.sum()
X = V[:, :K] * np.sqrt(lam[:K])
print(f"text: {len(sents)} sentences, {len(stream)} content tokens; {N} neurons, {K} real dims")
print(f"space: warp {warp:.3f}, imaginary axes {int((lam < -1e-9).sum())}, "
      f"first {K} dims hold {lam[:K].sum() / pos.sum():.1%} of real variance")

# --- where each neuron sits in sentences ---
relpos = collections.defaultdict(list)
for s in sents:
    for k, w in enumerate(s):
        if w in idx:
            relpos[idx[w]].append(k / (len(s) - 1))
y = np.array([np.mean(relpos[i]) for i in range(N)])
logf = np.log(f)[:, None]

def loo_r2(Z, target):
    k = C(1.0) * RBF(length_scale=np.ones(Z.shape[1]) * np.std(Z, 0).mean() + 1e-9) + WhiteKernel(0.1)
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    t = (target - target.mean()) / target.std()
    gp = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=1, random_state=0).fit(Zs, t)
    Kx = gp.kernel_(Zs)
    Ki = np.linalg.inv(Kx)
    resid = (Ki @ t) / np.diag(Ki)          # exact leave-one-out residuals
    return 1 - (resid ** 2).sum() / ((t - t.mean()) ** 2).sum()

print("\nA. Smoothness: predict each word's mean position in its sentences (0 = start, 1 = end)")
r_geo = loo_r2(X, y)
r_freq = loo_r2(logf, y)
r_both = loo_r2(np.hstack([X, logf]), y)
null = np.array([loo_r2(X, rng.permutation(y)) for _ in range(100)])
print(f"   leave-one-out R^2  geometry {r_geo:.3f} | frequency only {r_freq:.3f} | both {r_both:.3f}")
print(f"   shuffled-position null: mean {null.mean():.3f}, 99th pct {np.quantile(null, .99):.3f}, "
      f"p = {(1 + (null >= r_geo).sum()) / 101:.3f}")
early = [vocab[i] for i in np.argsort(y)[:8]]
late = [vocab[i] for i in np.argsort(y)[-8:]]
print(f"   sentence-early words: {', '.join(early)}")
print(f"   sentence-late words:  {', '.join(late)}")

# --- consecutive content-word steps inside sentences ---
pairs = []
for si, s in enumerate(sents):
    ns = [idx[w] for w in s if w in idx]
    pairs += [(si, a, b) for a, b in zip(ns, ns[1:]) if a != b]
pairs = np.array(pairs)
steps = X[pairs[:, 2]] - X[pairs[:, 1]]

print("\nB. Flow: do sentences move one way through the space?")
m = steps.mean(0)
stat = m @ m
flips = []
for _ in range(2000):
    sg = rng.choice([-1.0, 1.0], size=len(steps))[:, None]
    mm = (steps * sg).mean(0)
    flips.append(mm @ mm)
flips = np.array(flips)
print(f"   {len(steps)} steps; |mean step| = {np.sqrt(stat):.2f} units "
      f"(random-reversal 99th pct {np.sqrt(np.quantile(flips, .99)):.2f}); "
      f"p = {(1 + (flips >= stat).sum()) / 2001:.4f}")
arrow = m / np.linalg.norm(m)
proj = X @ arrow
print(f"   'start' pole: {', '.join(vocab[i] for i in np.argsort(proj)[:8])}")
print(f"   'end' pole:   {', '.join(vocab[i] for i in np.argsort(proj)[-8:])}")
print(f"   correlation of arrow projection with mean sentence position: {np.corrcoef(proj, y)[0, 1]:.2f}")

print("\nC. Next content word on held-out text (last 20% of sentences)")
cut = int(0.8 * len(sents))
tr, te = pairs[pairs[:, 0] < cut], pairs[pairs[:, 0] >= cut]
ftr = np.bincount(np.array([idx[w] for s in sents[:cut] for w in s if w in idx]), minlength=N) + 1.0
lprior = np.log(ftr / ftr.sum())
Xa, Xb = X[tr[:, 1]], X[tr[:, 2]]
# (ii) isotropic Gaussian around the current word
s2 = ((Xb - Xa) ** 2).mean()
# (iii) linear-Gaussian transition x_b = M x_a + c + e,  e ~ N(0, S)
Xa1 = np.hstack([Xa, np.ones((len(Xa), 1))])
W, *_ = np.linalg.lstsq(Xa1, Xb, rcond=None)
R = Xb - Xa1 @ W
S = np.cov(R.T) + 1e-6 * np.eye(K)
Si = np.linalg.inv(S)
# (iv) bigram table with add-one smoothing
big = np.ones((N, N))
for _, a, b in tr:
    big[a, b] += 1
np.fill_diagonal(big, 0)
big /= big.sum(1, keepdims=True)

def ranks(score_fn):
    rs = []
    for _, a, b in te:
        sc = score_fn(a)
        sc[a] = -np.inf
        rs.append((sc > sc[b]).sum() + 1)
    rs = np.array(rs)
    return np.median(rs), np.mean(rs <= 10)

models = {
    "frequency only": lambda a: lprior.copy(),
    "Gaussian around current word": lambda a: lprior - ((X - X[a]) ** 2).sum(1) / (2 * s2),
    "linear-Gaussian transition (Kalman-style)": lambda a: lprior - 0.5 * np.einsum(
        "ij,jk,ik->i", X - (np.append(X[a], 1) @ W), Si, X - (np.append(X[a], 1) @ W)),
    "bigram table (memorized, 120x120 counts)": lambda a: np.log(big[a] + 1e-12),
}
print(f"   {len(te)} held-out steps, {N - 1} candidates each")
for name, fn in models.items():
    med, top10 = ranks(fn)
    print(f"   {name:45s} median rank {med:5.1f}   top-10 hit {top10:.1%}")
