# A Gaussian sentence interpreter for Galileo

Research notes for a proposed layer. The layer would learn how a training text
builds its sentences, relate that to where the concepts sit in the Galileo
space, and compose new sentences in the same style. It would also discover new
sentence patterns over time.

Nothing here is wired into the app yet. This folder holds the design, the tests
behind it, and the scripts to rerun them on any text.

## What the tests found

Both scripts build a CATPAC-style space: 7-word window over content words,
direct normalized association, classical MDS. They then ask whether sentence
structure shows up in the geometry. Every test is compared against a shuffled
null, so a pattern only counts if it beats chance. This guards against
apophenia, seeing faces in clouds.

| Test | The Green Mile | Gerald's Game | Verdict |
|---|---|---|---|
| Flow: do sentences move one way through the space? | p = 0.0005 | p = 0.0005 | Real in both books |
| Do geometric neighbours share a sentence-position habit? (Mantel) | r = -0.01, p = 0.65 | r = 0.03, p = 0.13 | No |
| True next content word in the top 10: frequency / Gaussian around current word / memorized word order | 23% / 26% / 38% | 20% / 25% / 35% | Geometry helps a little; order needs the forward links |
| Surprise on unseen text: memorized order, then the same smoothed by Galileo distance | 6.48, then 6.40 bits/word | 6.68, then 6.61 bits/word | Geometric smoothing is best |

**The flow arrow.** Consecutive content words step in a consistent direction
through the space. One pole holds characters and thinking words; the other
holds physical objects and places. That is subject-then-object word order,
showing up as a direction.

| Book | Start of sentence | End of sentence |
|---|---|---|
| The Green Mile | percy, think, know, dean, harry | face, bunk, side, mile |
| Gerald's Game | jessie, ruth, want, think, mind | dark, fingers, glass, shelf |

**Position is not stored in the geometry.** Words that sit near each other do
not take similar positions in sentences. Co-occurrence is symmetric, so the
space cannot know which word came first.

**What geometry is good for is generalizing.** Blending the memorized word-order
table across nearby concepts gave the lowest surprise on held-out text in both
books. In other words, geometry lets the bot make plausible combinations it
never read. Raw memorized order still ranks the exact next word best.

**Design consequence.** The interpreter learns order from the text (sentence
frames, forward links). It uses the geometry for meaning, plausibility and
generalization, with the flow arrow as a soft hint about order.

Full output is in [RESULTS.md](RESULTS.md).

## Woelfel's model is already Gaussian

These are exact identities, not analogies.

1. **Accumulated information is Bayesian updating.** Treat a concept's position
   as a Gaussian with precision N, its accumulated information. Combine it with
   messages t_k of precision n_k. The posterior mean is
   `(N·x_old + Σ n_k·t_k) / (N + Σ n_k)` and the posterior precision is
   `N + Σ n_k`. This is the Saltiel–Woelfel inertia model (1975): mass *is*
   precision.

   Forgetting enters as process noise q between trainings:
   `N' = 1 / (1/N + q)`. That is a Kalman filter, and it caps mass at `1/q`,
   so old beliefs stay movable.
2. **The mass-weighted centre is a product of Gaussians.** Multiplying
   Gaussians gives a precision-weighted mean, which is eq. 8.4. Compound
   concepts and metaphors become principled blends.
3. **The oscillator plus noise is the Langevin equation.**
   `m·a + C·v + K·x = F + noise` settles into a Gaussian around `F/K` with
   variance `T/K`. Adding noise to Woelfel's eq. 8.10 therefore gives a
   creativity temperature T with a physical meaning.

## Algorithms, in order of value for effort

| Algorithm | Role in the bot | Effort |
|---|---|---|
| Kalman / accumulated-information update | Replaces the heuristic spring settings. Every concept and slot gets a position and an uncertainty. | Small |
| Gaussian concept clouds (Vilnis & McCallum 2015) | Each concept is a mean plus covariance; the covariance comes from bootstrap resampling of sentences. KL divergence between clouds is asymmetric, giving "X is a kind of Y". | Small |
| Gaussian-kernel smoothing of the forward links | Nearby concepts share what tends to follow them. This was the best model in the tests above. | Small |
| Product of experts (Hinton 2002) | Multiplies constraints: sentence slot × input topic × previous word × fit to SELF. | Small |
| Gaussian HMM over sentence frames | Hidden states are slots in the author's sentence templates. Each slot is a Gaussian over Galileo space showing where its words live. Slots are learned from the text, as the tests require. | Medium |
| Dirichlet-process growth (Rasmussen 1999; HDP-HMM, Fox et al. 2011) | Opens a new frame or slot type when a sentence fits none of the existing ones. This is the "finds new patterns over time" part. Each new pattern must beat a shuffle null before use, because HDP-HMMs tend to create redundant states. | Medium |
| Langevin sampling with rounding (Diffusion-LM, Li et al. 2022) | Fills slots by letting points drift at temperature T, then snapping to the nearest neuron. Diffusion-LM learns its denoiser with a neural network; here the density comes from the Galileo space itself, which keeps the no-neural-network rule. | Medium |
| Metropolis-Hastings editing (CGMH, Miao et al. 2019) | Refines a draft by swapping, inserting and deleting words. The constraints are "mention the input's concepts" and "land near SELF". | Medium |
| GP-UCB curiosity (Srinivas et al. 2010) | With ratings of outputs, tries the combinations the model is least sure of. | Later |
| Gaussian splatting in ThoughtView (Kerbl et al. 2023) | Draws each concept as an anisotropic blob sized by its uncertainty. | Later |
| Gaussian LDA; GP dynamical models | Topic clouds; a smooth nonlinear alternative to MDS. Both are heavier than needed now. | Later |

## Proposed pipeline

1. **Learn.** The author's writing becomes sentence frames, taken from the
   existing style composer. Each frame's slots become Gaussians in Galileo
   space. Every update follows the accumulated-information law, and the
   Dirichlet process adds frames when something new appears.
2. **Interpret.** The input becomes a Gaussian around its concepts, together
   with SELF.
3. **Compose.** Pick a frame. For each slot, multiply three Gaussians: the slot
   cloud, the input cloud, and the smoothed "what follows" cloud. Add a slight
   tilt along the flow arrow. Sample at temperature T and snap each point to a
   word.
4. **Refine.** Apply Metropolis-Hastings edits, scored by the automatic message
   generator's fit to SELF.

## Caveats

- Gaussians are only well defined on the real axes. The imaginary axes of a
  curved Galileo space need separate treatment.
- The first 10 axes held only 20–29% of the real variance. Full distances
  predicted the next word better, so the interpreter should use full distances
  rather than a truncated projection.
- The tests used two novels by one author. Rerun them on your own writing
  before trusting the flow arrow there.

## Rerun the tests

Run from the repository root. Python 3 needs numpy, scipy and scikit-learn.
Book texts are not stored in the repo.

```
python3 research/gaussian-interpreter/geometry_vs_syntax.py path/to/book.txt
python3 research/gaussian-interpreter/next_word.py path/to/book.txt
```

Optional arguments: an exclude file (default: the app's `exclude.rs`), the
neuron count (default 120) and, for the first script, the axis count
(default 10).

## References

- Saltiel, J. & Woelfel, J. (1975). Inertia in cognitive processes: The role of accumulated information in attitude change. *Human Communication Research* 1(4): 333–344.
- Danes, J. E., Hunter, J. E. & Woelfel, J. (1978). Mass communication and belief change: A test of three mathematical models. *Human Communication Research* 4: 243–252.
- Woelfel, J. & Fink, E. L. (1980). *The Measurement of Communication Processes: Galileo Theory and Method.* Academic Press.
- Vilnis, L. & McCallum, A. (2015). Word representations via Gaussian embedding. ICLR. https://arxiv.org/abs/1412.6623
- Das, R., Zaheer, M. & Dyer, C. (2015). Gaussian LDA for topic models with word embeddings. ACL. https://aclanthology.org/P15-1077/
- Rasmussen, C. E. (1999). The infinite Gaussian mixture model. NIPS 12: 554–560.
- Fox, E. B., Sudderth, E. B., Jordan, M. I. & Willsky, A. S. (2011). A sticky HDP-HMM with application to speaker diarization. *Annals of Applied Statistics* 5(2A): 1020–1056.
- Li, X. L., Thickstun, J., Gulrajani, I., Liang, P. & Hashimoto, T. (2022). Diffusion-LM improves controllable text generation. NeurIPS. https://arxiv.org/abs/2205.14217
- Miao, N., Zhou, H., Mou, L., Yan, R. & Li, L. (2019). CGMH: Constrained sentence generation by Metropolis-Hastings sampling. AAAI. https://arxiv.org/abs/1811.10996
- Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation* 14(8): 1771–1800.
- Srinivas, N., Krause, A., Kakade, S. & Seeger, M. (2010). Gaussian process optimization in the bandit setting. ICML. https://arxiv.org/abs/0912.3995
- Wang, J. M., Fleet, D. J. & Hertzmann, A. (2005). Gaussian process dynamical models. NIPS 18.
- Kerbl, B., Kopanas, G., Leimkühler, T. & Drettakis, G. (2023). 3D Gaussian splatting for real-time radiance field rendering. *ACM Transactions on Graphics* 42(4).
