> Historical review of the pre-0.3 implementation. For current behavior, see the [Delacroix model guide](../README.md).

# Does Galileo do what Woelfel intended?

A term-by-term review of the GUI against Woelfel & Fink (1980), *The Measurement
of Communication Processes: Galileo Theory and Method*, the Catpac II manual,
and the design brief (`GALILEO_RUST_PROMPT.md`).

**How this was made.** Four reviewers each read one area of the code. Four
skeptics then tried to refute every verdict by opening the cited lines; where a
skeptic corrected a verdict or a claim, the correction is used here. File
references are relative to `crates/delacroix-core/src` unless they name another
crate. Nobody could fetch the Catpac II manual itself (its site refused the
connection), so claims about its exact definitions are marked *unverified*.

**Verdict scale:** faithful · mostly faithful · partial · deviates · not a
Woelfel concept (an invention of this program, judged only on whether it works).

---

## The five most important findings

1. **The default distance rule creates the curvature it then reports.** The
   map is built from `D = criterion · (1 − r)`, where `r` is the correlation of
   two concepts' link profiles (`space.rs:102-115`, default in `config.rs:188`).
   The profiles are standardized to unit length (`accel.rs:46-59`), so
   `1 − r = ½‖zᵢ − zⱼ‖²`: a *squared* Euclidean distance used as a distance.
   Squared distances break the triangle inequality whenever a triangle of
   profiles is obtuse, which forces negative eigenvalues. Under the default
   rule, **every imaginary axis, the whole warp factor above 1, and the whole
   "most inconsistent concepts" list are artefacts of the formula**, not curved
   meaning in the text. (The README's "warp 1.235 with 69 imaginary axes" for
   *The Green Mile* is one of these artefacts.) Woelfel's point was that
   imaginary axes are an *empirical* finding.
   **Fix:** `D = criterion · √(2(1 − r))`, the true Euclidean distance between
   profiles. Curvature can then come only from the data.
   **Status: fixed.** The rule is now `criterion · √(1 − r)` (the same distance
   scaled by 1/√2, so unlinked words stay at `criterion`). A property test
   checks that any link matrix now gives warp 1, no imaginary axes and no
   broken triangles; measured warp is 1.0000 on the sample and on a 4 MB text.
   The consequence: under the default rule the space is always flat, so warp,
   imaginary axes and inconsistency only carry information under `Direct`.

2. **The imaginary half of the space has no effect on anything you see or do.**
   The 2D map, all message dynamics, reply selection, the Self tab and the
   Activations `d` column use the real axes only (`dynamics.rs:13`). Only the
   Eigenvalues tab and the message generator (AMG) use the signed metric
   `Σreal Δ² − Σimag Δ²`. So the program measures in one geometry and acts in
   another. Woelfel's messages and self move in the full (Riemann) space.

3. **Messages do not leave a lasting trace.** In Galileo theory (Saltiel &
   Woelfel's inertial model) a received message changes a concept for good,
   diluted by the information already accumulated. Here every concept is tied
   by a spring to a fixed "rest" position learned from the training text
   (`dynamics.rs:113-128`). A chat message's effect starts fading at once, and
   **Train discards it**: chat messages are kept only in the log and are never
   re-applied (`retrain.rs:40-42`). Only "Learn from chat" makes change stick,
   and it does so by retraining on your words rather than by inertia.

4. **The CATPAC classic preset is not yet comparable with Catpac II.** It sets
   the manual's numbers, but:
   * whether "decay 0.9" means *keep* 90% or *lose* 90% is unverified, and the
     code assumes *lose* (`hebb.rs:39`); the manual's "restoring force 0.1"
     (which sums with 0.9 to 1) suggests the opposite;
   * it keeps this program's link forgetting (`weight_decay` 0.001), its
     winner-take-all competition, and the profile distance rule;
   * three of its six settings (cycles, sigmoid, threshold) only affect
     replies, because training never spreads activation.

5. **Mass is counted in a way that inverts Woelfel's inertia in places.**
   Mass is `1 + 0.1 × occurrences` (`retrain.rs:24`). Ordinary messages ("A is
   B") never add mass, only "A remains the same" does. Repeating a significant
   other's label adds mass to SELF but no extra pull (labels are de-duplicated,
   `beliefs.rs:91-93`), so repetition makes you *harder* to influence: the
   opposite of Woelfel's linear-force model.

---

## Reply modes and chat

### Retrieved — *partial*
**What it is.** Galileo answers with one sentence quoted from what it has read:
the sentence whose concepts sit closest to the "thought" your words produced,
with a pull toward sentences near SELF.

**What the code does.** Your words are clamped on at 1.0; activation spreads
through the learned links for 4 cycles; neurons compete; the winners'
activation-weighted centre is the thought. Each sentence is scored
`|sentence − thought| + 0.3·|sentence − SELF|` and the best one wins
(`index.rs:65-80`).

**Against Woelfel.** Spreading activation with competition is CATPAC's
interactive mode, so the *thought* half is genuine. Answering by retrieving a
sentence, and mixing distance-to-topic with distance-to-self, were invented by
the brief: Woelfel's self rule predicts which *option a person chooses* (the
one nearest the self, pp. 163-165), not a weighted sum.

**Gaps.**
* Competition is a hard top-k cut (`activation.rs:127-134`), not CATPAC's graded
  lateral inhibition. The k counts your own query words, so with 8 or more
  query words no associated concept survives and spreading adds nothing.
* Distances ignore the imaginary axes (finding 2).
* The self term is the same for every query, so your own first-person
  sentences are systematically favoured, whatever you asked.
* With Learn from chat on, it can quote back something you typed earlier.

**Fix.** Keep top-k winners separate from the clamped inputs; use the signed
full-space distance; describe `self_weight` as an extrapolation.

### Composed — *not a Woelfel concept*
**What it is.** Galileo fills one of your own sentence "skeletons" (your
sentences with the content words blanked) with the concepts that lit up, in the
word order your writing tends to use. Starts with "(composed in your style)".

**Against Woelfel.** CATPAC learns no word order and Galileo writes no
sentences. Woelfel's Automatic Message Generator outputs a *set of concepts*
("pair X with a + b + c") and a human writes the message. The code says so
itself: "template filling, not language generation" (`style.rs:7`).

**Does it work as a feature?** Weakly. It always takes the most frequent
skeleton that fits (`style.rs:100`), slots ignore part of speech, and the words
used are mostly your own query words, so replies restate the question in a
fixed frame. With Learn from chat on, questions become skeletons too.

**Fix.** Label it as a program feature. A more Galileo-like composer would
render the AMG's concept set for a goal (for example, moving SELF) into a
skeleton.

### Both — *not a Woelfel concept*
Shows the retrieved sentence, then the composed one. Fine as a display option.
On first launch (sample text only, no skeletons) it silently shows just the
retrieved sentence, without the "use Learn my writing first" hint that Composed
mode gives.

### Learn from chat — *partial*
**What it is.** A checkbox, off by default. When on, every line you type
(except `move` / `test` commands) is added as your own writing and Galileo
retrains.

**Against Woelfel.** Reading new text and relearning is legitimate CATPAC.
But in Galileo each received message should become accumulated information,
moving a concept less as its mass grows, and permanently. Here an assertion
works through three channels at once (an immediate force, a re-imprint at
retrain, and new co-occurrences), and is logged twice.

**Gaps and bugs.**
* **Lost lines:** a line sent while a retrain is running is overwritten when
  that retrain finishes (`app.rs:250`, `training.rs:99`).
* Questions are learned as your writing, and can come back as answers.
* "Mom says I am brave" becomes a plain author sentence at retrain: Mom
  herself is pulled into your self-cluster and her significance is ignored.
* Every line triggers a full retrain (Hebbian pass, eigendecomposition,
  clustering).

**Fix.** One channel per message; queue chat documents during training;
exclude questions; keep the speaker for reported labels.

---

## Training, presets and files

### Train — *partial*
**What it is.** Rereads everything loaded with the current settings, rebuilds
the word network and the map, then carries over masses and message history and
glides the map from the old layout to the new one.

**What is faithful.** The sliding window and Hebbian strengthening of
co-active words (CATPAC); full-spectrum Torgerson scaling; rotating the new
space onto the old one before reading motion (Woelfel & Fink pp. 116-119).

**Gaps.**
* The distance rule (finding 1).
* **Recency bias:** every link not refreshed loses 0.1% per window step
  (`weight_decay` 0.001, from the brief), so a link learned 5,000 words ago
  keeps about 0.7% of its strength. On a novel, the map mostly reflects the
  last few thousand words in load order, and a folder loaded later can weaken
  your own writing's links. CATPAC has no link forgetting that we know of.
* Chat-driven change is mostly erased (finding 3), and "forgetting" only
  shrinks current positions, which the next settle undoes.
* Masses are rebuilt from word counts each time (finding 5).

### Galileo preset — *not a Woelfel concept*
The program's own tuning (decay 0.2, 4 cycles, 0–1 neurons, learning rate
0.005). The name suggests Woelfel's method, but Galileo the scaling program had
no neural network; nothing here is more "Galileo" than the classic preset.

The settings text says replies "reach further", but **decay also acts during
training**: with 80% kept per step, a word that has left the window keeps
co-firing (0.8, 0.64, 0.51…), adding about 4 full-strength words to the 7-word
window. That changes the map, not just replies. Because the profile rule
ignores scale, the halved learning rate barely matters; decay is the real
difference between the presets.

**Fix.** Rename it ("Program default" or "Wide context") and say that decay
widens the co-occurrence window.

### CATPAC classic preset — *partial*
See finding 4.
**Fix.** Settle the decay/restoring-force definitions against the manual;
in this preset set `weight_decay = 0`, use a CATPAC-like distance and
competition; show "Custom" when the settings match neither preset (today any
custom configuration displays as "Galileo").

### Save state / Load state / Reset — *not Woelfel concepts*
File handling. Fidelity only needs masses, positions and messages to survive,
and they do. Things to know:
* **Save** writes the settings of the *last Train*, not changes made since in
  Settings, and the file contains the **full text** of every document.
* **Load** replaces your settings without telling you, and leaves the old
  conversation on screen next to a different brain. Version-1 files are
  refused.
* **Reset** has no confirmation.
* **Bug:** neither Load nor Reset checks whether a training is still running.
  If one finishes afterwards, it silently puts the old documents and brain
  back.

---

## Inspector tabs

### Activations — *mostly faithful*
**What it is.** After a question, the concepts that ended up most active, with
a bar (0–1) and `d`, each one's distance from the centre of the thought.

**Against Woelfel.** This is CATPAC's interactive mode: switch words on, cycle
activation through the weights, list what lights up. The `d` column is this
program's own bridge to the map.

**Gaps.** Your own query words always show 1.000 and are not marked as inputs,
so they look like strong associations. Only 8 rows are shown, including your
query words (a 3-word question shows at most 5 associations). `d` is a
real-axis distance and measures a different kind of closeness than the bars.
**Fix:** mark inputs (the code already knows them, `activation.rs:62`).

### Eigenvalues · warp — *partial* (skeptic downgraded from "mostly faithful")
**What it is.** Each eigenvalue is one axis of the map: positive ones are real
axes, negative ones imaginary (where differences subtract from distance). The
**warp factor** is Σpositive ÷ Σall eigenvalues: exactly 1 for a flat
(Euclidean) space, larger as it curves.

**What is faithful.** The maths is right: double-centring, the full spectrum,
imaginary axes kept, the warp ratio in Woelfel's direction (p. 160), a sensible
zero tolerance, and 64-bit precision on both CPU and GPU.

**Why only partial.** What the tab mainly shows is warp and inconsistency,
and under the default distance rule both measure the formula (finding 1). The
"most inconsistent concepts" list then ranks concepts by their share of
*obtuse* triangles in profile space, not by inconsistency of meaning. The
caption "it grows as meaning curves" is misleading as a result.
**Fix:** the √ distance rule; add % of variance and cumulative % per axis, as
Galileo printed.

### Clusters — *mostly faithful*
**What it is.** A family tree of concepts: the two most similar join first,
then the next, until all are one group. These are CATPAC's themes.

**Against Woelfel.** CATPAC runs a Johnson-style hierarchical cluster analysis
on the neural weight matrix, which is what this does (`cluster.rs`, all seven
Lance–Williams methods correct). Average linkage is the brief's choice;
CATPAC's own default may have been "diameter" (complete linkage), *unverified*.

**Gaps.** A flat list, not a dendrogram; clusters come from direct links while
the map uses profiles, so groups need not match what you see on the map; the
caption always says "Average-linkage" even if another method is configured.

### Motion — *mostly faithful*
**What it is.** After a retrain, how far each concept moved, on the real and
the imaginary axes, after rotating the new map onto the old. Concepts named in
chat are "free": left out of the line-up because they are expected to move.

**Against Woelfel.** This is his procedure (pp. 116-119): least-squares
rotation with no scaling, reflection allowed, stable concepts used for the fit,
real and imaginary rotated separately.

**Gaps.** If the number of axes changes between trainings, part of the
rotation is arbitrary and motion can be inflated. It measures the
text-derived spaces, not the message-moved positions on the map, and uses a
different rotation from the one that placed the map. Under the profile rule
adding new words changes every profile, so some motion is vocabulary churn.
If every concept is free, it silently fits on all of them anyway.

### Self — *partial* (skeptic downgraded from "mostly faithful")
**What it is.** Where SELF (you) sits: the 10 nearest and farthest concepts,
SELF-to-"good" when that word exists, one line per significant other ("Mom ×3:
you are brave, SELF moved from 4.10 to 3.90"), and the heaviest concepts.

**Against Woelfel.** The idea is his: the self is a concept in the same space,
self-to-X distances predict behaviour, the self is the heaviest concept, and
significant others' expectations form it (pp. 153, 163-167).

**Gaps.**
* Distances are real-axis only, so in a curved space they are overstated.
* SELF's position is the co-occurrence profile of words near "I", so the
  nearest list tends to fill with verbs (think, feel, want), not traits.
* **Contractions never become SELF:** "I'm", "I've", "you're" are dropped
  (`config.rs:193-194` lists only whole pronouns), so "You're brave" in
  `Mom@3.txt` is silently ignored, and so is most informal writing.
* Possessives do become SELF: "my dog is lazy" pulls you toward "lazy".
* Significant others barely move a heavy SELF: about 8% of the gap at mass 21,
  1% at mass 201 (simulated with the program's constants).
* The before/after numbers can disagree with the map after a retrain or a chat
  message.

### Style — *not a Woelfel concept*
The sentence skeletons behind Composed replies. An honest program feature (the
code says so). Nothing needed for fidelity; present it as a feature.

### Messages — *partial*
**What it is.** A log of every assertion understood, from training text and
chat: "A is B" (converge), "A should be B" (hortatory, half force), "A is not
B" (diverge), "A is like B" and "A remains the same" (adds mass). Typing one
moves concepts on the map.

**Against Woelfel.** A message is a force; "A is B" pulls A and B together
toward their centre of mass (ch. 8, eq. 8.4); lighter (less informed) concepts
move further; associated concepts are dragged along; existential vs hortatory
is his distinction (p. 147).

**Gaps.**
* The spring to a fixed rest (finding 3). For one-sided pulls (labels, "like")
  the lighter concept can end up moving *less*, which reverses the
  inverse-mass rule.
* Only the real axes move.
* Only present tense with a separate is/are/am: "I was", "I'm", "it's" are not
  messages. Words outside the vocabulary silently vanish from a message.
* The 0.5 factors for hortatory and negation and the adverb multipliers are
  invented constants. A negated label pushes SELF away in chat but does
  nothing in training text.
* The log shows labels as "Converge" and training forces unscaled, so it does
  not say what actually happened.

**Fix.** Use Saltiel & Woelfel's inertial update directly,
`x_new = (m·x + F·target)/(m + F)`, and keep the change. (The reviewer's first
suggestion, dropping the `/m`, would make heavy concepts move *further* under
this damping, so the damping must change with it.)

### Message generator (`move` / `test`) — *mostly faithful*
Searches 1–4 concept combinations for the one whose pull points closest to
the target direction under the signed metric, and reports the angle and the %
of change needed: Woelfel & Fink ch. 9. Two caveats: it only combines concepts
from the 12 best single concepts, so it can miss the best message; and
`move X toward Y` only *suggests*, while `test` applies it, which the names do
not make clear. The `test` angle is close to 0 by construction (a
self-consistency check, as the brief admits), not Woelfel's empirical test.

---

## The SELF decision: on by default, toggle in Settings

Both the reviewer and the skeptic agree.

**Why on.** The self point is central to Woelfel & Fink: attitudes are
distances from it, significant others form it, behaviour follows closeness to
it, and the AMG's classic job is moving something toward it. And being on costs
nothing for ordinary text: SELF can only come from files you load as **Learn my
writing** or **Significant others**; plain training text (a novel, articles,
the built-in sample) never creates it (`text.rs`, `Voice::Text`), so a novel's
narrator "I" is never merged into you.

**What turning it off loses.** The Self tab, the self term in replies, all
significant-other influence, `test X toward self`, and the effect of "I am
brave" in chat. Off is right for pure CATPAC-style text analysis of your own
writing.

**What still needs fixing while it is on:**
* add the contractions (I'm, I've, I'd, I'll, you're, you've…) to the
  pronoun lists;
* drop the possessives (my, mine, your, yours), or map "my X" to X;
* when the toggle is off, the Self tab should say "SELF is switched off in
  Settings" (today it says "use Learn my writing", which will not help);
* the toggle only takes effect at the next Train, and nothing on screen says
  so outside the Settings window.

The CATPAC classic preset does not need to switch SELF off: classic CATPAC
input is plain text, which has no SELF anyway.

---

## Suggested order of fixes

| # | Fix | Why first |
|---|---|---|
| 1 | ~~Distance rule `criterion·√(2(1−r))`~~ **done** | Every warp, imaginary-axis and inconsistency number was an artefact |
| 2 | ~~Lost-chat-line and Load/Reset races~~ **done** | Silent data loss |
| 3 | Contractions → SELF; drop possessives; "SELF is off" message | Small, and most informal writing is currently ignored |
| 4 | Persistent message effects (inertial update; re-apply chat at Train) | Core of Galileo's theory of change |
| 5 | Signed full-space distances in replies, Self tab, map labels | Makes the imaginary axes matter |
| 6 | CATPAC classic: verify decay against the manual; `weight_decay = 0`; "Custom" label | Makes the comparison preset honest |
| 7 | Recency bias: tie `weight_decay` to documents, or 0 by default | Large texts currently remember mostly their last pages |
| 8 | UI honesty: mark query words in Activations; real caption on Clusters; rename Galileo preset | Cheap clarity |

---

## Checked against Woelfel's own manuals and papers

A second pass found the primary sources on the Internet Archive (galileoco.com
itself refuses connections) and a skeptic re-read each one:

* *Catpac for Windows User's Manual* (Woelfel, 1994–98) —
  `web.archive.org/web/20251124072529/http://www.galileoco.com/Manuals/CATPAC3.pdf`
* *Galileo\*CATPAC User Manual and Tutorial* (DOS, rev. June 1993) —
  `web.archive.org/web/20030826165058/http://galileoco.com:80/Manuals/CATPAC.PDF`
* *Galileo\*ORESME*, *Galileo\*PLOT* and the *Galileo* (GALMAN) manuals, 1993
* Saltiel & Woelfel (1975), "Inertia in cognitive processes";
  Woelfel (1993), "Artificial neural networks in policy research";
  Woelfel & Fink (1980) chapters 4–9 (archived as `Galileo measurement book.zip`)

### What the sources settle

| Question | What Woelfel's source says | Effect on this program |
|---|---|---|
| Is "decay 0.9" kept or lost? | A neuron "will lose 90% of its activation each cycle" (Catpac for Windows, pp. 24–25) | The code was **right** (`keep = 1 − decay`). |
| "Restoring force 0.1" | Printed where the decay would go, never defined | Matches the share kept (1 − 0.9); not a separate setting. |
| Does CATPAC forget links? | No weight forgetting is documented; links strengthen with co-activity | **Fixed:** CATPAC classic now sets `weight_decay = 0`. The Galileo preset keeps it, and says so. |
| Default clustering | The 1993 manual runs "the diameter method" automatically; Windows offers seven methods | **Fixed:** CATPAC classic now uses complete (diameter) linkage, and the Clusters tab names the method in use. |
| Does CATPAC spread activation *while reading*? | Yes: active neurons "can in turn activate still other neurons whose … words may not be in the window", for the set number of cycles (pp. 21–22) | **Fixed:** `spread_while_reading` (on in CATPAC classic) spreads activation through the links after each window fires, for `cycles` cycles; a test checks the manual's second-order links appear. Off in the Galileo preset, where training stays fast. |
| Did CATPAC have a self? | Yes: "Zelf-analysis", whose include file lists "I", "Me", "MY" or a name as self-referents (1993 manual, p. 6) | Mapping "I/me/my" to `SELF` is **Woelfel's own practice**; the review's objection to possessives is withdrawn. Contractions ("I'm") remain a gap. |
| How do text and Galileo meet? | CATPAC's weight matrix is "mathematically indistinguishable" from Galileo's centroid scalar products matrix (Woelfel 1993, footnote) | **Open:** Woelfel fed the weights to Galileo *as scalar products*, with no distance step. Neither this program's Profile nor Direct rule is his route. Under his route imaginary axes could be real findings. The exact normalization is not documented. |
| Are message effects permanent? | Base model: a position is the running mean of all messages received, weighted n/(n+p); resistance grows with the number of messages (Saltiel & Woelfel 1975). The damped spring (W&F p. 159) is offered as "perhaps an even more fruitful model" | **Gap stands:** here concepts spring back to a fixed rest learned from the text. |
| What is mass? | Proportional to the number of messages received; later work relates it to word frequency (McIntosh & Woelfel) | Frequency-based mass has **some support**; ordinary messages should still add mass. |
| Imaginary axes | Not "solely the result of random error" (W&F p. 73); distances subtract imaginary squared differences (p. 77); the AMG uses the metric tensor (p. 173). The Galileo V5.5 manual cautions against using imaginary-distance messages commercially. | **Gap stands:** the map, dynamics and replies use real axes only. |
| AMG search | "V55 calculates all possible message strategies" of 1–4 concepts, prints only improving ones, ranks the ten best (GALMAN) | **Gap:** this program only combines a pool of the 12 best single concepts. |
| Measuring the self | "Include some word or term designating the self among the list of objects" (W&F p. 123); behaviour frequency is inversely proportional to distance from self; significant others' averaged expectations predict the self (pp. 163–170) | Consistent with what this program does. |

### What the original programs looked like

DOS (1990–93): a royal-blue menu panel beside a black 3D plot with a magenta
floor grid, function-key commands (F1 Network Analysis, F10 run). Windows
(1994–98): Windows 3.1/95 MDI programs with navy title bars, grey dialogs and
toolbars, white workspaces, and results in Courier printout tables; ThoughtView
drew on white by default with a button to flip to black. This program's
interface now follows the Windows look: grey 3D-face panels, navy captions and
selection, square black-edged buttons, MS Sans Serif text and Courier New for
numbers.

### Updated fix list

| # | Fix | Source |
|---|---|---|
| 1 | ~~Spread activation through the network while reading~~ **done** (CATPAC classic) | Catpac for Windows pp. 21–22 |
| 2 | Offer Woelfel's route: treat the weights as the centroid scalar products matrix | Woelfel 1993 |
| 3 | Message effects persist (running-mean / inertial update); every message adds mass | Saltiel & Woelfel 1975 |
| 4 | Exhaustive AMG search over 1–4 concepts | GALMAN |
| 5 | Signed full-space distances in replies, Self tab and dynamics | W&F p. 77 |
| 6 | Contractions → `SELF` | — |
