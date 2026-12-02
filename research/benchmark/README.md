# Delacroix vs back-propagation: the accuracy benchmark

Woelfel's rule: take the final result and try to regenerate the original data
from it. Here the data is text the models never saw, and each model
regenerates it word by word.

Every measure is a **ranking**. Nothing is divided by a total or turned into a
probability, so the Hebbian model and the back-propagation model are judged
by the same rule (a softmax model ranks exactly as its raw outputs do). Ties
count as if broken at random.

| Measure | What it asks |
|---|---|
| Next token top-1 / top-5 / MRR | Is the word the text has next the model's first choice? In its first five? (MRR: mean of 1/rank) |
| Content top-1 / top-5 / MRR | The same, only where the next word is a concept, choosing among concepts |
| Rebuilt tokens | Given a sentence's first 2 tokens, the model keeps taking its best word: share of positions it gets right |
| Rebuilt exact | Share of sentences rebuilt word for word |

Delacroix is scored four ways: `ngram` (counted word order only),
`hebbian_forward` (the forward links F learned by co-firing), `hebbian_spread`
(CATPAC spreading activation through the links), and `combined` (what
Delacroix speaks with: ln P + focus · activation). The two Hebbian scorers only
predict concepts, so they appear in the content-word and content
reconstruction columns.

## Running it

1. **Hold text out.** Split your corpus into `train.txt` (about 90%) and
   `test.txt` (about 10%). Split at a chapter or document boundary, not at
   random sentences.

2. **Raise the concept limit.** The default `max_neurons` is 120: every other
   content word becomes `<other>` and is not scored. For a paper, use more:

   ```
   delacroix-cli config > cfg.json      # then set "max_neurons": 1000
   delacroix-cli train train.txt --config cfg.json --out model.delacroix
   ```

3. **Score Delacroix and export the same tokens:**

   ```
   delacroix-cli benchmark model.delacroix test.txt --out delacroix_report.json --tokens tokens.json
   ```

4. **Train and score the back-propagation model** on exactly those tokens,
   sized to the same memory (`budget_bytes` in tokens.json):

   ```
   pip install torch
   python baseline_lstm.py tokens.json --out lstm_report.json
   ```

5. **Compare:** open `viewer.html` in a browser and load both reports.

## Fairness notes for the paper

- Same training tokens, same vocabulary, same held-out text, same scoring code
  rules (`benchmark.rs` and `baseline_lstm.py` mirror each other).
- Memory: the LSTM's float32 parameters are sized to the bytes of Delacroix's
  word-order tables plus its two link matrices. Report both, and also try the
  LSTM at half and double that size (`--budget-bytes`) so no one can say the
  size was picked to win.
- Run the LSTM with several `--seed` values and report the spread.
- Report training time for both.
