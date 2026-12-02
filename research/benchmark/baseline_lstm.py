"""Back-propagation comparison model for the Delacroix benchmark.

Trains a small LSTM language model by back-propagation on exactly the token
stream Delacroix learned from (``delacroix-cli benchmark ... --tokens``), with
the same vocabulary, sized so its parameters take the same number of bytes as
the tables Delacroix's scorers use. It is then judged by exactly the rules of
``benchmark.rs``: rankings only, ties broken at random, next token, next
content word, and rebuilding each held-out sentence from its first tokens.

    pip install torch
    python baseline_lstm.py tokens.json --out lstm_report.json

The report has the shape of Delacroix's, so viewer.html can show both side by side.
"""

import argparse
import json
import math
import time

import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, vocab, hidden, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x, state=None):
        y, state = self.lstm(self.drop(self.embed(x)), state)
        return self.out(self.drop(y)), state


def hidden_for(budget_bytes, vocab):
    """Largest hidden size whose float32 parameters fit the budget:
    V·H (embedding) + 8H² + 8H (LSTM) + H·V + V (output)."""
    params = budget_bytes / 4
    a, b, c = 8.0, 2.0 * vocab + 8.0, vocab - params
    return max(4, int((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)))


def rank_of(scores, target):
    """Chance of a top-1 hit, top-5 hit, reciprocal rank, expected rank (as benchmark.rs)."""
    t = scores[target]
    above = int((scores > t).sum())
    tied = int((scores == t).sum()) - 1
    within = lambda k: 0.0 if above >= k else min(1.0, (k - above) / (tied + 1))
    rr = sum(1.0 / (above + 1 + j) for j in range(tied + 1)) / (tied + 1)
    return within(1), within(5), rr, 1.0 + above + tied / 2.0


def mean(v):
    m = max(len(v), 1)
    return {"positions": len(v), "top1": sum(x[0] for x in v) / m, "top5": sum(x[1] for x in v) / m, "mrr": sum(x[2] for x in v) / m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokens")
    ap.add_argument("--out", default="lstm_report.json")
    ap.add_argument("--budget-bytes", type=int, help="override the memory budget from tokens.json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--show", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    tk = json.load(open(args.tokens, encoding="utf-8"))
    V, content, end, other, prompt = len(tk["surfaces"]), tk["content"], tk["end"], tk["other"], tk["prompt"]
    budget = args.budget_bytes or tk["budget_bytes"]
    H = hidden_for(budget, V)
    model = LSTM(V, H, args.dropout)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"vocabulary {V}, hidden {H}, {n_params} parameters = {4 * n_params} bytes (budget {budget})")

    # Training stream; the last 5% is held back to stop training when it stops improving.
    train = torch.tensor([end] + tk["train"], dtype=torch.long)
    cut = int(len(train) * 0.95)
    fit, val = train[:cut], train[cut:]

    def batches(stream):
        n = (len(stream) - 1) // args.batch
        x = stream[: n * args.batch].view(args.batch, n)
        y = stream[1 : n * args.batch + 1].view(args.batch, n)
        for i in range(0, n, args.seq):
            yield x[:, i : i + args.seq], y[:, i : i + args.seq]

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, patience, started = float("inf"), None, 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        state = None
        for x, y in batches(fit):
            if state is not None:
                state = tuple(s.detach() for s in state)
            logits, state = model(x, state)
            loss = loss_fn(logits.reshape(-1, V), y.reshape(-1))
            opt.zero_grad()
            loss.backward()  # back-propagation through time
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            logits, _ = model(val[:-1].unsqueeze(0))
            v = loss_fn(logits[0], val[1:]).item()
        print(f"epoch {epoch + 1}: held-back loss {v:.3f}")
        if v < best:
            best, best_state, patience = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 2:
                break
    model.load_state_dict(best_state)
    model.eval()
    train_seconds = time.time() - started

    # Held-out text: one pass, the state after every position kept.
    test = tk["test"]
    word = lambda t: "." if t == end else tk["surfaces"][t]
    words = lambda ts: " ".join(word(t) for t in ts)
    with torch.no_grad():
        inputs = torch.tensor([end] + test, dtype=torch.long).unsqueeze(0)
        emb = model.embed(inputs)
        h = torch.zeros(1, 1, H)
        c = torch.zeros(1, 1, H)
        states, logits = [], []
        for i in range(inputs.shape[1]):
            states.append((h, c))
            y, (h, c) = model.lstm(emb[:, i : i + 1], (h, c))
            logits.append(model.out(y[0, 0]))
        # logits[i] predicts test[i]; states[i + 1] is the state after reading test[i].

    def scores_at(lg):
        s = lg.clone()
        s[other] = -math.inf
        return s

    a_ranks, b_ranks, shown = [], [], []
    starts = [i for i in range(len(test)) if i == 0 or test[i - 1] == end]
    import bisect

    k = 0
    for i, target in enumerate(test):
        if target == other:
            continue
        s = scores_at(logits[i])
        a_ranks.append(rank_of(s, target))
        if target < content:
            b_ranks.append(rank_of(s[:content], target))
        if k < args.show:
            start = starts[bisect.bisect_right(starts, i) - 1]
            order = torch.argsort(s, descending=True)[:5].tolist()
            top = [[word(t), float(s[t])] for t in order]
            shown.append({"context": words(test[start:i]), "target": word(target), "models": [["lstm_backprop", top, rank_of(s, target)[3]]]})
        k += 1

    # Reconstruction: same sentences, same prompt, always the best candidate.
    rebuilt, sentences = [], []
    with torch.no_grad():
        for start in starts:
            stop = next((j for j in range(start, len(test)) if test[j] == end), len(test))
            sentence = test[start:stop]
            if len(sentence) <= prompt or other in sentence:
                continue
            want = sentence[prompt:] + [end]
            # Logits for the first generated token, and the state that produced them.
            lg, state = logits[start + prompt], states[start + prompt + 1]
            said = []
            while len(said) < len(want):
                nxt = int(torch.argmax(scores_at(lg)))
                said.append(nxt)
                if nxt == end:
                    break
                y, state = model.lstm(model.embed(torch.tensor([[nxt]])), state)
                lg = model.out(y[0, 0])
            right = sum(a == b for a, b in zip(want, said))
            pre = 0
            for a, b in zip(want, said):
                if a != b:
                    break
                pre += 1
            rebuilt.append((right, len(want), said == want, pre / len(want)))
            if len(sentences) < args.show:
                lead = words(sentence[:prompt])
                sentences.append({"original": f"{lead} {words(want)}", "models": [["lstm_backprop", f"{lead} {words(said)}"]]})

    m = max(len(rebuilt), 1)
    report = {
        "model": "lstm_backprop",
        "memory": {"total_bytes": 4 * n_params, "hidden": H, "parameters": n_params, "train_seconds": train_seconds},
        "tokens_scored": len(a_ranks),
        "out_of_vocabulary": 1 - len(a_ranks) / max(len(test), 1),
        "results": [{
            "name": "lstm_backprop",
            "next_token": mean(a_ranks),
            "next_content_word": mean(b_ranks),
            "reconstruction": {
                "sentences": len(rebuilt),
                "token_accuracy": sum(r[0] for r in rebuilt) / max(sum(r[1] for r in rebuilt), 1),
                "exact": sum(r[2] for r in rebuilt) / m,
                "prefix": sum(r[3] for r in rebuilt) / m,
            },
        }],
        "positions": shown,
        "sentences": sentences,
    }
    json.dump(report, open(args.out, "w", encoding="utf-8"))
    r = report["results"][0]
    print(f"next-token top1 {r['next_token']['top1']:.3f}   content top1 {r['next_content_word']['top1']:.3f} "
          f"top5 {r['next_content_word']['top5']:.3f} mrr {r['next_content_word']['mrr']:.3f}   "
          f"rebuilt {r['reconstruction']['token_accuracy']:.3f} exact {r['reconstruction']['exact']:.3f}")
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
