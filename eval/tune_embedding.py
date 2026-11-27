"""
Choose the embedding classifier's MIN_SCORE and MARGIN without touching the test set:
leave-one-out over the example bank (each example is classified against all the others).

    python -m eval.tune_embedding
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from f1rag.classify import _embedder
from f1rag.intent_bank import BANK


def main():
    texts, labels = [], []
    for k, v in BANK.items():
        texts += v
        labels += [k] * len(v)
    M = _embedder().encode(texts, normalize_embeddings=True)
    S = M @ M.T
    np.fill_diagonal(S, -1)
    intents = list(BANK)
    best_per = np.stack([S[:, [j for j, l in enumerate(labels) if l == k]].max(1) for k in intents], 1)
    order = np.argsort(-best_per, 1)
    top, second = best_per[np.arange(len(texts)), order[:, 0]], best_per[np.arange(len(texts)), order[:, 1]]
    pred = np.array(intents)[order[:, 0]]
    gold = np.array(labels)
    print("min_score margin | answered  accuracy_when_answered  overall_correct")
    results = []
    for ms in (0.35, 0.40, 0.45, 0.50, 0.55):
        for mg in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06):
            ans = (top >= ms) & (top - second >= mg)
            acc = (pred[ans] == gold[ans]).mean() if ans.any() else 0
            overall = ((pred == gold) & ans).mean()
            results.append((overall, acc, ms, mg))
            print(f"  {ms:.2f}     {mg:.2f}   | {ans.mean():.2f}      {acc:.3f}                  {overall:.3f}")
    # prefer high accuracy-when-answered (a wrong route is worse than a rephrase), then coverage
    good = [r for r in results if r[1] >= 0.85] or results
    overall, acc, ms, mg = max(good, key=lambda r: (r[0], r[1]))
    print(f"\nchosen MIN_SCORE={ms} MARGIN={mg} (answered-accuracy {acc:.3f}, overall {overall:.3f})")


if __name__ == "__main__":
    main()
