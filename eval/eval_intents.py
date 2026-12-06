"""
Intent comparison (Section 1.a / report): accuracy + confusion matrix for the rule-based, the embedding
and the hybrid classifier on the labelled set. "Please rephrase" counts as wrong (label REPHRASE).

    python -m eval.eval_intents
Writes eval/results/intent_*.csv, intent_confusion_*.png and intent_summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

from eval.intent_testset import FOLLOWUP_TESTSET, HELDOUT_TESTSET, INTENT_TESTSET
from f1rag.classify import get_classifier
from intents import INTENTS

OUT = Path(__file__).resolve().parent / "results"
LABELS = list(INTENTS) + ["REPHRASE"]


def run(method: str) -> pd.DataFrame:
    clf = get_classifier(method)
    rows = []
    for subset, items in (("main", INTENT_TESTSET), ("followup", FOLLOWUP_TESTSET), ("heldout", HELDOUT_TESTSET)):
        for q, gold, last in items:
            r = clf.classify(q, last)
            rows.append({"subset": subset, "question": q, "gold": gold, "last_intent": last,
                         "pred": r.intent or "REPHRASE", "score": r.score, "method": r.method})
    df = pd.DataFrame(rows)
    df["correct"] = df.gold == df.pred
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Intent classification comparison", "",
             f"Labelled set: {len(INTENT_TESTSET)} questions ({len(INTENT_TESTSET)//len(INTENTS)} per intent) "
             f"+ {len(FOLLOWUP_TESTSET)} follow-ups + {len(HELDOUT_TESTSET)} held-out questions (written after all "
             f"tuning, never used to change the classifiers).", "",
             "| Method | Accuracy (main set) | Accuracy (follow-ups) | Rephrase requests | Held-out accuracy |",
             "|---|---|---|---|---|"]
    for method in ("rules", "embedding", "hybrid"):
        df = run(method)
        df.to_csv(OUT / f"intent_predictions_{method}.csv", index=False)
        main_df = df[df.subset == "main"]
        acc = accuracy_score(main_df.gold, main_df.pred)
        fu = df[df.subset == "followup"].correct.mean()
        ho = df[df.subset == "heldout"].correct.mean()
        lines.append(f"| {method} | {acc:.3f} | {fu:.3f} | {(main_df.pred == 'REPHRASE').sum()} | {ho:.3f} |")
        cm = confusion_matrix(main_df.gold, main_df.pred, labels=LABELS)
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(OUT / f"intent_confusion_{method}.csv")
        fig, ax = plt.subplots(figsize=(10, 9))
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, xticks_rotation=60, colorbar=False,
                                                               cmap="Blues")
        ax.set_title(f"Intent confusion matrix - {method} (accuracy {acc:.2f})")
        fig.tight_layout()
        fig.savefig(OUT / f"intent_confusion_{method}.png", dpi=120)
        plt.close(fig)
        wrong = main_df[~main_df.correct]
        print(f"\n=== {method}: accuracy {acc:.3f}, follow-ups {fu:.3f}")
        for r in wrong.itertuples():
            print(f"  [{r.gold} -> {r.pred}] {r.question}")
    (OUT / "intent_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
