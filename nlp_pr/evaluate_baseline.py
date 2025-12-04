#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate RiskRadar baseline predictions.

Usage examples:

# If your CSV already has *_pred columns (from baseline_model.py):
python evaluate_baseline.py --input risk_label_sample_labeled.csv

# If your CSV only has labels + text, and you want this script to generate predictions:
python evaluate_baseline.py --input risk_label_sample_labeled.csv --text raw_text
python evaluate_baseline.py --input risk_label_sample_labeled.csv --text text_excerpt
"""

import argparse
import re
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

CATS = ["Legal","Regulatory","Financial","Operational","Governance"]

# Same keyword rules used in the baseline
KEYWORDS = {
    "Legal": [
        r"\blawsuit(s)?\b", r"\blitigation\b", r"\bsettlement(s)?\b",
        r"\b(subpoena|complaint|indictment|prosecution|legal proceeding)\b",
    ],
    "Regulatory": [
        r"\b(sec|ftc|fda|doj|ofac|fca|cftc)\b",
        r"\b(investigation|enforcement|penalty|fine|sanction|consent decree)\b",
        r"\b(regulator(y|ies)?)\b",
    ],
    "Financial": [
        r"\b(restatement|impairment|write-?down|liquidity risk|profit warning)\b",
        r"\b(loss(es)?|decline in revenue|negative cash flow|going concern)\b",
        r"\b(restructuring charge|earnings miss)\b",
    ],
    "Operational": [
        r"\b(layoff(s)?|plant closure|shutdown|recall|supply chain)\b",
        r"\b(disruption|strike|fire|accident|production delay|outage)\b",
    ],
    "Governance": [
        r"\b(resign(ed|ation)|terminated|leadership change|executive change)\b",
        r"\b(board|director|ceo|cfo|chairman)\b",
        r"\b(whistleblower|governance|scandal|misconduct)\b",
    ],
}
NEGATIONS = [
    "no ongoing", "not subject to", "resolved", "dismissed",
    "without merit", "not under investigation", "allegations denied"
]

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def negated_near(text: str, start: int, end: int, window: int = 40) -> bool:
    s = max(0, start - window)
    e = min(len(text), end + window)
    snippet = text[s:e]
    return any(n in snippet for n in NEGATIONS)

def predict_categories(text: str) -> dict:
    t = normalize(text or "")
    out = {c: 0 for c in CATS}
    for cat, pats in KEYWORDS.items():
        score = 0
        for pat in pats:
            for m in re.finditer(pat, t):
                if not negated_near(t, m.start(), m.end()):
                    score += 1
        out[cat] = 1 if score >= 1 else 0
    return out

def main():
    ap = argparse.ArgumentParser(description="Evaluate baseline predictions against labels.")
    ap.add_argument("--input", required=True, help="Path to input CSV (with labels).")
    ap.add_argument("--text", default=None,
                    help="Text column to generate predictions if *_pred columns are missing (e.g., raw_text or text_excerpt).")
    ap.add_argument("--output", default="baseline_metrics.csv", help="Where to save the metrics table CSV.")
    args = ap.parse_args()

    df = pd.read_csv(args.input)

    # Ground-truth labels must exist
    for c in CATS:
        if c not in df.columns:
            raise ValueError(f"Expected label column '{c}' not found in {args.input}")

    # Decide where predictions come from
    missing_pred = [c for c in CATS if f"{c}_pred" not in df.columns]
    if missing_pred:
        if not args.text:
            raise SystemExit(
                "No *_pred columns found and no --text column specified.\n"
                "Run with --text raw_text (or text_excerpt), or generate predictions first with baseline_model.py."
            )
        if args.text not in df.columns:
            raise ValueError(f"Text column '{args.text}' not found in CSV.")
        # Generate predictions on the fly
        preds = df[args.text].fillna("").apply(predict_categories)
        for c in CATS:
            df[f"{c}_pred"] = preds.apply(lambda d: d[c]).astype(int)

    # Build arrays
    y_true = df[CATS].astype(int).values
    y_pred = df[[f"{c}_pred" for c in CATS]].astype(int).values

    # Per-class metrics
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Averages
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    # Assemble results table
    table = pd.DataFrame({
        "Metric": ["Precision","Recall","F1"],
        "Legal":   [prec[0], rec[0], f1[0]],
        "Regulatory":[prec[1], rec[1], f1[1]],
        "Financial": [prec[2], rec[2], f1[2]],
        "Operational":[prec[3], rec[3], f1[3]],
        "Governance":[prec[4], rec[4], f1[4]],
        "Micro Avg":[p_micro, r_micro, f1_micro],
        "Macro Avg":[p_macro, r_macro, f1_macro],
    })

    # Save and print
    table.to_csv(args.output, index=False)

    # Pretty print
    with pd.option_context('display.max_columns', None, 'display.width', 120):
        print("\n=== Baseline Results (per category + averages) ===")
        print(table.round(3))
        print("\nSupport (positives in ground truth):")
        sup = pd.Series(support, index=CATS)
        print(sup.to_string())

    print(f"\nSaved metrics to {args.output}")

if __name__ == "__main__":
    main()
