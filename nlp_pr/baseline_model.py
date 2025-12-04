#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RiskRadar baseline v2 (section-aware, negation-aware, source-weighted)

Usage:
  python baseline_model_v2.py --input data.csv --text raw_text --source_col source --output preds.csv
"""
import re
import argparse
import pandas as pd
from typing import Optional, Dict, List

AGENCIES = r"(?:sec|u\.?s\.?\s+securities\s+and\s+exchange\s+commission|ftc|fda|doj|department\s+of\s+justice|ofac|cftc|fca|cfpb|european\s+commission|ecb|bia|hmrc|osfi|bafin|bank\s+of\s+england|pcaob)"
REG_ACTION = r"(?:investigat(?:e|ion)|probe|charged?|enforcement|penalt(?:y|ies)|fine(?:s)?|sanction(?:s)?|consent\s+decree|warning\s+letter|settled\s+with|settlement|consent\s+order|notice\s+of\s+violation)"
FIN_TRIGGER = r"(?:material\s+weakness(?:es)?|restatement|impairment|write-?down|going\s+concern|liquidity\s+risk|profit\s+warning|earnings\s+miss|negative\s+cash\s+flow|covenant\s+breach|default\s+under\s+credit|downgraded|credit\s+rating\s+downgrade)"
FIN_CTX = r"(?:revenue|earnings|cash\s*flow|liquidity|debt|covenant|guidance|loss(?:es)?|profit|margins?|gross\s+margin|operating\s+margin|free\s+cash\s*flow)"
GOV_ROLE = r"(?:ceo|cfo|coo|chief\s+(?:executive|financial|operating)\s+officer|director|board(?:\s+of\s+directors)?|chair(?:man)?|audit\s+committee|compensation\s+committee)"
GOV_EVENT = r"(?:resign(?:ed|ation)?|step(?:s|ped)?\s+down|terminated|removed|appointed|names?|named|promoted|departed|retired|succession|transition|placed\s+on\s+leave)"
OP_TRIGGER = r"(?:layoff(?:s)?|reduction\s+in\s+force|rif\b|recall|outage|service\s+disruption|strike|walkout|plant\s+(?:closure|shutdown)|suspend(?:ed)?\s+operations|production\s+(?:halt|delay)|data\s+breach|ransomware|cyber(?:\s|-)?attack|supplier\s+shortage|recall\s+of\s+products?)"
PROX_10 = r"(?:\b\w+\b\W+){0,10}"
PROX_30 = r"(?:\b\w+\b\W+){0,30}"
NEGATIONS = [
    "no ongoing", "not subject to", "no longer", "resolved", "dismissed", "without merit",
    "not under investigation", "allegations denied", "no evidence", "denied allegations",
    "no material", "immaterial", "not expected to be material"
]
HEDGES = ["may ", "might ", "could ", "potential ", "alleged ", "allegation ", "possible ", "considering "]
SEC_SECTION_HINTS = ["risk factors", "legal proceedings", "management's discussion", "md&a"]

def normalize(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def is_suppressed(text: str, start: int, end: int, window: int = 40) -> bool:
    s = max(0, start - window); e = min(len(text), end + window)
    around = text[s:e]
    if any(n in around for n in NEGATIONS): return True
    left = text[max(0, start-12):start]
    if any(left.endswith(h) for h in HEDGES): return True
    return False

def sec_section_boost(text: str) -> bool:
    head = text[:12000]
    return any(h in head for h in SEC_SECTION_HINTS)

def title_from_row(row, text_col: str) -> str:
    if "title" in row and isinstance(row["title"], str) and row["title"].strip():
        return row["title"].lower()
    return str(row.get(text_col, "") or "").lower()[:200]

def predict_one_balanced_v2(text: str, title: Optional[str], source: Optional[str]) -> Dict[str, int]:
    t = normalize(text)
    ttl = (title or "").lower()
    src = (source or "").lower()
    res = {"Legal":0, "Regulatory":0, "Financial":0, "Operational":0, "Governance":0}

    base_thr = 1
    if src in ("pressrelease", "press", "news"):
        base_thr = 2
    elif src == "sec":
        base_thr = 2
        if sec_section_boost(t):
            base_thr = 1

    # Legal
    legal_patterns = [
        r"\blawsuit(s)?\b", r"\blitigation\b", r"\bsettlement(s)?\b",
        r"\b(subpoena|complaint|indictment|prosecution|legal\s+proceeding|class\s+action|derivative\s+action)\b",
        rf"(?:class\s+action|derivative)\s+{PROX_10}(?:filed|settled|allege)"
    ]
    score = 0
    for pat in legal_patterns:
        for m in re.finditer(pat, t):
            if not is_suppressed(t, m.start(), m.end()):
                score += 1
    if re.search(r"\b(class action|lawsuit|litigation|settlement)\b", ttl):
        score += 1
    res["Legal"] = 1 if score >= base_thr else 0

    # Regulatory
    reg_patterns = [
        rf"\b{AGENCIES}\b{PROX_10}{REG_ACTION}",
        rf"{REG_ACTION}{PROX_10}\b{AGENCIES}\b",
        rf"(?:investigation|probe)\s+by\s+{AGENCIES}",
        rf"charged\s+(?:by|with)\s+{AGENCIES}",
        rf"(?:consent\s+order|consent\s+decree|warning\s+letter)",
    ]
    score = 0
    for pat in reg_patterns:
        for m in re.finditer(pat, t):
            if not is_suppressed(t, m.start(), m.end()):
                score += 1
    if re.search(r"(sec|ftc|fda|doj|probe|investigation|fine|penalty|sanction)", ttl):
        score += 1
    res["Regulatory"] = 1 if score >= base_thr else 0

    # Financial
    fin_patterns = [
        rf"{FIN_TRIGGER}",
        rf"{FIN_TRIGGER}{PROX_10}{FIN_CTX}",
        rf"{FIN_CTX}{PROX_10}{FIN_TRIGGER}",
        rf"(?:missed\s+guidance|lowered\s+guidance|withdrew\s+guidance|profit\s+warning)",
        rf"(?:going\s+concern|substantial\s+doubt\s+about\s+our\s+ability\s+to\s+continue)",
    ]
    score = 0
    for pat in fin_patterns:
        for m in re.finditer(pat, t):
            if not is_suppressed(t, m.start(), m.end()):
                score += 1
    if re.search(r"(guidance|earnings|material weakness|restatement|going concern)", ttl):
        score += 1
    res["Financial"] = 1 if score >= base_thr else 0

    # Operational
    op_patterns = [
        rf"{OP_TRIGGER}",
        rf"(?:supply\s+chain|supplier\s+disruption|manufacturing\s+delay|facility\s+shutdown)",
        rf"(?:incident|accident){PROX_30}(?:factory|warehouse|plant|data\s+center)",
    ]
    score = 0
    for pat in op_patterns:
        for m in re.finditer(pat, t):
            if not is_suppressed(t, m.start(), m.end()):
                score += 1
    if re.search(r"(layoffs?|outage|breach|attack|shutdown|strike)", ttl):
        score += 1
    res["Operational"] = 1 if score >= base_thr else 0

    # Governance
    gov_patterns = [
        rf"{GOV_ROLE}{PROX_10}{GOV_EVENT}",
        rf"{GOV_EVENT}{PROX_10}{GOV_ROLE}",
        rf"(?:board|audit\s+committee|chair){PROX_10}{GOV_EVENT}",
    ]
    score = 0
    for pat in gov_patterns:
        for m in re.finditer(pat, t):
            if not is_suppressed(t, m.start(), m.end()):
                score += 1
    if re.search(r"(executive|leadership)\s+(change|transition)", ttl):
        score += 1
    if re.search(r"(ceo|cfo|director|board|chair).*(resign|appointed|named|steps? down|transition)", ttl):
        score += 1
    res["Governance"] = 1 if score >= base_thr else 0

    return res

def main():
    ap = argparse.ArgumentParser(description="RiskRadar Baseline v2 (negation/section/source aware)")
    ap.add_argument("--input", required=True, help="Input CSV")
    ap.add_argument("--text", default="raw_text", help="Text column")
    ap.add_argument("--source_col", default=None, help="Optional source column")
    ap.add_argument("--output", default="baseline_predictions_v2.csv", help="Output CSV")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if args.text not in df.columns:
        raise ValueError(f"Column '{args.text}' not found in input CSV.")
    sources = df[args.source_col] if args.source_col and args.source_col in df.columns else None

    preds: List[Dict[str,int]] = []
    for i, row in df.iterrows():
        txt = str(row.get(args.text, "") or "")
        ttl = str(row.get("title", "") or "") if "title" in df.columns else txt[:200]
        src = str(sources.iloc[i]) if sources is not None else None
        preds.append(predict_one_balanced_v2(txt, ttl, src))

    pred_df = pd.DataFrame(preds)
    for cat in ["Legal","Regulatory","Financial","Operational","Governance"]:
        df[cat + "_pred"] = pred_df[cat].astype(int)

    df.to_csv(args.output, index=False)
    print(f"✅ Saved baseline predictions to {args.output}")
    print("Columns added:", [c + "_pred" for c in ["Legal","Regulatory","Financial","Operational","Governance"]])

if __name__ == "__main__":
    main()
