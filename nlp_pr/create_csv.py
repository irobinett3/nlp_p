import sqlite3, pandas as pd
from pathlib import Path

DB = "riskradar_ingest.db"
OUT = "risk_label_sample.csv"
N_TOTAL = 90
MIN_LEN = 300
SOURCES = ["SEC", "PressRelease", "News", "Transcript"]  # adjust if needed
RNG = 42

with sqlite3.connect(DB) as con:
    df = pd.read_sql(
        """
        SELECT id, company, ticker, source, title, url, published_at, raw_text
        FROM documents
        WHERE raw_text IS NOT NULL AND LENGTH(raw_text) >= ?
        ORDER BY COALESCE(published_at, fetched_at) DESC
        """,
        con,
        params=(MIN_LEN,),
    )

print(f"Loaded {len(df)} docs after length>={MIN_LEN} filter.")
print("Counts by source:\n", df["source"].value_counts(dropna=False), "\n")

# If there are zero docs, fail early with a clear message.
if len(df) == 0:
    raise SystemExit("No documents meet the filter. Try lowering MIN_LEN or re-running ingestion.")

# Try to balance across sources, but never request more than available.
parts = []
per_source_target = max(1, N_TOTAL // max(1, len(SOURCES)))
for src in SOURCES:
    pool = df[df["source"] == src]
    take = min(per_source_target, len(pool))
    if take > 0:
        parts.append(pool.sample(take, random_state=RNG))
        print(f"Sampled {take} from source={src} (pool={len(pool)}).")
    else:
        print(f"Skipping source={src} (pool=0).")

sample = pd.concat(parts, ignore_index=True) if parts else df.head(0)
print(f"After balanced sampling: {len(sample)} rows.")

# Top up from the remaining pool—never ask for more than exists.
remaining_pool = df[~df["id"].isin(sample["id"])]
need = max(0, N_TOTAL - len(sample))
take = min(need, len(remaining_pool))
if take > 0:
    sample = pd.concat(
        [sample, remaining_pool.sample(take, random_state=RNG)],
        ignore_index=True,
    )
print(f"Topped up {take}; final sample size: {len(sample)} (target={N_TOTAL}).")

# If df is extremely small, we may not reach N_TOTAL; that's fine—just warn.
if len(sample) < N_TOTAL:
    print(f"Warning: only {len(sample)} docs available to export (requested {N_TOTAL}).")

# Add short excerpt for fast labeling
sample["text_excerpt"] = sample["raw_text"].str.slice(0, 1200)

# Add empty label columns
for col in ["Legal", "Regulatory", "Financial", "Operational", "Governance"]:
    sample[col] = ""

# Optional: sort to mix sources
sample = sample.sample(frac=1.0, random_state=RNG).reset_index(drop=True)

sample.to_csv(OUT, index=False)
print(f"Wrote {OUT}")