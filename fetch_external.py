"""fetch_external.py: builds external.parquet (SIC codes + business-description embeddings).

Usage (from the hw4 folder that holds data/):
    pip install requests pandas pyarrow sentence-transformers
    python fetch_external.py your.name@plaksha.edu.in

Cutoffs: established stocks use the latest 10-K / 20-F / 40-F filed before 2026-03-02;
listed companies use the latest S-1 / F-1 (or amendment) filed BEFORE their listing date.
Embeddings: BAAI/bge-base-en-v1.5 at the approved revision, run locally.
"""
import html
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

EMAIL = sys.argv[1] if len(sys.argv) > 1 else None
if not EMAIL:
    sys.exit("Usage: python fetch_external.py your.email@plaksha.edu.in")
HEAD = {"User-Agent": f"Vayun Gupta {EMAIL}", "Accept-Encoding": "gzip, deflate"}
CUT = "2026-03-02"
CACHE = "sec_cache"
os.makedirs(CACHE, exist_ok=True)


def get(url, binary=False):
    key = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9]", "_", url)[-180:])
    if os.path.exists(key):
        with open(key, "rb") as f:
            data = f.read()
        return data if binary else data.decode("utf-8", "ignore")
    for t in range(5):
        r = requests.get(url, headers=HEAD, timeout=60)
        time.sleep(0.15)  # stay well under 10 requests/second
        if r.status_code == 200:
            with open(key, "wb") as f:
                f.write(r.content)
            return r.content if binary else r.content.decode("utf-8", "ignore")
        time.sleep(2 + 2 * t)
    raise RuntimeError(f"{r.status_code} for {url}")


def filings_table(cik10):
    import json
    j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik10}.json"))
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for extra in j["filings"].get("files", []):
        frames.append(pd.DataFrame(json.loads(get("https://data.sec.gov/submissions/" + extra["name"]))))
    return j.get("sic", ""), j.get("sicDescription", ""), pd.concat(frames, ignore_index=True)


def clean(raw):
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    return re.sub(r"\s+", " ", raw)


SECTION = {
    "10-K": [(r"item\s*1\.?\s*business", r"item\s*1a")],
    "20-F": [(r"item\s*4\.?\s*information\s+on\s+the\s+company", r"item\s*4a"),
             (r"business\s+overview", r"organi[sz]ational\s+structure")],
    "40-F": [(r"description\s+of\s+the\s+business", r"risk\s+factors")],
    "S-1": [(r"prospectus\s+summary", r"risk\s+factors"), (r"\bbusiness\b", r"management")],
}


def business_text(txt, form):
    base = form.split("/")[0].replace("F-1", "S-1").replace("10-K405", "10-K")
    for start_pat, end_pat in SECTION.get(base, []):
        best, best_gap = None, -1
        for mt in re.finditer(start_pat, txt, flags=re.I):
            nxt = re.search(end_pat, txt[mt.end():], flags=re.I)
            gap = nxt.start() if nxt else len(txt) - mt.end()
            if gap > best_gap:
                best, best_gap = mt.end(), gap
        if best is not None and best_gap > 1500:
            return txt[best:best + 6000]
    n = len(txt)
    return txt[int(n * 0.1): int(n * 0.1) + 6000]


c = pd.read_csv("data/companies.csv", dtype=str)
rows = []
for _, s in c.iterrows():
    rec = {"stock_id": s.stock_id, "sic": "", "sic_desc": "", "form": "", "filing_date": "", "url": "", "text": ""}
    try:
        cik10 = str(int(s.sec_cik)).zfill(10)
        sic, sicd, f = filings_table(cik10)
        rec["sic"], rec["sic_desc"] = str(sic), sicd
        if s.status == "established":
            forms, cutoff = ["10-K", "20-F", "40-F", "10-K405"], CUT
        else:
            forms, cutoff = ["S-1", "S-1/A", "F-1", "F-1/A"], s.listing_date
        cand = f[f.form.isin(forms) & (f.filingDate < cutoff)].sort_values("filingDate")
        if len(cand):
            last = cand.iloc[-1]
            url = (f"https://www.sec.gov/Archives/edgar/data/{int(s.sec_cik)}/"
                   f"{last.accessionNumber.replace('-', '')}/{last.primaryDocument}")
            rec.update(form=last.form, filing_date=last.filingDate, url=url,
                       text=business_text(clean(get(url)), last.form))
        print(f"{s.stock_id} {s.ticker:<6} sic={rec['sic']:<5} {rec['form']:<6} {rec['filing_date']} chars={len(rec['text'])}")
    except Exception as e:  # keep going; SIC/name fallback is handled downstream
        print(f"{s.stock_id} {s.ticker} FAILED: {e}")
    rows.append(rec)

ext = pd.DataFrame(rows)
# fallback text so every stock gets an embedding: company name + SIC description
ext["text"] = [t if len(t) > 500 else f"{n}. {d}" for t, n, d in zip(ext.text, c.company_name, ext.sic_desc)]

from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-base-en-v1.5", revision="70e8c52057794ed37381f7da00a03097927500a7", device="cpu")
chunks, owner = [], []
for i, t in enumerate(ext.text):
    for k in range(0, min(len(t), 6000), 2000):
        if t[k:k + 2000].strip():
            chunks.append(t[k:k + 2000]); owner.append(i)
E = model.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
owner = np.array(owner)
emb = np.vstack([E[owner == i].mean(0) for i in range(len(ext))])
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
for j in range(emb.shape[1]):
    ext[f"e{j}"] = emb[:, j].astype("float32")
ext.to_parquet("external.parquet", index=False)
print("wrote external.parquet", ext.shape, "| stocks with real filing text:", (ext.form != "").sum())
