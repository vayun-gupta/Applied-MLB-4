"""fetch_external.py: builds external.parquet from SEC EDGAR (point-in-time).

Usage (from the folder that holds data/):
    pip install requests pandas pyarrow sentence-transformers
    python fetch_external.py your.name@plaksha.edu.in

Two feature sets per company, each dated:
  * final  (columns e0..e767, sic): used by make_vectors.py
      - established: latest 10-K / 20-F / 40-F filed before 2026-03-02
      - listings:    latest S-1 / F-1 (or amendment) filed before the listing date
  * back-test (columns b0..b767, bt_sic): used by the historical tests, all public before 2025-07-01,
      the earliest simulated decision date
      - established: latest annual report filed before 2025-07-01
      - listings:    same pre-listing prospectus as above (each listing only enters a back-test after it lists)
SIC codes are read from each filing's own SEC header, so they are as of that filing date.
Embeddings: BAAI/bge-base-en-v1.5 at the approved revision, run locally.
"""
import html
import json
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
CUT_FINAL = "2026-03-02"
CUT_BT = "2025-07-01"
ANNUAL = ["10-K", "20-F", "40-F", "10-K405"]
PROSP = ["S-1", "S-1/A", "F-1", "F-1/A"]
CACHE = "sec_cache"
os.makedirs(CACHE, exist_ok=True)


def get(url):
    key = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9]", "_", url)[-180:])
    if os.path.exists(key):
        with open(key, "rb") as f:
            return f.read().decode("utf-8", "ignore")
    for t in range(5):
        r = requests.get(url, headers=HEAD, timeout=60)
        time.sleep(0.15)  # well under 10 requests per second
        if r.status_code == 200:
            with open(key, "wb") as f:
                f.write(r.content)
            return r.content.decode("utf-8", "ignore")
        time.sleep(2 + 2 * t)
    raise RuntimeError(f"{r.status_code} for {url}")


def filings_table(cik10):
    j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik10}.json"))
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for extra in j["filings"].get("files", []):
        frames.append(pd.DataFrame(json.loads(get("https://data.sec.gov/submissions/" + extra["name"]))))
    frames = [fr for fr in frames if len(fr)]
    return pd.concat(frames, ignore_index=True)


def clean(raw):
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw))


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


def pick(f, cik, forms, before):
    cand = f[f.form.isin(forms) & (f.filingDate < before)].sort_values("filingDate")
    if not len(cand):
        return None
    last = cand.iloc[-1]
    acc = last.accessionNumber
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"
    try:
        hdr = html.unescape(get(f"{folder}/{acc}-index-headers.html"))
        m = re.search(r"STANDARD INDUSTRIAL CLASSIFICATION:[^\[]*\[(\d{4})\]", hdr)
    except Exception:
        m = None
    url = f"{folder}/{last.primaryDocument}"
    return dict(form=last.form, filing_date=last.filingDate, url=url,
                sic=m.group(1) if m else "", text=business_text(clean(get(url)), last.form))


c = pd.read_csv("data/companies.csv", dtype=str)
rows = []
for _, s in c.iterrows():
    rec = {"stock_id": s.stock_id}
    try:
        f = filings_table(str(int(s.sec_cik)).zfill(10))
        if s.status == "established":
            fin, bt = pick(f, s.sec_cik, ANNUAL, CUT_FINAL), pick(f, s.sec_cik, ANNUAL, CUT_BT)
        else:
            fin = pick(f, s.sec_cik, PROSP, s.listing_date)
            bt = fin
        for prefix, d in (("", fin), ("bt_", bt)):
            d = d or dict(form="", filing_date="", url="", sic="", text="")
            for k, v in d.items():
                rec[prefix + k] = v
        print(f"{s.stock_id} {str(s.ticker):<6} final {rec['form']:<6} {rec['filing_date']} sic={rec['sic']:<5} chars={len(rec['text'])}"
              f" | back-test {rec['bt_form']:<6} {rec['bt_filing_date']} sic={rec['bt_sic']:<5} chars={len(rec['bt_text'])}")
    except Exception as e:
        print(f"{s.stock_id} {s.ticker} FAILED: {e}")
        for prefix in ("", "bt_"):
            for k in ("form", "filing_date", "url", "sic", "text"):
                rec.setdefault(prefix + k, "")
    rows.append(rec)

ext = pd.DataFrame(rows)
for prefix in ("", "bt_"):  # fallback so every stock has text: company name only (no post-cutoff data)
    ext[prefix + "text"] = [t if len(t) > 500 else n for t, n in zip(ext[prefix + "text"], c.company_name)]

from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-base-en-v1.5", revision="70e8c52057794ed37381f7da00a03097927500a7", device="cpu")


def embed(texts):
    uniq = sorted(set(texts))
    chunks, owner = [], []
    for i, t in enumerate(uniq):
        for k in range(0, min(len(t), 6000), 2000):
            if t[k:k + 2000].strip():
                chunks.append(t[k:k + 2000]); owner.append(i)
    E = model.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    owner = np.array(owner)
    U = np.vstack([E[owner == i].mean(0) for i in range(len(uniq))])
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    lookup = {t: U[i] for i, t in enumerate(uniq)}
    return np.vstack([lookup[t] for t in texts]).astype("float32")


allE = embed(list(ext["text"]) + list(ext["bt_text"]))
n = len(ext)
emb = pd.DataFrame(allE[:n], columns=[f"e{j}" for j in range(768)])
bemb = pd.DataFrame(allE[n:], columns=[f"b{j}" for j in range(768)])
out = pd.concat([ext.reset_index(drop=True), emb, bemb], axis=1)
out.to_parquet("external.parquet", index=False)
print("wrote external.parquet", out.shape,
      "| missing SIC final:", (out.sic == "").sum(), "back-test:", (out.bt_sic == "").sum(),
      "| established with a pre-2025-07 annual report:", ((c.status == "established").values & (out.bt_form != "").values).sum())
