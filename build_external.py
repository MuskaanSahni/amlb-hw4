"""build_external.py -- collect the external (non-holdings) data used by make_vectors.py.

This is the ONLINE step.  It talks to SEC EDGAR, takes the industry code and a
block of business prose for each of the 197 companies, embeds that prose with one
of the six permitted sentence encoders, and writes everything to external.parquet.

make_vectors.py then runs fully OFFLINE from data/ + external.parquet.

Cutoff discipline (HW4 handout, section 2):
  * established / ipo_2025H2 companies : only filings made strictly before 2026-03-02
  * ipo_2026 companies                 : only filings made strictly before that
                                         company's own listing date

SEC asks automated clients to identify themselves and stay under 10 requests a
second.  Put your own name and e-mail in SEC_USER_AGENT before re-running.

Usage:  python build_external.py
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "Plaksha AMLB HW4 coursework crawler (student contact on file with instructor)",
)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CACHE = os.path.join(HERE, "work", "sec_cache")
OUT = os.path.join(HERE, "external.parquet")

GLOBAL_CUTOFF = "2026-03-02"          # holdings / information cutoff
MAX_DOC_BYTES = 4_000_000             # read at most this much of a filing
SLEEP = 0.13                          # ~7 requests a second, under the SEC's 10/s
MAX_TEXT_CHARS = 12_000               # prose kept per company

# the encoder (permitted list in the handout) and its pinned revision
HF_MODEL = "BAAI/bge-base-en-v1.5"
HF_REVISION = "70e8c52057794ed37381f7da00a03097927500a7"

# preference order when choosing which filing to read the business prose from
FORM_PREFERENCE = [
    "10-K", "10-K/A", "20-F", "20-F/A", "40-F",
    "424B4", "424B1", "424B3",
    "S-1/A", "S-1", "F-1/A", "F-1", "S-11/A", "S-11",
    "10-Q", "6-K", "8-K",
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})


def _get(url: str, max_bytes: int | None = None) -> bytes:
    time.sleep(SLEEP)
    r = SESSION.get(url, timeout=60, stream=max_bytes is not None)
    r.raise_for_status()
    if max_bytes is None:
        return r.content
    buf = io.BytesIO()
    for chunk in r.iter_content(65536):
        buf.write(chunk)
        if buf.tell() >= max_bytes:
            break
    r.close()
    return buf.getvalue()


def cached(name: str, fn):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return fh.read()
    blob = fn()
    with open(path, "wb") as fh:
        fh.write(blob)
    return blob


# --------------------------------------------------------------------------- #
# EDGAR
# --------------------------------------------------------------------------- #
def submissions(cik: str) -> dict:
    c = str(int(cik)).zfill(10)
    blob = cached(f"sub_{c}.json", lambda: _get(f"https://data.sec.gov/submissions/CIK{c}.json"))
    return json.loads(blob)


def filing_table(sub: dict, cik: str) -> pd.DataFrame:
    """recent filings, plus the older pages when EDGAR has split them."""
    frames = []
    rec = sub.get("filings", {}).get("recent", {})
    if rec:
        frames.append(pd.DataFrame(rec))
    for extra in sub.get("filings", {}).get("files", []) or []:
        try:
            blob = cached(
                f"sub_extra_{extra['name']}",
                lambda n=extra["name"]: _get(f"https://data.sec.gov/submissions/{n}"),
            )
            frames.append(pd.DataFrame(json.loads(blob)))
        except Exception as exc:  # pragma: no cover - network edge case
            print(f"    extra page failed ({exc})", file=sys.stderr)
    if not frames:
        return pd.DataFrame(columns=["form", "filingDate", "accessionNumber", "primaryDocument"])
    df = pd.concat(frames, ignore_index=True)
    keep = ["form", "filingDate", "accessionNumber", "primaryDocument", "primaryDocDescription"]
    for k in keep:
        if k not in df.columns:
            df[k] = ""
    return df[keep]


def pick_filing(df: pd.DataFrame, cutoff: str) -> dict | None:
    df = df[(df.filingDate < cutoff) & df.primaryDocument.astype(str).str.len().gt(0)]
    if df.empty:
        return None
    for form in FORM_PREFERENCE:
        sub = df[df.form == form]
        if not sub.empty:
            row = sub.sort_values("filingDate").iloc[-1]
            return row.to_dict()
    row = df.sort_values("filingDate").iloc[-1]
    return row.to_dict()


def doc_url(cik: str, accession: str, primary: str) -> str:
    acc = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{primary}"


# --------------------------------------------------------------------------- #
# html -> business prose
# --------------------------------------------------------------------------- #
TAG_RE = re.compile(rb"(?is)<(script|style|ix:header)[^>]*>.*?</\1>")
BR_RE = re.compile(rb"(?i)<(br|/p|/div|/tr|/h[1-6])[^>]*>")
ANY_TAG = re.compile(rb"<[^>]+>")
WS = re.compile(r"[ \t\r\f\v ]+")
NL = re.compile(r"\n{2,}")


def html_to_text(blob: bytes) -> str:
    blob = TAG_RE.sub(b" ", blob)
    blob = BR_RE.sub(b"\n", blob)
    blob = ANY_TAG.sub(b" ", blob)
    txt = blob.decode("utf-8", "ignore")
    for a, b in [("&nbsp;", " "), ("&amp;", "&"), ("&#8217;", "'"), ("&#8220;", '"'),
                 ("&#8221;", '"'), ("&#38;", "&"), ("&#146;", "'"), ("&rsquo;", "'"),
                 ("&ldquo;", '"'), ("&rdquo;", '"'), ("&#8212;", "-"), ("&mdash;", "-"),
                 ("&#8211;", "-"), ("&ndash;", "-"), ("&quot;", '"'), ("&lt;", "<"), ("&gt;", ">")]:
        txt = txt.replace(a, b)
    txt = re.sub(r"&#?\w{1,8};", " ", txt)
    txt = WS.sub(" ", txt)
    txt = NL.sub("\n", txt)
    return txt.strip()


START_PATTERNS = [
    r"item\s*1\s*[\.\:\-–—]?\s*business\b",
    r"\bprospectus\s+summary\b",
    r"item\s*4\s*[\.\:\-–—]?\s*information\s+on\s+the\s+company",
    r"\bbusiness\s+overview\b",
]
STOP_PATTERNS = [
    r"item\s*1a\s*[\.\:\-–—]?\s*risk\s+factors",
    r"\brisk\s+factors\b",
    r"item\s*2\s*[\.\:\-–—]?\s*propert",
]


def _prose_score(chunk: str) -> float:
    """High for running prose, low for a table of contents or a numeric table."""
    words = chunk.split()
    if len(words) < 100:
        return -9.0
    numericish = sum(1 for w in words if re.fullmatch(r"[\d\.,%$\(\)\-]+", w))
    alpha = sum(1 for ch in chunk if ch.isalpha())
    stops = sum(1 for w in words if w.lower() in
                {"the", "and", "our", "we", "of", "to", "in", "that", "for", "is", "are", "with"})
    return (alpha / max(len(chunk), 1)) + 2.0 * (stops / len(words)) - 3.0 * (numericish / len(words))


def _drop_tables(text: str) -> str:
    """Remove table rows, contents lines and page furniture, keep running prose."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        words = line.split()
        if len(words) < 10:
            continue
        numericish = sum(1 for w in words if re.fullmatch(r"[\d\.,%$\(\)\-]+", w))
        alpha = sum(1 for ch in line if ch.isalpha())
        if numericish / len(words) > 0.22 or alpha / max(len(line), 1) < 0.62:
            continue
        out.append(line)
    return "\n".join(out)


def business_section(text: str) -> str:
    """Narrative business description from a 10-K, 20-F or prospectus.

    Only three specific headings are looked for.  Each occurrence is a
    candidate -- the first is normally the table of contents entry and the
    second the heading itself -- and the candidate whose following text reads
    most like prose is taken, with ties broken towards the earlier one.  The
    slab is cut at the risk factors and stripped of tables.
    """
    low = text.lower()
    limit = int(len(low) * 0.6)
    start = 0
    for pat in START_PATTERNS:
        cands = [m.end() for m in re.finditer(pat, low) if m.start() <= limit]
        if not cands:
            continue
        scored = [(_prose_score(text[c:c + 6000]), -c) for c in cands]
        best, negc = max(scored)
        if best < 0.60:
            continue
        start = -negc
        break

    # the words "risk factors" occur inside the summary prose too, so only treat
    # a hit well past the start of the section as the real heading
    floor = start + 6000
    stop = len(text)
    for pat in STOP_PATTERNS:
        m = re.search(pat, low[floor:])
        if m:
            stop = min(stop, floor + m.start())
    out = _drop_tables(text[start:stop])[:MAX_TEXT_CHARS].strip()
    if len(out) < 2000:
        out = _drop_tables(text[start:start + 6 * MAX_TEXT_CHARS])[:MAX_TEXT_CHARS].strip()
    return out


# --------------------------------------------------------------------------- #
# main collection
# --------------------------------------------------------------------------- #
def collect(subset=None, pre_listing=False) -> pd.DataFrame:
    comp = pd.read_csv(os.path.join(DATA, "companies.csv"), dtype=str).fillna("")
    if subset is not None:
        comp = comp[comp.stock_id.isin(subset)].reset_index(drop=True)
    rows = []
    for n, r in comp.iterrows():
        if pre_listing and r.listing_date:
            cutoff = r.listing_date
        else:
            cutoff = r.listing_date if r.status == "ipo_2026" and r.listing_date else GLOBAL_CUTOFF
        rec = {
            "stock_id": r.stock_id, "ticker": r.ticker, "company_name": r.company_name,
            "sec_cik": r.sec_cik, "status": r.status, "listing_date": r.listing_date,
            "info_cutoff": cutoff,
            "sic": "", "sic_desc": "", "edgar_name": "", "exchange": "", "state_inc": "",
            "entity_type": "", "filer_category": "", "fiscal_year_end": "",
            "src_form": "", "src_date": "", "src_url": "", "text": "",
        }
        try:
            sub = submissions(r.sec_cik)
            rec["sic"] = str(sub.get("sic") or "")
            rec["sic_desc"] = sub.get("sicDescription") or ""
            rec["edgar_name"] = sub.get("name") or ""
            ex = sub.get("exchanges") or []
            rec["exchange"] = ex[0] if ex else ""
            rec["state_inc"] = sub.get("stateOfIncorporation") or ""
            rec["entity_type"] = sub.get("entityType") or ""
            rec["filer_category"] = sub.get("category") or ""
            rec["fiscal_year_end"] = sub.get("fiscalYearEnd") or ""

            tab = filing_table(sub, r.sec_cik)
            pick = pick_filing(tab, cutoff)
            if pick:
                url = doc_url(r.sec_cik, pick["accessionNumber"], pick["primaryDocument"])
                rec["src_form"] = pick["form"]
                rec["src_date"] = pick["filingDate"]
                rec["src_url"] = url
                key = f"doc_{pick['accessionNumber'].replace('-','')}_{pick['primaryDocument'][-40:]}"
                blob = cached(key, lambda u=url: _get(u, MAX_DOC_BYTES))
                rec["text"] = business_section(html_to_text(blob))
        except Exception as exc:
            print(f"  !! {r.stock_id} {r.ticker}: {exc}", file=sys.stderr)
        rows.append(rec)
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(comp)}  last={r.stock_id} sic={rec['sic']} "
                  f"form={rec['src_form']} chars={len(rec['text'])}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# embedding with a permitted encoder
# --------------------------------------------------------------------------- #
def embed(texts: list[str], batch_size: int = 8) -> np.ndarray:
    """CLS-pool each 512-token window of a document and average the windows.

    Documents are longer than the encoder's context, so a company is the mean of
    up to eight windows of its prose rather than just its first paragraph.
    """
    # torchvision 0.2.0 is present in this environment and far too old for
    # transformers; it is irrelevant to a text encoder, so switch it off.
    import transformers.utils.import_utils as _iu
    _iu._torchvision_available = False

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    tok = AutoTokenizer.from_pretrained(HF_MODEL, revision=HF_REVISION)
    mdl = AutoModel.from_pretrained(HF_MODEL, revision=HF_REVISION).eval()
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    windows, owner = [], []
    for i, t in enumerate(texts):
        t = (t or "").strip() or "no description available"
        ids = tok(t, add_special_tokens=False)["input_ids"][: 510 * 8]
        chunks = [ids[j:j + 510] for j in range(0, len(ids), 510)] or [[]]
        for ch in chunks:
            windows.append([cls_id] + ch + [sep_id])
            owner.append(i)

    out = np.zeros((len(texts), mdl.config.hidden_size), dtype=np.float64)
    count = np.zeros(len(texts))
    with torch.no_grad():
        for b in range(0, len(windows), batch_size):
            batch = windows[b:b + batch_size]
            width = max(len(w) for w in batch)
            ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), width), dtype=torch.long)
            for r, w in enumerate(batch):
                ids[r, :len(w)] = torch.tensor(w)
                att[r, :len(w)] = 1
            h = mdl(input_ids=ids, attention_mask=att).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h, dim=1).double().numpy()
            for r, o in enumerate(owner[b:b + batch_size]):
                out[o] += h[r]
                count[o] += 1
            if (b // batch_size) % 25 == 0:
                print(f"  windows {b}/{len(windows)}", flush=True)
    out /= np.maximum(count, 1)[:, None]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def main() -> None:
    comp = pd.read_csv(os.path.join(DATA, "companies.csv"), dtype=str).fillna("")

    def staged(path, **kw):
        full = os.path.join(HERE, "work", path)
        if os.path.exists(full):
            print(f"reusing {full}")
            return pd.read_parquet(full)
        df = collect(**kw)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        df.to_parquet(full, index=False)
        return df

    print("stage 1: EDGAR as of the information cutoff ...", flush=True)
    df = staged("collected.parquet")
    print(f"  sic for {(df.sic != '').sum()}/{len(df)}, prose for {(df.text.str.len() > 500).sum()}/{len(df)}")

    # A second, strictly pre-listing snapshot of the 2025 listings.  The 2025
    # listings are the back-test's stand-in for the 2026 ones, so their
    # description has to be the one that existed before they listed, not the
    # 10-K they filed months later.
    print("stage 2: pre-listing snapshot of the 2025 listings ...", flush=True)
    sub = comp[comp.status == "ipo_2025H2"].stock_id.tolist()
    dfp = staged("collected_pre.parquet", subset=sub, pre_listing=True)
    print(f"  prose for {(dfp.text.str.len() > 500).sum()}/{len(dfp)}")

    def doc_text(frame):
        return (frame.company_name + ". Industry: " + frame.sic_desc + ". " + frame.text).tolist()

    print(f"embedding with {HF_MODEL}@{HF_REVISION[:7]} ...", flush=True)
    emb = embed(doc_text(df))
    embp = embed(doc_text(dfp))

    for j in range(emb.shape[1]):
        df[f"e{j:03d}"] = emb[:, j]
    pre = pd.DataFrame(embp, columns=[f"p{j:03d}" for j in range(embp.shape[1])])
    pre["stock_id"] = dfp.stock_id.values
    pre["text_pre"] = dfp.text.values
    pre["src_form_pre"] = dfp.src_form.values
    pre["src_date_pre"] = dfp.src_date.values
    df = df.merge(pre, on="stock_id", how="left")
    for c in df.columns:
        if c.startswith("p") and c[1:].isdigit():
            df[c] = df[c].fillna(0.0)
    for c in ["text_pre", "src_form_pre", "src_date_pre"]:
        df[c] = df[c].fillna("")

    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB, {df.shape[0]} rows, {df.shape[1]} cols)")


if __name__ == "__main__":
    main()
