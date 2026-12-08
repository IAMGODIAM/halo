#!/usr/bin/env python3
"""8-K Event Classifier — SEC EDGAR data pull.

Labels exact by construction: the filing's own `items` list from EFTS plus the
excerpt taken from that Item's section in the primary 8-K document.

Classes:
  earnings          -> Item 2.02 Results of Operations and Financial Condition
  leadership change -> Item 5.02 Departure/Election of Directors/Officers
  acquisition       -> Item 2.01 Completion of Acquisition or Disposition of Assets
  bankruptcy        -> Item 1.03 Bankruptcy or Receivership
  other             -> Item 8.01 Other Events

Splits (time-split, no overlap):
  train: filing_date 2021-01-01 .. 2024-12-31, 250/class (1250 total)
  eval:  filing_date 2025-01-01 .. 2026-12-07,  60/class (300 total)

SEC fair-access: descriptive User-Agent, <=10 req/s (we use ~4 req/s).
"""
import json, re, sys, time, hashlib, html as htmlmod
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

UA = "E5-Enclave-Research israel@e5enclave.com"
EFTS = "https://efts.sec.gov/LATEST/search-index"
ARCH = "https://www.sec.gov/Archives/edgar/data"
CLASSES = {
    "earnings": "2.02",
    "leadership change": "5.02",
    "acquisition": "2.01",
    "bankruptcy": "1.03",
    "other": "8.01",
}
TRAIN_QUOTA, EVAL_QUOTA = 250, 60
TRAIN_WIN = ("2021-01-01", "2024-12-31")
EVAL_WIN = ("2025-01-01", "2026-12-07")
OVER = 2  # oversample factor for download/extraction failures

def get_json(url, tries=4):
    for i in range(tries):
        try:
            req = Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except (HTTPError, URLError, TimeoutError) as e:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed after {tries} tries: {url}")

def get_text(url, tries=4):
    for i in range(tries):
        try:
            req = Request(url, headers={"User-Agent": UA})
            with urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except (HTTPError, URLError, TimeoutError) as e:
            if isinstance(e, HTTPError) and e.code in (403, 404):
                return None
            time.sleep(2 * (i + 1))
    return None

def search_candidates(item, startdt, enddt, want):
    """Page EFTS for 8-Ks mentioning the item; keep filings whose items list
    contains the target item. Returns list of dicts sorted by (file_date, adsh)."""
    seen, out = set(), []
    frm = 0
    q = f'%22Item%20{item}%22'
    while len(out) < want and frm < 9000:
        url = (f"{EFTS}?q={q}&forms=8-K&dateRange=custom"
               f"&startdt={startdt}&enddt={enddt}&from={frm}&size=100")
        d = get_json(url)
        hits = d.get("hits", {}).get("hits", [])
        if not hits:
            break
        for h in hits:
            src = h.get("_source", {})
            if item not in (src.get("items") or []):
                continue
            adsh = src.get("adsh")
            if not adsh or adsh in seen:
                continue
            seen.add(adsh)
            out.append({"adsh": adsh,
                        "cik": (src.get("ciks") or [""])[0],
                        "file_date": src.get("file_date", ""),
                        "filename": h.get("_id", "").split(":", 1)[-1]})
        frm += len(hits)
        time.sleep(0.25)
        if len(hits) < 100:
            break
    out.sort(key=lambda r: (r["file_date"], r["adsh"]))
    return out

ITEM_RE_TMPL = r"Item\s+{num}\b"

def strip_html(doc):
    doc = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", doc)
    doc = re.sub(r"(?is)<!--.*?-->", " ", doc)
    doc = re.sub(r"(?is)<[^>]+>", " ", doc)
    doc = htmlmod.unescape(doc)
    doc = re.sub(r"[ \t\r\f\v]+", " ", doc)
    doc = re.sub(r"\n\s*\n+", "\n", doc)
    return doc

def extract_excerpt(text, item, max_chars=2500, min_chars=300):
    """Take the longest clean segment starting at an 'Item X.XX' heading and
    running to the next Item heading (TOC hits yield near-empty segments)."""
    pat = re.compile(r"Item\s+" + re.escape(item) + r"\b", re.I)
    nxt = re.compile(r"Item\s+\d\.\d{2}\b", re.I)
    best = None
    for m in pat.finditer(text):
        seg = text[m.start():m.start() + max_chars]
        n = nxt.search(seg, 10)
        if n:
            seg = seg[:n.start()]
        seg = re.sub(r"\s+", " ", seg).strip()
        if best is None or len(seg) > len(best):
            best = seg
    if best and len(best) >= min_chars:
        return best[:max_chars]
    return None

def primary_doc_url(cik, adsh, fallback_filename):
    """Resolve the primary 8-K document via the filing index.json."""
    cik_int = str(int(cik)) if cik and cik.isdigit() else cik
    adsh_nodash = adsh.replace("-", "")
    idx = f"{ARCH}/{cik_int}/{adsh_nodash}/index.json"
    try:
        d = get_json(idx)
        for item in d.get("directory", {}).get("item", []):
            if item.get("type") == "8-K":
                return f"{ARCH}/{cik_int}/{adsh_nodash}/{item['name']}"
    except Exception:
        pass
    return f"{ARCH}/{cik_int}/{adsh_nodash}/{fallback_filename}"

PROMPT_TMPL = ("Classify the event described in this SEC Form 8-K excerpt. "
    "Answer with exactly one label: earnings, leadership change, acquisition, "
    "bankruptcy, or other.\n\nExcerpt:\n{excerpt}\n\nLabel:")

def build_split(label, item, window, quota, tag):
    cands = search_candidates(item, window[0], window[1], quota * OVER)
    print(f"[{tag}] {label} (Item {item}): {len(cands)} candidates", flush=True)
    rows, fails = [], 0
    for c in cands:
        if len(rows) >= quota:
            break
        url = primary_doc_url(c["cik"], c["adsh"], c["filename"])
        doc = get_text(url)
        time.sleep(0.12)  # <= ~8 req/s incl. index.json fetches; SEC limit is 10/s
        if not doc:
            fails += 1
            continue
        exc = extract_excerpt(strip_html(doc), item)
        if not exc:
            fails += 1
            continue
        rows.append({
            "id": f"{tag}-{label.replace(' ', '-')}-{len(rows)+1:03d}",
            "split": tag, "label": label, "item": item,
            "accession": c["adsh"], "cik": c["cik"],
            "filing_date": c["file_date"], "source_url": url,
            "prompt": PROMPT_TMPL.format(excerpt=exc),
            "completion": label,
        })
    print(f"[{tag}] {label}: kept {len(rows)}/{quota} (download/extract fails: {fails})",
          flush=True)
    return rows

def main():
    train, ev = [], []
    for label, item in CLASSES.items():
        train += build_split(label, item, TRAIN_WIN, TRAIN_QUOTA, "train")
        ev += build_split(label, item, EVAL_WIN, EVAL_QUOTA, "eval")
    train.sort(key=lambda r: (r["filing_date"], r["accession"]))
    ev.sort(key=lambda r: (r["filing_date"], r["accession"]))
    with open("train.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open("eval.jsonl", "w") as f:
        for r in ev:
            f.write(json.dumps(r) + "\n")
    for name, rows in (("train", train), ("eval", ev)):
        h = hashlib.sha256(open(f"{name}.jsonl", "rb").read()).hexdigest()
        from collections import Counter
        print(f"{name}: n={len(rows)} sha256={h} counts={dict(Counter(r['label'] for r in rows))}")
        print(f"{name}: date range {rows[0]['filing_date']}..{rows[-1]['filing_date']}")

if __name__ == "__main__":
    main()
