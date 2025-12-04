#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ingest_data.py

import os
import re
import io
import sys
import json
import time
import math
import random
import hashlib
import sqlite3
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timezone
from urllib.parse import urljoin, urlencode, quote_plus
import requests
import feedparser
from bs4 import BeautifulSoup
try:
    import dateparser
except ImportError:
    dateparser = None

# =========================
# Config
# =========================

DB_PATH = os.environ.get("RISKRADAR_DB", "riskradar_ingest.db")
SEC_UA = os.environ.get(
    "SEC_USER_AGENT",
    "riskradar-mvp/0.1 (example@example.com)"  # replace with your contact email/domain
)
MARKETAUX_TOKEN = os.environ.get("MARKETAUX_API_TOKEN", None)

REQUEST_TIMEOUT = 20
SEC_BASE = "https://data.sec.gov"
SEC_COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"

HEADERS_DEFAULT = {
    "User-Agent": SEC_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# =========================
# Utilities
# =========================

def now_utc() -> datetime:
    return datetime.now(timezone.utc)

def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()

def clean_text(html_or_text: str) -> str:
    if not html_or_text:
        return ""
    s = html_or_text.strip()

    # Detect XML (doctype or root tag)
    if s.startswith("<?xml") or s.lower().startswith("<rss") or s.lower().startswith("<feed"):
      soup = BeautifulSoup(s, "xml")  # <-- use XML parser
    else:
      soup = BeautifulSoup(s, "lxml") # HTML parser

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()

def parse_date(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    # Try ISO first
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except Exception:
        pass
    # Try dateparser if available
    if dateparser:
        dt = dateparser.parse(s)
        if dt:
            if not dt.tzinfo:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
    # Fallback: None
    return None

def http_get(url: str, headers: Dict[str, str] = None, params: Dict[str, Any] = None) -> requests.Response:
    h = dict(HEADERS_DEFAULT)
    if headers:
        h.update(headers)
    r = requests.get(url, headers=h, params=params, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r

# =========================
# SQLite
# =========================

def init_db(db_path: str = DB_PATH):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        company TEXT,
        ticker TEXT,
        source TEXT,               -- 'SEC', 'PressRelease', 'News', 'Transcript'
        title TEXT,
        url TEXT UNIQUE,
        published_at TEXT,
        fetched_at TEXT,
        raw_text TEXT,
        text_hash TEXT,
        metadata_json TEXT
    )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_company ON documents(company)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_published ON documents(published_at)")
    con.commit()
    con.close()

def upsert_document(doc: Dict[str, Any]):
    """
    Insert if URL not present; otherwise skip.
    """
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    fields = ("company","ticker","source","title","url","published_at","fetched_at","raw_text","text_hash","metadata_json")
    placeholders = ",".join(["?"]*len(fields))
    values = [
        doc.get("company"),
        doc.get("ticker"),
        doc.get("source"),
        doc.get("title"),
        doc.get("url"),
        doc.get("published_at"),
        doc.get("fetched_at", now_utc().isoformat()),
        doc.get("raw_text"),
        doc.get("text_hash") or sha1((doc.get("raw_text") or "")[:500000]),
        json.dumps(doc.get("metadata", {}), ensure_ascii=False)
    ]
    try:
        cur.execute(f"INSERT INTO documents ({','.join(fields)}) VALUES ({placeholders})", values)
        con.commit()
    except sqlite3.IntegrityError:
        # URL already present
        pass
    finally:
        con.close()

# =========================
# SEC: CIK/Ticker resolution + filings
# =========================

def load_sec_company_index() -> List[Dict[str, Any]]:
    """
    Returns list of dicts: {cik_str, ticker, title}
    """
    resp = http_get(SEC_COMPANY_TICKERS)
    # The JSON is indexed by number strings: {"0": {"ticker": "AAPL", "cik_str": 320193, "title": "Apple Inc."}, ...}
    data = resp.json()
    rows = []
    for _, v in data.items():
        rows.append({
            "cik_str": str(v.get("cik_str")).zfill(10),
            "ticker": v.get("ticker"),
            "title": v.get("title"),
        })
    return rows

def resolve_company(company: Optional[str], ticker: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Returns (normalized_company_title, ticker, cik)
    """
    index = load_sec_company_index()
    by_ticker = { (row["ticker"] or "").upper(): row for row in index if row.get("ticker") }
    if ticker:
        row = by_ticker.get(ticker.upper())
        if row:
            return row["title"], row["ticker"], row["cik_str"]

    # name match (simple heuristic)
    norm = (company or "").lower()
    best = None
    for row in index:
        title = (row["title"] or "").lower()
        if norm and norm in title:
            best = row
            break

    if best:
        return best["title"], best["ticker"], best["cik_str"]
    return company, ticker, None

def fetch_sec_submissions(cik: str) -> Dict[str, Any]:
    url = f"{SEC_BASE}/submissions/CIK{cik}.json"
    time.sleep(0.2)  # be polite
    r = http_get(url, headers={"User-Agent": SEC_UA})
    return r.json()

def fetch_sec_filing_docs(cik: str, accession_no: str) -> List[Dict[str, Any]]:
    """
    Pull the filing index JSON for document list.
    """
    acc_no_nodashes = accession_no.replace("-", "")
    url = f"{SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc_no_nodashes}/index.json"
    time.sleep(0.2)
    r = http_get(url, headers={"User-Agent": SEC_UA})
    return r.json().get("directory", {}).get("item", [])
def list_filing_docs_from_index(cik: str, accession_no: str) -> List[str]:
    """
    Return absolute URLs for all files under the filing directory using index.json.
    """
    acc_no_nodashes = accession_no.replace("-", "")
    index_url = f"{SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc_no_nodashes}/index.json"
    time.sleep(0.2)
    r = http_get(index_url, headers={"User-Agent": SEC_UA})
    items = r.json().get("directory", {}).get("item", [])
    urls = []
    base = f"{SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc_no_nodashes}/"
    for it in items:
        name = it.get("name")
        if not name:
            continue
        urls.append(base + name)
    return urls

def pick_best_filing_url(cik: str, accession_no: str, primary_doc: Optional[str]) -> Optional[str]:
    """
    Choose the most reliable document to parse for a filing.
    Preference order:
      1) filing-detail.html
      2) full submission .txt
      3) primaryDocument (when present)
      4) any .htm/.html
      5) any .txt
    """
    candidates = list_filing_docs_from_index(cik, accession_no)
    if not candidates:
        return None

    def has(name_substr, ext=None):
        for u in candidates:
            fn = u.rsplit("/", 1)[-1].lower()
            if name_substr in fn and (ext is None or fn.endswith(ext)):
                return u
        return None

    # 1) filing-detail.html (canonical index page for the filing)
    chosen = has("filing-detail", ".html")
    if chosen:
        return chosen

    # 2) complete submission .txt (full text of the submission)
    for u in candidates:
        if u.lower().endswith(".txt"):
            return u

    # 3) primary document from submissions, if present in the directory
    if primary_doc:
        for u in candidates:
            if u.rsplit("/", 1)[-1].lower() == primary_doc.lower():
                return u

    # 4) any .htm/.html
    for u in candidates:
        if u.lower().endswith((".htm", ".html")):
            return u

    # 5) any .txt (again, catch-alls)
    for u in candidates:
        if u.lower().endswith(".txt"):
            return u

    return None


RETRY_STATUSES = {429, 502, 503, 504}

def backoff_sleep(attempt: int):
    # jittered exponential backoff: ~0.3s, 0.6s, 1.2s...
    time.sleep(0.3 * (2 ** attempt) + random.random() * 0.2)

def list_filing_docs(cik: str, accession_no: str) -> list[str]:
    """
    Return absolute URLs for all files in a filing directory, using JSON first,
    then falling back to parsing the HTML directory listing.
    """
    acc_no_nodashes = accession_no.replace("-", "")
    base_dir = f"{SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc_no_nodashes}/"
    index_json = base_dir + "index.json"

    # 1) Try JSON index with small retries for transient issues
    for attempt in range(3):
        try:
            r = http_get(index_json, headers={"User-Agent": SEC_UA})
            items = r.json().get("directory", {}).get("item", [])
            if items:
                return [base_dir + it["name"] for it in items if it.get("name")]
            break
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status in RETRY_STATUSES:
                backoff_sleep(attempt)
                continue
            if status == 404:
                # fall through to HTML listing
                break
            # Other hard errors: give up JSON, try HTML
            break
        except Exception:
            break

    # 2) Fallback: fetch the HTML directory listing and parse anchors
    dir_html = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no_nodashes}/"
    for attempt in range(3):
        rr = http_get(dir_html, headers={"User-Agent": SEC_UA})
        soup = BeautifulSoup(rr.text, "lxml")
        urls = []
        for a in soup.select("a[href]"):
            href = a["href"].strip()
            if not href or href.startswith("?"):
                continue
            if not href.lower().endswith((".htm", ".html", ".txt", ".pdf", ".xml")):
                continue
            # Normalize to absolute
            if href.startswith("/"):
                full = urljoin("https://www.sec.gov", href)
            else:
                full = urljoin(dir_html, href)
            urls.append(full)
        # dedupe
        seen=set(); out=[]
        for u in urls:
            if u not in seen:
                seen.add(u); out.append(u)
        return out
    return []


def pick_best_filing_url_from_list(candidates: list[str], primary_doc: str | None, ticker: str | None = None) -> str | None:
    lower = [u.lower() for u in candidates]

    # 0) a <ticker>-<yyyymmdd>.htm style main file
    if ticker:
        for i,u in enumerate(lower):
            name = u.rsplit("/",1)[-1]
            if name.startswith(ticker.lower()) and name.endswith((".htm",".html")):
                return candidates[i]

    # 1) filing-detail.html
    for i,u in enumerate(lower):
        if "filing-detail" in u and u.endswith(".html"):
            return candidates[i]

    # 2) complete submission .txt
    for i,u in enumerate(lower):
        if u.endswith(".txt"):
            return candidates[i]

    # 3) primary doc (if present)
    if primary_doc:
        for i,u in enumerate(lower):
            if u.rsplit("/",1)[-1] == primary_doc.lower():
                return candidates[i]

    # 4) any .htm/.html
    for i,u in enumerate(lower):
        if u.endswith((".htm", ".html")):
            return candidates[i]

    # 5) any .txt
    for i,u in enumerate(lower):
        if u.endswith(".txt"):
            return candidates[i]

    # (optionally consider PDFs last)
    for i,u in enumerate(lower):
        if u.endswith(".pdf"):
            return candidates[i]

    return None

def fetch_and_parse_sec_doc(cik: str, accession_no: str, primary_doc: str | None, ticker: str | None = None) -> tuple[str | None, str | None]:
    """
    Get a robust list of files, pick the best one, fetch it, and return (url, cleaned_text).
    """
    candidates = list_filing_docs(cik, accession_no)
    if not candidates:
        return None, None
    tried = set()
    for _ in range(3):
        final_url = pick_best_filing_url_from_list(candidates, primary_doc, ticker)
        if not final_url or final_url in tried: break
        tried.add(final_url)
        r = http_get(final_url, headers={"User-Agent": SEC_UA})
        text = clean_text(r.text)
        if text and len(text) > 200:   # bump threshold a bit
            return final_url, text
        # remove this url and try next best
        candidates = [u for u in candidates if u != final_url]
    return None, None

def ingest_sec(company: str, ticker: str | None, cik: str | None,
               forms: tuple[str, ...] = ("8-K","10-K","10-Q","6-K"),
               max_filings: int = 30):
    if not cik:
        print("[SEC] No CIK resolved; skipping SEC for this company.")
        return

    subs = fetch_sec_submissions(cik)
    recent = subs.get("filings", {}).get("recent", {})
    form_list = recent.get("form", [])
    acc_list = recent.get("accessionNumber", [])
    filing_dates = recent.get("filingDate", [])
    primary_docs = recent.get("primaryDocument", [])

    pulled = 0
    for i, form in enumerate(form_list):
        if form not in forms:
            continue
        if pulled >= max_filings:
            break

        acc = acc_list[i]
        fdate = filing_dates[i]
        primary_doc = primary_docs[i] if i < len(primary_docs) else None

        final_url, text = fetch_and_parse_sec_doc(cik, acc, primary_doc, ticker)
        if not final_url or not text:
            print(f"[SEC] Skipping {form} {acc} — no fetchable body (JSON+HTML fallback failed).")
            continue

        upsert_document({
            "company": company,
            "ticker": ticker,
            "source": "SEC",
            "title": f"{company} - {form}",
            "url": final_url,
            "published_at": parse_date(fdate) or fdate,
            "raw_text": text,
            "metadata": {"form": form, "cik": cik, "accession": acc, "chosen_url": final_url}
        })
        pulled += 1
        print(f"[SEC] Saved {form} {acc} -> {final_url}")
        time.sleep(0.25)  # be polite

def find_globenewswire_feeds(company: str) -> List[str]:
    """
    Simple heuristic: GlobeNewswire has company/category feeds but not always predictable.
    For MVP, search a site-wide feed and filter by company name, plus a few common endpoints.
    """
    # You can add more feeds here (industry/regional as needed).
    return [
        "https://www.globenewswire.com/RssFeed/industry/Technology.xml",
        "https://www.globenewswire.com/RssFeed/industry/Financial%20Services.xml",
        "https://www.globenewswire.com/RssFeed/industry/Healthcare.xml",
        "https://www.globenewswire.com/RssFeed/industry/Consumer%20Goods.xml",
        # fallback mega feed:
        "https://www.globenewswire.com/RssFeed/Top%20News%20Releases.xml",
    ]

def ingest_globenewswire(company: str, ticker: Optional[str], max_items:int=50):
    feeds = find_globenewswire_feeds(company)
    company_lc = company.lower()
    seen = 0
    for feed_url in feeds:
        try:
            fp = feedparser.parse(feed_url)
            for entry in fp.entries:
                title = entry.get("title","")
                summary = entry.get("summary","")
                link = entry.get("link","")
                published = entry.get("published") or entry.get("updated")
                if company_lc in (title + " " + summary).lower():
                    # fetch full page for body text
                    text = ""
                    try:
                        r = http_get(link)
                        text = clean_text(r.text)
                    except Exception:
                        # fall back to summary if fetch fails
                        text = clean_text(summary)
                    doc = {
                        "company": company,
                        "ticker": ticker,
                        "source": "PressRelease",
                        "title": title,
                        "url": link,
                        "published_at": parse_date(published) or published,
                        "raw_text": text,
                        "metadata": {"feed": feed_url}
                    }
                    upsert_document(doc)
                    seen += 1
                    print(f"[PR] Saved: {title}")
                    if seen >= max_items:
                        return
        except Exception as e:
            print(f"[PR] Feed error {feed_url}: {e}")

def ingest_motleyfool_transcripts(company: str, ticker: str | None, max_items: int = 8):
    base = "https://www.fool.com/earnings-call-transcripts/"
    try:
        r = http_get(base)
        soup = BeautifulSoup(r.text, "lxml")
        links = []
        for a in soup.select("a[href]"):
            href = a["href"]
            text = (a.get_text() or "").lower()
            # collect likely transcript pages
            if "transcript" in text or "earnings call" in text:
                if href.startswith("/"):
                    href = urljoin(base, href)
                links.append(href)
        # dedupe
        seen=set(); links=[u for u in links if not (u in seen or seen.add(u))]
        saved = 0
        for url in links:
            try:
                rr = http_get(url)
                ss = BeautifulSoup(rr.text, "lxml")
                page_text = ss.get_text(" ", strip=True)
                # keep only pages that actually mention the company/ticker
                if company.lower() not in page_text.lower() and not (ticker and ticker.lower() in page_text.lower()):
                    continue
                title_node = ss.find("h1")
                title = title_node.get_text(strip=True) if title_node else "Earnings Call Transcript"
                tnode = ss.find("time")
                dt = tnode.get("datetime") if tnode and tnode.has_attr("datetime") else (tnode.get_text(strip=True) if tnode else None)
                body_nodes = ss.select("article, main, [class*='content'], .article-body")
                body = max((n.get_text(" ", strip=True) for n in body_nodes), key=len, default=clean_text(rr.text))
                upsert_document({
                    "company": company,
                    "ticker": ticker,
                    "source": "Transcript",
                    "title": title,
                    "url": url,
                    "published_at": parse_date(dt) or dt,
                    "raw_text": body,
                    "metadata": {"site": "motley_fool"}
                })
                print(f"[Transcript] Saved: {title}")
                saved += 1
                if saved >= max_items:
                    break
            except Exception as e:
                print(f"[Transcript] Motley Fool error for {url}: {e}")
    except Exception as e:
        print(f"[Transcript] Motley Fool listing error: {e}")

# =========================
# News: MarketAux (free tier)
# =========================

def ingest_marketaux(company: str, ticker: Optional[str], max_items:int=50):
    if not MARKETAUX_TOKEN:
        print("[News] MARKETAUX_API_TOKEN not set; skipping MarketAux.")
        return
    base = "https://api.marketaux.com/v1/news/all"
    # Strategy: prefer ticker if available, else query by company string.
    params = {
        "api_token": MARKETAUX_TOKEN,
        "limit": min(max_items, 50),
        # The API supports filtering by symbols OR by search term (see docs).
        # We'll include both when ticker is present to improve relevance.
    }
    if ticker:
        params["symbols"] = ticker.upper()
        params["filter_entities"] = "true"
        params["language"] = "en"
    else:
        # fall back to textual search
        params["search"] = company
        params["language"] = "en"
        params["published_after"] = None  # you can set ISO time window to reduce noise

    try:
        r = http_get(base, params=params)
        data = r.json()
        articles = data.get("data", [])
        for a in articles[:max_items]:
            title = a.get("title", "")
            url = a.get("url", "")
            published_at = a.get("published_at") or a.get("published")
            # fetch full article html for robust text (API summaries are often short)
            text = ""
            try:
                rr = http_get(url)
                text = clean_text(rr.text)
            except Exception:
                # fallback to description from API
                text = clean_text(a.get("description") or "")
            doc = {
                "company": company,
                "ticker": ticker,
                "source": "News",
                "title": title,
                "url": url,
                "published_at": parse_date(published_at) or published_at,
                "raw_text": text,
                "metadata": {
                    "marketaux": {k: a.get(k) for k in ("source","entities","snippet","similar","sentiment")}
                }
            }
            upsert_document(doc)
            print(f"[News] Saved: {title}")
    except Exception as e:
        print(f"[News] MarketAux error: {e}")

# =========================
# Earnings Call Transcripts: AlphaStreet (HTML scraping)
# =========================

def guess_alphastreet_listing_urls(company: str, ticker: Optional[str]) -> List[str]:
    """
    AlphaStreet has listing pages you can traverse; we’ll try common patterns.
    If no direct company channel, we’ll fall back to site-wide listing and filter.
    """
    urls = [
        "https://alphastreet.com/earnings-calls/",  # site-wide list
    ]
    # If you know the ticker, AlphaStreet sometimes uses /symbol/TICKER pages:
    if ticker:
        urls.append(f"https://alphastreet.com/symbol/{quote_plus(ticker.upper())}/")
    # Also try a company slug guess:
    slug = re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-")
    urls.append(f"https://alphastreet.com/collection/{slug}/")
    return urls

def extract_transcript_links_from_listing(html: str, company: str, ticker: Optional[str]) -> List[str]:
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.select("a[href]"):
        href = a["href"]
        text = (a.get_text() or "").strip()
        if "/earnings-call/" in href or "/earnings-calls/" in href or "/transcript" in href:
            # filter by company name or ticker in anchor text or nearby
            blob = (text + " " + href).lower()
            ok = False
            if company.lower() in blob:
                ok = True
            if ticker and ticker.lower() in blob:
                ok = True
            if ok:
                if href.startswith("/"):
                    href = urljoin("https://alphastreet.com", href)
                links.append(href)
    # Deduplicate while preserving order
    seen = set(); dedup = []
    for u in links:
        if u not in seen:
            seen.add(u); dedup.append(u)
    return dedup

def fetch_transcript_text(url: str) -> Tuple[str, str]:
    r = http_get(url)
    html = r.text
    soup = BeautifulSoup(html, "lxml")
    # Title
    title = soup.find("h1")
    title = title.get_text(strip=True) if title else (soup.title.get_text(strip=True) if soup.title else "Transcript")
    # Body: try main content area
    possible = []
    for sel in ["article", "main", "[class*='content']", "[class*='post']", ".entry-content"]:
        for node in soup.select(sel):
            possible.append(node.get_text(separator=" ", strip=True))
    body = max(possible, key=len) if possible else clean_text(html)
    return title, body

def ingest_alphastreet(company: str, ticker: Optional[str], max_items:int=10):
    listing_urls = guess_alphastreet_listing_urls(company, ticker)
    collected = 0
    for lst in listing_urls:
        try:
            r = http_get(lst)
            links = extract_transcript_links_from_listing(r.text, company, ticker)
            for link in links:
                try:
                    title, body = fetch_transcript_text(link)
                    # crude date extraction from page or URL
                    dt = None
                    m = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", link)
                    if m:
                        dt = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                    doc = {
                        "company": company,
                        "ticker": ticker,
                        "source": "Transcript",
                        "title": title,
                        "url": link,
                        "published_at": parse_date(dt) or dt,
                        "raw_text": body,
                        "metadata": {"source_site": "AlphaStreet"}
                    }
                    upsert_document(doc)
                    collected += 1
                    print(f"[Transcript] Saved: {title}")
                    if collected >= max_items:
                        return
                except Exception as e:
                    print(f"[Transcript] Error fetching {link}: {e}")
        except Exception as e:
            print(f"[Transcript] Listing error {lst}: {e}")

# =========================
# Orchestration
# =========================

def ingest_company(company: str, ticker: Optional[str] = None,
                   take: Dict[str, int] = None):
    """
    Ingest all sources for a given company.
    :param company: Company name (string).
    :param ticker:  Optional ticker (string).
    :param take:    Dict to control max items per source, e.g.
                    {"sec": 25, "press": 50, "news": 50, "transcripts": 10}
    """
    init_db(DB_PATH)
    take = take or {"sec": 25, "press": 50, "news": 50, "transcripts": 10}

    norm_company, norm_ticker, cik = resolve_company(company, ticker)
    print(f"Resolved -> company: {norm_company} | ticker: {norm_ticker} | cik: {cik}")

    # 1) SEC filings (US only)
    try:
        ingest_sec(norm_company or company, norm_ticker, cik, max_filings=take.get("sec", 25))
    except Exception as e:
        print(f"[SEC] Top-level error: {e}")

    # 2) Press releases (GlobeNewswire RSS)
    try:
        ingest_globenewswire(norm_company or company, norm_ticker, max_items=take.get("press", 50))
    except Exception as e:
        print(f"[PR] Top-level error: {e}")

    # 3) News (MarketAux)
    try:
        ingest_marketaux(norm_company or company, norm_ticker, max_items=take.get("news", 50))
    except Exception as e:
        print(f"[News] Top-level error: {e}")
        
    # 4) Earnings call transcripts (AlphaStreet)
    try:
        ingest_alphastreet(norm_company or company, norm_ticker, max_items=take.get("transcripts", 10))
    except Exception as e:
        print(f"[Transcript] Top-level error: {e}")
    
    try:
        ingest_motleyfool_transcripts(norm_company or company, norm_ticker, max_items=min(5, take.get("transcripts", 10)))
    except Exception as e:
        print(f"[Transcript] Top-level error: {e}")
    

# =========================
# CLI
# =========================

def main():
    import argparse
    p = argparse.ArgumentParser(description="Ingest SEC, PR, News, and Transcripts for a company.")
    p.add_argument("--company", required=True, help="Company name, e.g., 'Apple Inc.'")
    p.add_argument("--ticker", default=None, help="Ticker, e.g., 'AAPL' (optional)")
    p.add_argument("--sec", type=int, default=25, help="Max SEC filings to fetch")
    p.add_argument("--press", type=int, default=50, help="Max press releases to fetch")
    p.add_argument("--news", type=int, default=50, help="Max news articles to fetch")
    p.add_argument("--transcripts", type=int, default=10, help="Max transcripts to fetch")
    args = p.parse_args()

    take = {"sec": args.sec, "press": args.press, "news": args.news, "transcripts": args.transcripts}
    ingest_company(args.company, args.ticker, take)

if __name__ == "__main__":
    main()
