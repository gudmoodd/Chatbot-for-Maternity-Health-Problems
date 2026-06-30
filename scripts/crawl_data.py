import os
import re
import json
import hashlib
import time
from urllib.parse import urljoin, urlparse, urlunparse, unquote
from typing import List, Set, Dict, Tuple, Optional
import xml.etree.ElementTree as ET

import requests
from bs4 import BeautifulSoup
import trafilatura
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

RAW_DIR = os.getenv("RAW_DIR", "data/raw")
SOURCES_FILE = "docs/sources.json"
USER_AGENT = "MaternityBotCrawler/1.0"
TIMEOUT = 20
CRAWL_DELAY_SECONDS = float(os.getenv("CRAWL_DELAY_SECONDS", "0.5"))
CRAWL_ONLY_SOURCES = {
    s.strip().lower()
    for s in os.getenv("CRAWL_ONLY_SOURCES", "").split(",")
    if s.strip()
}

def safe_slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", s.strip().lower())
    return s.strip("-")[:100]

def hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return ""

    clean = parsed._replace(fragment="")

    # Keep query for pagination-style pages but trim accidental trailing slash noise.
    path = clean.path.rstrip("/")
    if not path:
        path = "/"

    clean = clean._replace(path=path)
    return urlunparse(clean)


def _path_starts_with(path: str, prefixes: List[str]) -> bool:
    decoded_path = unquote(path).lower()
    for prefix in prefixes:
        if not prefix:
            continue
        p = prefix.strip().lower()
        if path.lower().startswith(p) or decoded_path.startswith(unquote(p)):
            return True
    return False

def allowed(
    url: str,
    allowed_domains: List[str],
    allowed_path_prefixes: Optional[List[str]] = None,
) -> bool:
    normalized = normalize_url(url)
    if not normalized:
        return False

    parsed = urlparse(normalized)
    netloc = parsed.netloc
    if not any(netloc.endswith(d) for d in allowed_domains):
        return False

    if allowed_path_prefixes:
        return _path_starts_with(parsed.path, allowed_path_prefixes)

    return True


def is_excluded(url: str, exclude_url_patterns: Optional[List[str]] = None) -> bool:
    if not exclude_url_patterns:
        return False

    normalized = normalize_url(url)
    if not normalized:
        return True

    low = unquote(normalized).lower()
    return any(p and p.lower() in low for p in exclude_url_patterns)


def is_binary_asset(url: str) -> bool:
    path = urlparse(url).path
    return bool(
        re.search(
            r"\.(jpg|jpeg|png|gif|svg|css|js|zip|mp4|mp3|pdf|docx?|pptx?|xlsx?)$",
            path,
            re.IGNORECASE,
        )
    )

def get_links(html: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    return [urljoin(base_url, a["href"]) for a in soup.find_all("a", href=True)]

def fetch_url(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.text

def extract_text(html: str, url: str) -> str:
    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        url=url,
    )
    return text or ""

def save_raw_html(source_name: str, url: str, html: str, text: str) -> None:
    base_dir = os.path.join(RAW_DIR, safe_slug(source_name))
    os.makedirs(base_dir, exist_ok=True)
    uid = hash_str(url)

    with open(os.path.join(base_dir, f"{uid}.html"), "w", encoding="utf-8") as f:
        f.write(html)

    with open(os.path.join(base_dir, f"{uid}.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    with open(os.path.join(base_dir, f"{uid}.meta.json"), "w", encoding="utf-8") as f:
        json.dump({"url": url, "timestamp": int(time.time())}, f)

def crawl_source(source: Dict) -> None:
    if source.get("source_type") != "html":
        return

    source_name: str = source["source_name"]
    seed_urls: List[str] = source.get("seed_urls", [])
    max_depth: int = int(source.get("max_depth", 0))
    allowed_domains: List[str] = source.get("allowed_domains", [])
    allowed_path_prefixes: List[str] = source.get("allowed_path_prefixes", [])
    exclude_url_patterns: List[str] = source.get("exclude_url_patterns", [])

    visited: Set[str] = set()
    frontier: List[Tuple[str, int]] = []
    queued: Set[str] = set()

    for u in seed_urls:
        nu = normalize_url(u)
        if nu:
            frontier.append((nu, 0))
            queued.add(nu)

    print(f"== Crawling {source_name} ==")
    pbar = tqdm(total=len(frontier))

    while frontier:
        url, depth = frontier.pop(0)
        pbar.update(1)

        if url in visited:
            continue
        if not allowed(url, allowed_domains, allowed_path_prefixes):
            continue
        if is_excluded(url, exclude_url_patterns):
            continue

        visited.add(url)

        try:
            html = fetch_url(url)
            if CRAWL_DELAY_SECONDS > 0:
                time.sleep(CRAWL_DELAY_SECONDS)
        except Exception as e:
            print(f"[WARN] Failed to fetch {url}: {e}")
            continue

        try:
            text = extract_text(html, url)
            if text.strip():
                save_raw_html(source_name, url, html, text)
        except Exception as e:
            print(f"[WARN] Failed to extract {url}: {e}")
            continue

        if depth < max_depth:
            try:
                links = get_links(html, url)
                filtered = [
                    normalize_url(l)
                    for l in links
                    if normalize_url(l)
                    and allowed(l, allowed_domains, allowed_path_prefixes)
                    and not is_excluded(l, exclude_url_patterns)
                    and not is_binary_asset(l)
                ]
                for l in filtered:
                    if l and l not in visited and l not in queued:
                        frontier.append((l, depth + 1))
                        queued.add(l)
                        pbar.total += 1
            except Exception as e:
                print(f"[WARN] Failed to parse links from {url}: {e}")
                continue

    pbar.close()
    print(f"== Done {source_name} (visited {len(visited)} URLs) ==")

def fetch_rss(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding
    return resp.text

def parse_rss(xml_text: str) -> List[Dict]:
    root = ET.fromstring(xml_text)
    namespaces = {
        "content": "http://purl.org/rss/1.0/modules/content/",
        "dc": "http://purl.org/dc/elements/1.1/",
    }

    items = []
    for item in root.findall(".//item"):
        title = item.find("title").text if item.find("title") is not None else ""
        link = item.find("link").text if item.find("link") is not None else ""

        content_elem = item.find("content:encoded", namespaces)
        html_content = content_elem.text if content_elem is not None else ""

        categories = [cat.text for cat in item.findall("category")]
        pub_date = item.find("pubDate").text if item.find("pubDate") is not None else ""

        if html_content:
            soup = BeautifulSoup(html_content, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
        else:
            text = ""

        items.append(
            {
                "title": title,
                "url": link,
                "html": html_content,
                "text": text,
                "categories": categories,
                "pub_date": pub_date,
            }
        )

    return items

def save_raw_rss(source_name: str, article: Dict) -> None:
    base_dir = os.path.join(RAW_DIR, safe_slug(source_name))
    os.makedirs(base_dir, exist_ok=True)

    uid = hash_str(article["url"])

    with open(os.path.join(base_dir, f"{uid}.html"), "w", encoding="utf-8") as f:
        f.write(article["html"])

    with open(os.path.join(base_dir, f"{uid}.txt"), "w", encoding="utf-8") as f:
        f.write(article["text"])

    meta = {
        "url": article["url"],
        "title": article["title"],
        "categories": article["categories"],
        "pub_date": article["pub_date"],
        "timestamp": int(time.time()),
    }
    with open(os.path.join(base_dir, f"{uid}.meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def main():
    os.makedirs(RAW_DIR, exist_ok=True)

    with open(SOURCES_FILE, "r", encoding="utf-8") as f:
        sources = json.load(f)

    for src in sources:
        source_name = src.get("source_name", "")
        if CRAWL_ONLY_SOURCES and source_name.lower() not in CRAWL_ONLY_SOURCES:
            continue

        if src.get("source_type") == "html":
            crawl_source(src)
        elif src.get("source_type") == "rss":
            source_name = src["source_name"]
            rss_url = src["rss_url"]

            print(f"[{source_name}] Fetching RSS from {rss_url}")

            try:
                xml_text = fetch_rss(rss_url)
                articles = parse_rss(xml_text)

                print(f"[{source_name}] Found {len(articles)} articles")

                for article in tqdm(articles, desc=f"Saving {source_name}"):
                    if article["text"].strip():
                        save_raw_rss(source_name, article)

                print(f"[{source_name}] Done")

            except Exception as e:
                print(f"[{source_name}] Error: {e}")

if __name__ == "__main__":
    main()