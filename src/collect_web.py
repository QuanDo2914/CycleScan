"""Download openly licensed bicycle component photos for train/val.

Sources: Wikimedia Commons and Openverse (no retailer sites). Every image
gets its source page URL (`source`) and license (`license`) recorded in the
manifest. The search term goes into `notes` as a hint only: `label` is
left blank, because Quan assigns every final label by hand.

Grouping: one photographer often shoots the same bike or part from several
angles, so bike_id = part_id = web_<provider>_<creator>. session_id is the
same group id. Images with no creator get their own group. src/split.py
also merges near-duplicate images into one group, so the same photo found
twice (e.g. on Commons and via Openverse) cannot leak across splits.
`context` (installed/isolated) is left blank and set during labeling.

A query that starts with "Category:" lists the files of that Wikimedia Commons
category (and its subcategories, `category_depth` levels) instead of searching.

Usage:
    python -m src.collect_web --config configs/web_collect.yaml
    python -m src.collect_web --config configs/web_collect.yaml --classes pedal saddle
    python -m src.collect_web --config configs/web_collect.yaml --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd
import requests

from src.common import CLASSES, MANIFEST_COLUMNS, RAW_DIR, ROOT, load_config, load_manifest, save_manifest

USER_AGENT = os.environ.get("CYCLESCAN_USER_AGENT", "CycleScan-coursework/0.1 (student ML class project)")
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
OK_MIME = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


@dataclass
class WebImage:
    provider: str      # "wikimedia" or "openverse"
    image_id: str      # provider's own id
    file_url: str      # direct image URL to download
    landing_url: str   # human-readable source page (recorded as `source`)
    license: str       # e.g. "CC BY-SA 4.0"
    creator: str
    ext: str


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def safe_id(text: str) -> str:
    """Short filesystem-safe id. Hash keeps it unique and stable."""
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def normalize_license(name: str) -> str:
    return name.strip().lower().replace("cc ", "").replace(" ", "-")


def license_allowed(license_name: str, allowed: list[str]) -> bool:
    """Match e.g. "CC BY-SA 4.0" against allowed codes like "by-sa"."""
    norm = normalize_license(license_name)
    norm = re.sub(r"-\d+(\.\d+)?$", "", norm)  # drop version
    aliases = {"public-domain": "pdm", "pd": "pdm", "public-domain-mark": "pdm"}
    norm = aliases.get(norm, norm)
    return norm in allowed


# ---------------------------------------------------------------- Wikimedia Commons


def parse_commons(data: dict) -> list[WebImage]:
    images: list[WebImage] = []
    for page in (data.get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        mime = info.get("mime", "")
        if mime not in OK_MIME:
            continue
        meta = info.get("extmetadata", {})
        images.append(
            WebImage(
                provider="wikimedia",
                image_id=str(page.get("pageid", page.get("title", ""))),
                file_url=info.get("thumburl") or info.get("url", ""),
                landing_url=info.get("descriptionurl", ""),
                license=meta.get("LicenseShortName", {}).get("value", ""),
                creator=strip_html(meta.get("Artist", {}).get("value", "")),
                ext=OK_MIME[mime],
            )
        )
    return images


def search_commons(session: requests.Session, query: str, limit: int, width: int) -> Iterator[WebImage]:
    offset = 0
    seen = 0
    while seen < limit:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": min(50, limit - seen),
            "gsroffset": offset,
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": width,
        }
        resp = session.get(COMMONS_API, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        batch = parse_commons(data)
        yield from batch
        seen += params["gsrlimit"]
        if "continue" not in data:
            return
        offset = data["continue"].get("gsroffset", offset + params["gsrlimit"])
        time.sleep(1.0)


def commons_get(session: requests.Session, params: dict, tries: int = 5) -> dict:
    """GET the Commons API, backing off when it throttles (HTTP 429 or a non-JSON reply)."""
    for attempt in range(tries):
        resp = session.get(COMMONS_API, params=params, timeout=30)
        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError:
                pass
        time.sleep(5 * 2**attempt)
    resp.raise_for_status()
    return resp.json()


def commons_subcategories(session: requests.Session, category: str, depth: int) -> list[str]:
    """The category plus its subcategories down to `depth` levels."""
    found, frontier = [category], [category]
    for _ in range(depth):
        nxt = []
        for cat in frontier:
            params = {"action": "query", "format": "json", "list": "categorymembers", "cmtitle": cat,
                      "cmtype": "subcat", "cmlimit": 100}
            data = commons_get(session, params)
            nxt += [m["title"] for m in data.get("query", {}).get("categorymembers", []) if m["title"] not in found]
            time.sleep(0.5)
        found += nxt
        frontier = nxt
    return found


def search_commons_category(session: requests.Session, category: str, limit: int, width: int, depth: int = 1) -> Iterator[WebImage]:
    """Files in a Commons category (and its subcategories), e.g. "Category:Bicycle cassettes"."""
    seen = 0
    for cat in commons_subcategories(session, category, depth):
        cont: dict = {}
        while seen < limit:
            params = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": cat,
                      "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo", "iiprop": "url|mime|extmetadata",
                      "iiurlwidth": width, **cont}
            data = commons_get(session, params)
            batch = parse_commons(data)
            seen += len(batch)
            yield from batch
            if "continue" not in data:
                break
            cont = data["continue"]
            time.sleep(1.0)


# ---------------------------------------------------------------- Openverse


def parse_openverse(data: dict, skip_providers: set[str]) -> list[WebImage]:
    images: list[WebImage] = []
    for r in data.get("results", []):
        if r.get("provider") in skip_providers:
            continue
        ext = "." + (r.get("filetype") or "jpg").lower().replace("jpeg", "jpg")
        if ext not in {".jpg", ".png", ".webp"}:
            continue
        lic = f"CC {r.get('license', '').upper()} {r.get('license_version', '')}".strip()
        if r.get("license") in {"cc0", "pdm"}:
            lic = r["license"].upper()
        images.append(
            WebImage(
                provider="openverse",
                image_id=str(r.get("id", "")),
                file_url=r.get("url", ""),
                landing_url=r.get("foreign_landing_url", ""),
                license=lic,
                creator=r.get("creator") or "",
                ext=ext,
            )
        )
    return images


def search_openverse(
    session: requests.Session, query: str, limit: int, licenses: list[str], skip_providers: set[str]
) -> Iterator[WebImage]:
    page = 1
    seen = 0
    while seen < limit:
        params = {"q": query, "page": page, "page_size": 20, "license": ",".join(licenses)}
        resp = session.get(OPENVERSE_API, params=params, timeout=30)
        if resp.status_code in (400, 401, 429):  # anonymous page limit or throttling
            print(f"  openverse stopped at page {page} (HTTP {resp.status_code})")
            return
        resp.raise_for_status()
        data = resp.json()
        yield from parse_openverse(data, skip_providers)
        seen += 20
        if page >= data.get("page_count", page):
            return
        page += 1
        time.sleep(1.0)


# ---------------------------------------------------------------- download + manifest


def download(session: requests.Session, img: WebImage, out_dir: Path) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{safe_id(img.provider + ':' + img.image_id)}{img.ext}"
    if path.exists():
        return path
    try:
        resp = session.get(img.file_url, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"  download failed: {e}")
        return None
    path.write_bytes(resp.content)
    return path


def creator_slug(creator: str) -> str:
    """Readable, filesystem-safe creator id ("" if there is no creator)."""
    slug = re.sub(r"[^a-z0-9]+", "-", creator.lower()).strip("-")
    return slug[:40].strip("-")


def group_id(img: WebImage) -> str:
    slug = creator_slug(img.creator)
    if not slug or slug in {"unknown", "unknown-author", "anonymous"}:
        slug = "img-" + safe_id(img.provider + ":" + img.image_id)
    return f"web_{img.provider}_{slug}"


def to_row(img: WebImage, path: Path, query_class: str, query: str) -> dict[str, str]:
    group = group_id(img)
    notes = f"query_class={query_class}; query={query}; creator={img.creator[:80]}; file_url={img.file_url}"
    return {
        "image_path": path.relative_to(ROOT).as_posix(),
        "label": "",  # Quan assigns labels; the query is only a hint
        "split": "",
        "bike_id": group,
        "part_id": group,
        "session_id": group,
        "context": "",  # installed/isolated, set during labeling
        "source": img.landing_url,
        "license": img.license,
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/web_collect.yaml")
    parser.add_argument("--classes", nargs="*", default=None, help="subset of classes to collect")
    parser.add_argument("--dry-run", action="store_true", help="search only, no downloads")
    args = parser.parse_args()

    cfg = load_config(args.config)
    allowed: list[str] = cfg["allowed_licenses"]
    caps = cfg["max_images_per_class"]  # an int, or a dict of class -> int
    classes = args.classes or CLASSES
    unknown = set(classes) - set(CLASSES)
    if unknown:
        raise SystemExit(f"unknown classes: {sorted(unknown)}")

    manifest = load_manifest()
    known_sources = set(manifest["source"])
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    # Openverse also indexes Commons; skip those to avoid double downloads.
    skip_ov = {"wikimedia"} if cfg.get("use_wikimedia", True) else set()

    new_rows: list[dict[str, str]] = []
    for cls in classes:
        per_class = caps.get(cls, 0) if isinstance(caps, dict) else caps
        added = 0
        for query in cfg["queries"][cls]:
            if added >= per_class:
                break
            results: list[WebImage] = []
            if query.startswith("Category:"):  # a Wikimedia Commons category, not a search
                results += list(search_commons_category(session, query, cfg["per_query_limit"], cfg["download_width"], cfg.get("category_depth", 1)))
            elif cfg.get("use_wikimedia", True):
                results += list(search_commons(session, query, cfg["per_query_limit"], cfg["download_width"]))
            if cfg.get("use_openverse", True) and not query.startswith("Category:"):
                results += list(search_openverse(session, query, cfg["per_query_limit"], allowed, skip_ov))
            for img in results:
                if added >= per_class:
                    break
                if not img.landing_url or not img.license or img.landing_url in known_sources:
                    continue
                if not license_allowed(img.license, allowed):
                    continue
                known_sources.add(img.landing_url)
                if args.dry_run:
                    added += 1
                    continue
                path = download(session, img, RAW_DIR / "web" / img.provider)
                if path is None:
                    continue
                new_rows.append(to_row(img, path, cls, query))
                added += 1
                time.sleep(0.5)
        print(f"{cls}: {added} new candidate images")

    if args.dry_run:
        print("dry run: nothing downloaded, manifest not written")
        return
    if new_rows:
        merged = pd.concat([manifest, pd.DataFrame(new_rows, columns=MANIFEST_COLUMNS)], ignore_index=True)
        save_manifest(merged)
    print(f"added {len(new_rows)} rows to data/manifest.csv (labels blank: please review and label)")


if __name__ == "__main__":
    main()
