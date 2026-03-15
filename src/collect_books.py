"""
Fetch books from the Open Library Subjects API.

Collects up to BOOKS_PER_GENRE records per genre for:
  fantasy, science_fiction, romance, thriller/suspense

Each record is normalized to:
  {id, title, genres, tags, description, authors, cover_id, release_year, source_url}

Run standalone:
  python -m src.collect_books
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from tenacity import Retrying, stop_after_attempt, wait_exponential

from .utils import BOOK_GENRES, env_int, safe_description, unique


# Map friendly genre names → Open Library subject keys
SUBJECTS_MAP = {
    "fantasy": "fantasy",
    "science fiction": "science_fiction",
    "romance": "romance",
    "thriller": "thriller",
    "suspense": "suspense",
}

DATA_DIR = Path(__file__).parent.parent / "data"


def normalize_work(work: Dict, queried_genre: str) -> Optional[Dict]:
    """Convert an Open Library work record to our normalized schema."""
    title = work.get("title")
    if not title:
        return None

    subjects = [s for s in (work.get("subject") or []) if isinstance(s, str)]
    lower_subjects = {s.lower() for s in subjects}

    # Derive genres from subject list; fall back to the queried genre
    genres = [g for g in BOOK_GENRES if g in lower_subjects]
    if not genres:
        genres = [queried_genre]

    authors = [a["name"] for a in (work.get("authors") or []) if a.get("name")]
    desc = safe_description(work.get("description"))

    try:
        edition_count = int(work.get("edition_count") or 0)
    except (ValueError, TypeError):
        edition_count = 0

    key = work.get("key")  # e.g. "/works/OL12345W"
    source_url = f"https://openlibrary.org{key}" if isinstance(key, str) else None

    # Cover image ID (integer) — used to build cover URLs in the UI
    covers = work.get("cover_id") or (work.get("covers") or [None])[0]
    cover_id = int(covers) if covers and str(covers).lstrip("-").isdigit() else None
    # Ignore placeholder "-1" cover id
    if cover_id is not None and cover_id < 0:
        cover_id = None

    try:
        release_year = int(work.get("first_publish_year") or 0) or None
    except (ValueError, TypeError):
        release_year = None

    return {
        "id": key,
        "title": title,
        "genres": unique([g.lower() for g in genres]),
        "tags": unique([s.strip() for s in subjects]),
        "description": desc,
        "authors": unique(authors),
        "cover_id": cover_id,
        "release_year": release_year,
        "source_url": source_url,
        # Internal filter/sort fields — stripped before saving
        "_first_publish_year": release_year,
        "_edition_count": edition_count,
    }


def _fetch_subject_page(client: httpx.Client, subject_key: str, limit: int, offset: int) -> List[Dict]:
    """Fetch one page of works for a subject from Open Library."""
    url = f"https://openlibrary.org/subjects/{subject_key}.json"
    for attempt in Retrying(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=10)):
        with attempt:
            r = client.get(url, params={"limit": limit, "offset": offset, "details": "true"}, timeout=20.0)
            # Open Library occasionally returns 500 with details=true; retry without it
            if r.status_code == 500:
                r = client.get(url, params={"limit": limit, "offset": offset}, timeout=20.0)
            r.raise_for_status()
            return r.json().get("works") or []
    return []


def fetch_subject(genre: str, target: int) -> List[Dict]:
    """Fetch normalized works for a genre, sorted by edition count (popularity proxy).

    Fetches 2× the target so we have enough candidates after the post-2000 filter,
    then sorts by edition_count descending and returns the top `target`.
    """
    subject_key = SUBJECTS_MAP.get(genre, genre)
    per_page = 50
    fetch_limit = target * 2  # oversample to have enough after filtering
    out: List[Dict] = []
    seen_ids: set = set()

    with httpx.Client(timeout=20.0) as client:
        offset = 0
        while len(out) < fetch_limit:
            works = _fetch_subject_page(client, subject_key, per_page, offset)
            if not works:
                break
            for w in works:
                norm = normalize_work(w, genre)
                if not norm or norm["id"] in seen_ids:
                    continue
                seen_ids.add(norm["id"])
                out.append(norm)
            offset += len(works)
            time.sleep(0.2)

    # Sort by edition count descending (most-published = most popular),
    # apply post-2000 filter after sorting so we keep the best candidates
    out.sort(key=lambda b: b.get("_edition_count") or 0, reverse=True)
    post_2000 = [b for b in out if (b.get("_first_publish_year") or 0) >= 2000]
    return post_2000[:target]


def _pick_desc_from_work_json(work_json: Dict) -> Optional[str]:
    """Try several fields to extract a description from a work detail response."""
    d = safe_description(work_json.get("description"))
    if d:
        return d
    for excerpt in (work_json.get("excerpts") or []):
        text = safe_description(excerpt.get("excerpt") or excerpt.get("text") or excerpt.get("value"))
        if text:
            return text
    return safe_description(work_json.get("first_sentence")) or safe_description(work_json.get("notes"))


def enrich_descriptions(items: List[Dict], max_requests: Optional[int] = None, sleep: float = 0.2) -> List[Dict]:
    """Fetch descriptions for items that are missing one, via Work and Edition endpoints."""
    cap = max_requests if max_requests is not None else env_int("OL_MAX_ENRICH_REQUESTS", 500)
    made = 0

    with httpx.Client(timeout=20.0) as client:
        for item in items:
            if made >= cap:
                break
            if item.get("description"):
                continue
            key = item.get("id")
            if not (isinstance(key, str) and key.startswith("/works/")):
                continue
            try:
                for attempt in Retrying(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=8)):
                    with attempt:
                        r = client.get(f"https://openlibrary.org{key}.json", timeout=20.0)
                        r.raise_for_status()
                        desc = _pick_desc_from_work_json(r.json())
                        if desc:
                            item["description"] = desc
                            break
                # Editions fallback if still no description
                if not item.get("description"):
                    for attempt in Retrying(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, max=8)):
                        with attempt:
                            r = client.get(f"https://openlibrary.org{key}/editions.json", params={"limit": 10}, timeout=20.0)
                            r.raise_for_status()
                            eds = r.json().get("entries") or []
                            for ed in eds:
                                desc = safe_description(ed.get("description")) or safe_description(ed.get("first_sentence"))
                                if desc:
                                    item["description"] = desc
                                    break
                            break
            except Exception:
                pass
            made += 1
            time.sleep(sleep)

    return items


def collect_books(per_genre: int = 300) -> List[Dict]:
    """Collect books across all genres, enrich descriptions, return clean records."""
    genres = ["fantasy", "science fiction", "romance", "thriller"]
    all_books: List[Dict] = []
    seen_ids: set = set()

    for genre in genres:
        print(f"  Fetching {per_genre} {genre} books...")
        books = fetch_subject(genre, per_genre)
        for b in books:
            if b["id"] not in seen_ids:
                seen_ids.add(b["id"])
                all_books.append(b)
        print(f"    → {len(books)} fetched, total so far: {len(all_books)}")

    print(f"Enriching missing descriptions ({len([b for b in all_books if not b.get('description')])} missing)...")
    all_books = enrich_descriptions(all_books)

    # Drop internal filter fields and books still missing description
    clean = []
    for b in all_books:
        b.pop("_first_publish_year", None)
        b.pop("_edition_count", None)
        if b.get("description"):
            clean.append(b)

    print(f"Final book count with descriptions: {len(clean)}")
    return clean


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    books = collect_books(per_genre=env_int("BOOKS_PER_GENRE", 300))
    out_path = DATA_DIR / "books.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(books, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(books)} books to {out_path}")
