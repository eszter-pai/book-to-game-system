"""
Fetch PC video games from SteamSpy + Steam Store APIs.

Strategy:
1. SteamSpy `?request=all` (paginated) → get appids + owner counts + community tags
2. Sort by owner count, take top GAMES_TARGET_COUNT
3. Steam Store `appdetails` API → fetch short_description + official genres per game

Each record normalized to:
  {id, title, genres, tags, description, release_year, source_url}

Run standalone:
  python -m src.collect_games
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from tenacity import Retrying, stop_after_attempt, wait_exponential

from .utils import env_int, unique


DATA_DIR = Path(__file__).parent.parent / "data"

STEAMSPY_BASE = "https://steamspy.com/api.php"
STEAM_STORE_BASE = "https://store.steampowered.com/api/appdetails"


def _parse_owners(owners_str: str) -> int:
    """Parse SteamSpy's 'owners' range string (e.g. '1,000,000 .. 2,000,000') to a lower-bound int."""
    if not isinstance(owners_str, str):
        return 0
    parts = owners_str.replace(",", "").split("..")
    try:
        return int(parts[0].strip())
    except (ValueError, IndexError):
        return 0


def fetch_steamspy_all(target: int = 1000) -> List[Dict]:
    """
    Fetch game summaries from SteamSpy (paginated).
    Returns a list of raw SteamSpy records sorted by owner count, capped at `target`.
    """
    all_games: Dict[str, Dict] = {}

    with httpx.Client(timeout=30.0) as client:
        page = 0
        # SteamSpy returns ~1000 games per page; usually 2-3 pages is enough for top 1000
        max_pages = 5
        while page < max_pages:
            try:
                for attempt in Retrying(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, max=15)):
                    with attempt:
                        r = client.get(STEAMSPY_BASE, params={"request": "all", "page": page}, timeout=30.0)
                        r.raise_for_status()
                        data = r.json()
            except Exception as e:
                print(f"    SteamSpy page {page} failed: {e}")
                break

            if not data:
                break

            for appid, info in data.items():
                if appid not in all_games:
                    all_games[appid] = info
                    all_games[appid]["appid"] = appid

            print(f"    SteamSpy page {page}: +{len(data)} games (total {len(all_games)})")
            page += 1
            time.sleep(1.0)  # SteamSpy rate limit: ~1 req/sec

    # Sort by owner count descending, take top `target`
    sorted_games = sorted(
        all_games.values(),
        key=lambda g: _parse_owners(g.get("owners", "0")),
        reverse=True,
    )
    return sorted_games[:target]


def fetch_steam_details(appid: str | int, client: httpx.Client) -> Optional[Dict]:
    """Fetch short_description and genres from the Steam Store API for one appid."""
    try:
        for attempt in Retrying(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, max=15)):
            with attempt:
                r = client.get(
                    STEAM_STORE_BASE,
                    params={"appids": str(appid), "filters": "basic,short_description,genres"},
                    timeout=20.0,
                )
                r.raise_for_status()
                data = r.json()
                app_data = data.get(str(appid), {})
                if not app_data.get("success"):
                    return None
                return app_data.get("data") or None
    except Exception:
        return None


def normalize_game(spy: Dict, store: Optional[Dict]) -> Optional[Dict]:
    """Merge SteamSpy + Steam Store data into our normalized schema."""
    title = spy.get("name") or (store or {}).get("name")
    if not title:
        return None

    appid = str(spy.get("appid", ""))

    # Genres: prefer Steam Store's official genres
    store_genres = [g.get("description") for g in ((store or {}).get("genres") or []) if g.get("description")]
    genres = unique([g for g in store_genres if g])

    # Tags: SteamSpy community tags dict (key=tag name, value=vote count)
    tags_raw = spy.get("tags") or {}
    if isinstance(tags_raw, dict):
        # Sort by vote count descending, take top 15
        tags = [t for t, _ in sorted(tags_raw.items(), key=lambda x: x[1], reverse=True)][:15]
    else:
        tags = []

    # Description from Steam Store short_description
    description: Optional[str] = None
    if store:
        desc = store.get("short_description") or store.get("detailed_description") or ""
        # Strip HTML tags (basic)
        import re
        desc = re.sub(r"<[^>]+>", " ", desc).strip()
        desc = re.sub(r"\s+", " ", desc)
        description = desc if desc else None

    # Release year
    release_year: Optional[int] = None
    if store:
        rd = (store.get("release_date") or {}).get("date") or ""
        import re
        year_match = re.search(r"\b(19|20)\d{2}\b", rd)
        if year_match:
            release_year = int(year_match.group())

    source_url = f"https://store.steampowered.com/app/{appid}/" if appid else None

    return {
        "id": appid,
        "title": title,
        "genres": genres,
        "tags": tags,
        "description": description,
        "release_year": release_year,
        "source_url": source_url,
    }


def collect_games(target: int = 1000) -> List[Dict]:
    """Collect top PC games, enrich with Steam Store descriptions, return clean records."""
    print(f"  Fetching top {target} games from SteamSpy...")
    spy_records = fetch_steamspy_all(target=target)
    print(f"  Got {len(spy_records)} SteamSpy records. Fetching Steam Store details...")

    games: List[Dict] = []
    with httpx.Client(timeout=20.0) as client:
        for i, spy in enumerate(spy_records):
            appid = spy.get("appid") or spy.get("appid")
            if not appid:
                continue

            store = fetch_steam_details(appid, client)
            norm = normalize_game(spy, store)
            if norm and norm.get("description"):
                games.append(norm)

            if (i + 1) % 50 == 0:
                print(f"    Processed {i + 1}/{len(spy_records)}, {len(games)} with descriptions")

            time.sleep(1.5)  # Polite delay for Steam Store API

    print(f"Final game count with descriptions: {len(games)}")
    return games


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    games = collect_games(target=env_int("GAMES_TARGET_COUNT", 1000))
    out_path = DATA_DIR / "games.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(games, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(games)} games to {out_path}")
