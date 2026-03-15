"""
Exploration script — see what raw API responses look like before running the full pipeline.

Usage:
  python scripts/explore.py --books     # sample Open Library API response
  python scripts/explore.py --games     # sample SteamSpy + Steam Store response
  python scripts/explore.py --embed     # sample Azure OpenAI embedding (requires .env)
  python scripts/explore.py             # run all three
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))


def separator(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ── 1. Open Library ───────────────────────────────────────────────────────────

def explore_books() -> None:
    separator("OPEN LIBRARY — Raw API response (1 fantasy book)")

    url = "https://openlibrary.org/subjects/fantasy.json"
    # Try with details=true first; fall back without it if the server errors
    for params in [{"limit": 1, "offset": 0, "details": "true"}, {"limit": 1, "offset": 0}]:
        r = httpx.get(url, params=params, timeout=20.0)
        if r.status_code == 200:
            break
        print(f"  Retrying without details=true (got {r.status_code})...")
    r.raise_for_status()
    data = r.json()

    works = data.get("works", [])
    if not works:
        print("No works returned.")
        return

    work = works[0]

    print("\n--- Full raw record from subjects endpoint ---")
    print(json.dumps(work, indent=2))

    print("\n--- Fields our code actually uses ---")
    used = {
        "key (source_id)":          work.get("key"),
        "title":                    work.get("title"),
        "authors":                  [a.get("name") for a in (work.get("authors") or [])],
        "subject (tags)":           (work.get("subject") or [])[:5],
        "description":              work.get("description"),
        "first_publish_year":       work.get("first_publish_year"),
        "edition_count":            work.get("edition_count"),
        "cover_id":                 work.get("cover_id"),
    }
    for k, v in used.items():
        print(f"  {k:30s} → {v}")

    print("\n--- Fetching full work detail to show description enrichment ---")
    key = work.get("key")
    if key:
        r2 = httpx.get(f"https://openlibrary.org{key}.json", timeout=20.0)
        detail = r2.json()
        print(f"  description field in detail: {detail.get('description')}")
        print(f"  first_sentence:              {detail.get('first_sentence')}")
        print(f"  excerpts (first):            {(detail.get('excerpts') or [None])[0]}")

    print("\n--- What our normalize_work() produces ---")
    from src.collect_books import normalize_work
    norm = normalize_work(work, "fantasy")
    print(json.dumps(norm, indent=2, default=str))


# ── 2. SteamSpy + Steam Store ─────────────────────────────────────────────────

def explore_games() -> None:
    separator("STEAMSPY — Raw API response (top 3 games)")

    r = httpx.get(
        "https://steamspy.com/api.php",
        params={"request": "top100forever"},
        timeout=30.0,
    )
    r.raise_for_status()
    spy_data = r.json()

    # Take the first 3 entries
    sample_entries = list(spy_data.items())[:3]

    for appid, info in sample_entries:
        print(f"\n--- SteamSpy record: {info.get('name')} (appid {appid}) ---")
        print(json.dumps(info, indent=2))

    # Show Steam Store detail for the first game
    appid, info = sample_entries[0]
    separator(f"STEAM STORE — Detail for '{info.get('name')}' (appid {appid})")

    r2 = httpx.get(
        "https://store.steampowered.com/api/appdetails",
        params={"appids": appid, "filters": "basic,short_description,genres"},
        timeout=20.0,
    )
    r2.raise_for_status()
    store_data = r2.json().get(str(appid), {})

    print("\n--- Full raw Steam Store response ---")
    print(json.dumps(store_data, indent=2))

    print("\n--- Fields our code actually uses ---")
    app = store_data.get("data") or {}
    used = {
        "name":              app.get("name"),
        "short_description": app.get("short_description"),
        "genres":            [g.get("description") for g in (app.get("genres") or [])],
        "release_date":      app.get("release_date"),
    }
    for k, v in used.items():
        print(f"  {k:25s} → {v}")

    print("\n--- SteamSpy tags field (community votes) ---")
    tags = info.get("tags") or {}
    if isinstance(tags, dict):
        top_tags = sorted(tags.items(), key=lambda x: x[1], reverse=True)[:10]
        for tag, votes in top_tags:
            print(f"  {tag:30s} {votes} votes")

    print("\n--- What our normalize_game() produces ---")
    from src.collect_games import normalize_game, fetch_steam_details
    with httpx.Client(timeout=20.0) as client:
        store_detail = fetch_steam_details(appid, client)
    norm = normalize_game(info, store_detail)
    print(json.dumps(norm, indent=2, default=str))


# ── 3. Embeddings ─────────────────────────────────────────────────────────────

def explore_embed() -> None:
    separator("AZURE OPENAI — Embedding example")

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    key = os.getenv("AZURE_OPENAI_KEY")
    deployment = os.getenv("EMBEDDING_DEPLOYMENT", "text-embedding-3-small")

    if not endpoint or not key or "your" in (endpoint + key).lower():
        print("  AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY not set in .env")
        print("  Fill in your Azure AI Foundry credentials first.")
        return

    from openai import AzureOpenAI
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=key,
        api_version="2024-12-01-preview",
    )

    sample_texts = [
        "A dark fantasy RPG with political intrigue, magic, and moral choices.",
        "An epic fantasy novel about a young wizard discovering hidden powers.",
        "A fast-paced racing game with cartoon graphics and power-ups.",
    ]

    print("\nSending 3 sample texts to the embedding model...")
    response = client.embeddings.create(input=sample_texts, model=deployment)
    vectors = [item.embedding for item in response.data]

    print(f"\n  Model:           {deployment}")
    print(f"  Dimensions:      {len(vectors[0])} numbers per embedding")
    print(f"  Texts embedded:  {len(vectors)}")

    print("\n--- First 10 numbers of each vector ---")
    for text, vec in zip(sample_texts, vectors):
        preview = [round(x, 4) for x in vec[:10]]
        print(f"\n  Text:    \"{text[:60]}\"")
        print(f"  Vector:  {preview} ...")

    print("\n--- Cosine similarity between texts ---")
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    matrix = np.array(vectors)
    sims = cosine_similarity(matrix)

    labels = ["Fantasy RPG game", "Fantasy novel", "Racing game"]
    print(f"\n  {'':20s}", end="")
    for l in labels:
        print(f"  {l:20s}", end="")
    print()
    for i, row_label in enumerate(labels):
        print(f"  {row_label:20s}", end="")
        for j in range(len(labels)):
            print(f"  {sims[i][j]:.4f}              ", end="")
        print()

    print("\n  → Fantasy RPG game and Fantasy novel should have HIGH similarity")
    print("  → Racing game should have LOW similarity to both")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Explore raw API responses")
    parser.add_argument("--books", action="store_true", help="Explore Open Library API")
    parser.add_argument("--games", action="store_true", help="Explore SteamSpy + Steam Store API")
    parser.add_argument("--embed", action="store_true", help="Explore Azure OpenAI embeddings")
    args = parser.parse_args()

    run_all = not any([args.books, args.games, args.embed])

    if args.books or run_all:
        explore_books()

    if args.games or run_all:
        explore_games()

    if args.embed or run_all:
        explore_embed()


if __name__ == "__main__":
    main()
