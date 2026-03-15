"""
One-shot data pipeline: collect books → collect games → generate embeddings.

Usage:
  python scripts/run_pipeline.py              # run all steps
  python scripts/run_pipeline.py --step books  # books only
  python scripts/run_pipeline.py --step games  # games only
  python scripts/run_pipeline.py --step embed  # embed only (requires books.json + games.json)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.utils import env_int

DATA_DIR = Path(__file__).parent.parent / "data"


def step_books() -> None:
    from src.collect_books import collect_books
    DATA_DIR.mkdir(exist_ok=True)
    print("\n=== Step 1: Collecting books ===")
    books = collect_books(per_genre=env_int("BOOKS_PER_GENRE", 300))
    out = DATA_DIR / "books.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(books, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(books)} books → {out}\n")


def step_games() -> None:
    from src.collect_games import collect_games
    DATA_DIR.mkdir(exist_ok=True)
    print("\n=== Step 2: Collecting games ===")
    games = collect_games(target=env_int("GAMES_TARGET_COUNT", 1000))
    out = DATA_DIR / "games.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(games, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(games)} games → {out}\n")


def step_embed() -> None:
    from src.embed import run_embed_pipeline
    print("\n=== Step 3: Generating embeddings ===")
    run_embed_pipeline()
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the book-game recommendation data pipeline")
    parser.add_argument(
        "--step",
        choices=["books", "games", "embed", "all"],
        default="all",
        help="Which pipeline step to run (default: all)",
    )
    args = parser.parse_args()

    start = time.time()

    if args.step in ("books", "all"):
        step_books()

    if args.step in ("games", "all"):
        step_games()

    if args.step in ("embed", "all"):
        step_embed()

    elapsed = time.time() - start
    print(f"Pipeline finished in {elapsed/60:.1f} minutes.")
    print("\nNext step: streamlit run app.py")


if __name__ == "__main__":
    main()
