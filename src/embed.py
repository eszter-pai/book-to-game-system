"""
Embedding pipeline using Azure OpenAI text-embedding-3-small.

Reads data/books.json and data/games.json, generates embeddings for each record,
and stores them in data/embeddings.db (SQLite).

The text blob sent to the embedding model:
  "{title}. Genres: {genres}. Tags: {top10_tags}. {description[:800]}"

Run standalone:
  python -m src.embed
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import List, Dict, Optional

from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "embeddings.db"

EMBEDDING_DEPLOYMENT = os.getenv("EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
BATCH_SIZE = 5   # Records per API call — keeps us within S0 rate limits
BATCH_SLEEP = 1.0  # Seconds between batches


def get_client() -> AzureOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    key = os.getenv("AZURE_OPENAI_KEY")
    if not endpoint or not key:
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY must be set in .env\n"
            "Copy .env.example to .env and fill in your Azure AI Foundry credentials."
        )
    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=key,
        api_version="2024-12-01-preview",
    )


def build_text_blob(record: Dict) -> str:
    """Build the text input for embedding from a book or game record."""
    title = record.get("title") or ""
    genres = ", ".join(record.get("genres") or [])
    tags = ", ".join((record.get("tags") or [])[:10])
    desc = (record.get("description") or "")[:800]
    parts = [f"{title}."]
    if genres:
        parts.append(f"Genres: {genres}.")
    if tags:
        parts.append(f"Tags: {tags}.")
    if desc:
        parts.append(desc)
    return " ".join(parts)


def embed_batch(client: AzureOpenAI, texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts, returning a list of embedding vectors."""
    response = client.embeddings.create(
        input=texts,
        model=EMBEDDING_DEPLOYMENT,
    )
    return [item.embedding for item in response.data]


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS book_embeddings (
            id          TEXT PRIMARY KEY,
            title       TEXT,
            genres      TEXT,
            authors     TEXT,
            description TEXT,
            cover_id    TEXT,
            source_url  TEXT,
            embedding   TEXT
        );
        CREATE TABLE IF NOT EXISTS game_embeddings (
            id          TEXT PRIMARY KEY,
            title       TEXT,
            genres      TEXT,
            tags        TEXT,
            description TEXT,
            source_url  TEXT,
            embedding   TEXT
        );
    """)
    conn.commit()


def already_embedded(conn: sqlite3.Connection, table: str, record_id: str) -> bool:
    row = conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (record_id,)).fetchone()
    return row is not None


def embed_books(client: AzureOpenAI, conn: sqlite3.Connection) -> None:
    books_path = DATA_DIR / "books.json"
    if not books_path.exists():
        print("data/books.json not found — run collect_books first.")
        return

    with open(books_path, encoding="utf-8") as f:
        books: List[Dict] = json.load(f)

    # Skip already-embedded records (supports resuming after interruption)
    pending = [b for b in books if not already_embedded(conn, "book_embeddings", b["id"])]
    print(f"  Books: {len(books)} total, {len(pending)} to embed")

    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        texts = [build_text_blob(b) for b in batch]
        try:
            vectors = embed_batch(client, texts)
        except Exception as e:
            print(f"    Batch {i//BATCH_SIZE + 1} failed: {e} — skipping")
            continue

        for book, vec in zip(batch, vectors):
            conn.execute(
                "INSERT OR REPLACE INTO book_embeddings VALUES (?,?,?,?,?,?,?,?)",
                (
                    book["id"],
                    book.get("title"),
                    json.dumps(book.get("genres") or []),
                    json.dumps(book.get("authors") or []),
                    book.get("description"),
                    str(book.get("cover_id")) if book.get("cover_id") else None,
                    book.get("source_url"),
                    json.dumps(vec),
                ),
            )
        conn.commit()

        if (i // BATCH_SIZE + 1) % 10 == 0:
            print(f"    Embedded {min(i + BATCH_SIZE, len(pending))}/{len(pending)} books")
        time.sleep(BATCH_SLEEP)

    print(f"  Books embedded: {conn.execute('SELECT COUNT(*) FROM book_embeddings').fetchone()[0]}")


def embed_games(client: AzureOpenAI, conn: sqlite3.Connection) -> None:
    games_path = DATA_DIR / "games.json"
    if not games_path.exists():
        print("data/games.json not found — run collect_games first.")
        return

    with open(games_path, encoding="utf-8") as f:
        games: List[Dict] = json.load(f)

    pending = [g for g in games if not already_embedded(conn, "game_embeddings", g["id"])]
    print(f"  Games: {len(games)} total, {len(pending)} to embed")

    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        texts = [build_text_blob(g) for g in batch]
        try:
            vectors = embed_batch(client, texts)
        except Exception as e:
            print(f"    Batch {i//BATCH_SIZE + 1} failed: {e} — skipping")
            continue

        for game, vec in zip(batch, vectors):
            conn.execute(
                "INSERT OR REPLACE INTO game_embeddings VALUES (?,?,?,?,?,?,?)",
                (
                    game["id"],
                    game.get("title"),
                    json.dumps(game.get("genres") or []),
                    json.dumps(game.get("tags") or []),
                    game.get("description"),
                    game.get("source_url"),
                    json.dumps(vec),
                ),
            )
        conn.commit()

        if (i // BATCH_SIZE + 1) % 10 == 0:
            print(f"    Embedded {min(i + BATCH_SIZE, len(pending))}/{len(pending)} games")
        time.sleep(BATCH_SLEEP)

    print(f"  Games embedded: {conn.execute('SELECT COUNT(*) FROM game_embeddings').fetchone()[0]}")


def run_embed_pipeline() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    client = get_client()

    conn = sqlite3.connect(DB_PATH)
    try:
        init_db(conn)
        print("Embedding books...")
        embed_books(client, conn)
        print("Embedding games...")
        embed_games(client, conn)
    finally:
        conn.close()

    print(f"\nEmbeddings saved to {DB_PATH}")


if __name__ == "__main__":
    run_embed_pipeline()
