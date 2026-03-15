"""
Recommendation engine: given a game title, return top-K matching books.

Uses cosine similarity between pre-computed Azure OpenAI embeddings.
Fuzzy title matching handles misspellings and partial titles.

Usage (in Streamlit, cached at startup):
    data = load_data()
    results = recommend(query="The Witcher 3", data=data, top_k=5)
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from thefuzz import process as fuzz_process

DB_PATH = Path(__file__).parent.parent / "data" / "embeddings.db"


@dataclass
class RecommenderData:
    """Holds all in-memory data needed for recommendations."""
    book_meta: List[dict] = field(default_factory=list)
    book_matrix: np.ndarray = field(default_factory=lambda: np.empty((0, 1536)))
    game_meta: List[dict] = field(default_factory=list)
    game_matrix: np.ndarray = field(default_factory=lambda: np.empty((0, 1536)))
    game_titles: List[str] = field(default_factory=list)


def load_data(db_path: Path = DB_PATH) -> RecommenderData:
    """
    Load all embeddings from SQLite into memory.
    Call this once at startup (e.g. with @st.cache_resource).
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"Embeddings database not found at {db_path}\n"
            "Run the data pipeline first: python scripts/run_pipeline.py"
        )

    conn = sqlite3.connect(db_path)
    try:
        book_rows = conn.execute(
            "SELECT id, title, genres, authors, description, cover_id, source_url, embedding FROM book_embeddings"
        ).fetchall()
        game_rows = conn.execute(
            "SELECT id, title, genres, tags, description, source_url, embedding FROM game_embeddings"
        ).fetchall()
    finally:
        conn.close()

    book_meta = []
    book_vecs = []
    for row in book_rows:
        book_meta.append({
            "id": row[0],
            "title": row[1],
            "genres": json.loads(row[2] or "[]"),
            "authors": json.loads(row[3] or "[]"),
            "description": row[4],
            "cover_id": row[5],
            "source_url": row[6],
        })
        book_vecs.append(json.loads(row[7]))

    game_meta = []
    game_vecs = []
    for row in game_rows:
        game_meta.append({
            "id": row[0],
            "title": row[1],
            "genres": json.loads(row[2] or "[]"),
            "tags": json.loads(row[3] or "[]"),
            "description": row[4],
            "source_url": row[5],
        })
        game_vecs.append(json.loads(row[6]))

    book_matrix = np.array(book_vecs, dtype=np.float32) if book_vecs else np.empty((0, 1536), dtype=np.float32)
    game_matrix = np.array(game_vecs, dtype=np.float32) if game_vecs else np.empty((0, 1536), dtype=np.float32)

    return RecommenderData(
        book_meta=book_meta,
        book_matrix=book_matrix,
        game_meta=game_meta,
        game_matrix=game_matrix,
        game_titles=[g["title"] for g in game_meta],
    )


def find_game(query: str, data: RecommenderData, threshold: int = 50) -> Optional[tuple[dict, int]]:
    """
    Fuzzy-match `query` against known game titles.
    Returns (game_metadata_dict, index) or None if no good match.
    Threshold 50 is intentionally permissive to handle partial names.
    """
    if not data.game_titles:
        return None
    best_title, score = fuzz_process.extractOne(query, data.game_titles)
    if score < threshold:
        return None
    idx = data.game_titles.index(best_title)
    return data.game_meta[idx], idx


def recommend(query: str, data: RecommenderData, top_k: int = 5) -> List[dict]:
    """
    Return top_k book recommendations for a game title query.

    Each result dict contains all book metadata plus:
      - matched_game: the game record that was matched
      - score: cosine similarity (0-1, higher = more similar)
    """
    match = find_game(query, data)
    if match is None:
        return []

    game, game_idx = match
    game_vec = data.game_matrix[game_idx].reshape(1, -1)

    if data.book_matrix.shape[0] == 0:
        return []

    sims = cosine_similarity(game_vec, data.book_matrix)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in top_indices:
        book = dict(data.book_meta[idx])
        book["score"] = float(sims[idx])
        book["matched_game"] = game
        results.append(book)

    return results
