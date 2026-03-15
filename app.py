"""
Streamlit UI for the Video Game → Book Recommendation System.

Run with:
  streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Game → Book Recommender",
    page_icon="📚",
    layout="wide",
)

# ── Load recommendation data (cached — runs once at startup) ─────────────────
@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_recommender():
    from src.recommender import load_data
    return load_data()


def get_cover_url(cover_id: Optional[str]) -> Optional[str]:
    if not cover_id or cover_id == "None":
        return None
    return f"https://covers.openlibrary.org/b/id/{cover_id}-M.jpg"


def render_book_card(book: dict) -> None:
    """Render a single book recommendation card."""
    cover_url = get_cover_url(book.get("cover_id"))
    score = book.get("score", 0.0)
    title = book.get("title") or "Unknown Title"
    authors = book.get("authors") or []
    genres = book.get("genres") or []
    source_url = book.get("source_url") or ""

    if cover_url:
        st.image(cover_url, use_container_width=True)
    else:
        st.markdown("🖼️ *No cover*")

    st.markdown(f"**{title}**")

    if authors:
        st.caption(", ".join(authors[:2]))

    if genres:
        st.caption(" · ".join(g.title() for g in genres[:3]))

    # Similarity score bar
    st.progress(min(score, 1.0), text=f"Match: {score:.0%}")

    if source_url:
        st.link_button("View on OpenLibrary", source_url, use_container_width=True)


# ── Optional GPT explanation ──────────────────────────────────────────────────
def explain_recommendations(game_title: str, books: list) -> str:
    """Call gpt-4o-mini to explain why these books suit the game's fans."""
    from openai import AzureOpenAI
    client = AzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        api_key=os.getenv("AZURE_OPENAI_KEY", ""),
        api_version="2024-12-01-preview",
    )
    book_list = ", ".join(f'"{b["title"]}"' for b in books[:5])
    prompt = (
        f"A fan of the video game '{game_title}' wants book recommendations. "
        f"They were matched with these books: {book_list}. "
        "In 2-3 sentences, explain the thematic connection between this game and these books. "
        "Be specific and enthusiastic."
    )
    response = client.chat.completions.create(
        model=os.getenv("CHAT_DEPLOYMENT", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        temperature=0.7,
    )
    return response.choices[0].message.content or ""


# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("📚 Game → Book Recommender")
st.markdown("Type a video game name and discover 5 books you might love.")

# Check if embeddings exist before loading
db_path = Path(__file__).parent / "data" / "embeddings.db"
if not db_path.exists():
    st.error(
        "**Embeddings database not found.**\n\n"
        "Run the data pipeline first:\n"
        "```\npython scripts/run_pipeline.py\n```\n\n"
        "This collects book/game data and generates embeddings (~30-60 min, one-time)."
    )
    st.stop()

# Load data
try:
    data = load_recommender()
    game_count = len(data.game_meta)
    book_count = len(data.book_meta)
except Exception as e:
    st.error(f"Failed to load recommendation data: {e}")
    st.stop()

# Search input
col_input, col_info = st.columns([3, 1])
with col_input:
    query = st.text_input(
        "Enter a video game name:",
        placeholder="e.g. The Witcher 3, Hades, Mass Effect...",
        key="game_query",
    )
with col_info:
    st.metric("Games indexed", game_count)
    st.metric("Books indexed", book_count)

if not query:
    st.markdown("---")
    st.markdown(
        "**Try these examples:** The Witcher 3 · Hades · Mass Effect · Stardew Valley · "
        "Dark Souls · Disco Elysium · Hollow Knight · Cyberpunk 2077"
    )
    st.stop()

# Run recommendation
with st.spinner(f'Finding books for "{query}"...'):
    from src.recommender import recommend, find_game
    match = find_game(query, data)
    results = recommend(query, data, top_k=5)

if not results:
    st.warning(
        f'No match found for **"{query}"**.\n\n'
        "Tips:\n"
        "- Check spelling\n"
        "- Try a shorter or more common version of the name\n"
        "- Only PC games are indexed"
    )
    st.stop()

# Show matched game
matched_game = results[0].get("matched_game", {})
st.success(f"Matched game: **{matched_game.get('title', query)}**")

if matched_game.get("genres"):
    genre_str = " · ".join(matched_game["genres"])
    st.caption(f"Genres: {genre_str}")

if matched_game.get("description"):
    with st.expander("Game description"):
        st.write(matched_game["description"])

st.markdown("---")
st.subheader("Recommended Books")

# Render 5 book cards
cols = st.columns(5)
for col, book in zip(cols, results):
    with col:
        render_book_card(book)

# Optional "Why these books?" explanation (requires gpt-4o-mini deployment)
st.markdown("---")
chat_enabled = bool(os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("CHAT_DEPLOYMENT"))
if chat_enabled:
    if st.button("Why these books? 🤔", help="Uses GPT to explain the thematic connection"):
        with st.spinner("Generating explanation..."):
            try:
                explanation = explain_recommendations(matched_game.get("title", query), results)
                st.info(explanation)
            except Exception as e:
                st.warning(f"Explanation unavailable: {e}")
