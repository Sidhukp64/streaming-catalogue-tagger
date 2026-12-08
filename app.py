"""Streamlit dashboard for the Streaming Catalogue Tagger and Recommender."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data_loader import load_and_clean_titles
from database import get_all_titles, get_filter_options, insert_titles, query_titles
from recommender import similar_titles
from tagger import tag_dataframe

st.set_page_config(
    page_title="Streaming Catalogue Tagger & Recommender",
    page_icon="🎬",
    layout="wide",
)


def sync_csv_to_database() -> int:
    """Load data/titles.csv, run keyword tagging, and store rows in SQLite."""
    cleaned_df = load_and_clean_titles()
    tagged_df = tag_dataframe(cleaned_df)
    return insert_titles(tagged_df, replace=True)


def ensure_database_populated() -> None:
    """Populate SQLite on first run if the database table is empty."""
    existing = get_all_titles()
    if existing.empty:
        sync_csv_to_database()


def build_genre_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many titles belong to each individual genre tag."""
    if df.empty:
        return pd.DataFrame(columns=["count"])

    exploded = (
        df["genres"]
        .fillna("unknown")
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    exploded = exploded[exploded != ""]
    counts = exploded.value_counts().rename_axis("genre").to_frame("count")
    return counts


def build_mood_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many titles fall under each mood label."""
    if df.empty:
        return pd.DataFrame(columns=["count"])

    counts = (
        df["mood"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .value_counts()
        .rename_axis("mood")
        .to_frame("count")
    )
    return counts


def main() -> None:
    """Render the Streamlit search, recommendation, and analytics dashboard."""
    st.title("🎬 Streaming Catalogue Tagger & Recommender")
    st.caption(
        "AI video-analytics mini prototype: keyword-based genre/mood/theme tagging, "
        "SQLite storage, and TF-IDF content recommendations."
    )

    ensure_database_populated()

    # Sidebar controls for search, tag filters, and reloading data/titles.csv.
    st.sidebar.header("Search & Filters")
    if st.sidebar.button("Reload data/titles.csv", width="stretch"):
        count = sync_csv_to_database()
        st.sidebar.success(f"Reloaded {count} titles into SQLite.")

    options = get_filter_options()
    search_text = st.sidebar.text_input(
        "Search title or description",
        placeholder="e.g. detective, space, family",
    )
    selected_genre = st.sidebar.selectbox("Genre", ["all"] + options["genres"])
    selected_mood = st.sidebar.selectbox("Mood", ["all"] + options["moods"])
    selected_theme = st.sidebar.selectbox("Theme", ["all"] + options["themes"])

    all_df = get_all_titles()
    filtered_df = query_titles(
        search=search_text,
        genre=selected_genre,
        mood=selected_mood,
        theme=selected_theme,
    )

    # Top summary metrics.
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Titles", len(all_df))
    col2.metric("Matching Results", len(filtered_df))
    col3.metric("Unique Genres", len(options["genres"]))
    col4.metric("Mood Categories", len(options["moods"]))

    # Section 1: Filtered Results Table.
    st.subheader("Catalogue Search Results")
    if filtered_df.empty:
        st.info("No results found for your current search and filters. Try broadening your selection.")
    else:
        display_cols = ["title", "genres", "mood", "theme", "description"]
        st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True)

    # Section 2: Similar Titles Recommender.
    st.subheader("Similar Titles Recommender")
    if all_df.empty:
        st.warning("The catalogue is currently empty.")
    else:
        rec_col1, rec_col2, rec_col3 = st.columns([2, 2, 1])
        title_choices = sorted(all_df["title"].tolist())
        picked_title = rec_col1.selectbox("Choose a title", title_choices)
        manual_title = rec_col2.text_input(
            "Or enter a title manually",
            placeholder="Optional: overrides dropdown",
        )
        num_recs = rec_col3.slider("Recommendations", min_value=1, max_value=10, value=5)

        target_title = manual_title.strip() if manual_title.strip() else picked_title
        recs_df = similar_titles(target_title, n=num_recs, df=all_df)

        if recs_df.empty:
            st.warning(f"No similar titles found for '{target_title}'. Check the title spelling or catalogue data.")
        else:
            st.write(f"Top {len(recs_df)} titles similar to **{target_title.lower()}**:")
            st.dataframe(
                recs_df[["title", "similarity", "genres", "mood", "theme", "description"]],
                width="stretch",
                hide_index=True,
            )

    # Section 3: Catalogue Dashboard Charts.
    st.subheader("Catalogue Breakdown")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Titles per Genre**")
        genre_counts = build_genre_counts(all_df)
        if genre_counts.empty:
            st.info("No genre data available.")
        else:
            st.bar_chart(genre_counts)

    with chart_col2:
        st.markdown("**Mood Breakdown**")
        mood_counts = build_mood_counts(all_df)
        if mood_counts.empty:
            st.info("No mood data available.")
        else:
            st.bar_chart(mood_counts)


if __name__ == "__main__":
    main()
