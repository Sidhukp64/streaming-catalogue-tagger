"""TF-IDF + cosine similarity recommender for streaming titles."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from database import get_all_titles

RECOMMENDATION_COLUMNS = ["title", "description", "genres", "mood", "theme", "similarity"]


def _empty_recommendations() -> pd.DataFrame:
    """Return an empty DataFrame with the standard recommendation columns."""
    return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)


def similar_titles(
    title: str | None,
    n: int = 5,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Find the top `n` most similar titles using TF-IDF on title + description."""
    if not title or not isinstance(title, str) or not title.strip() or n <= 0:
        return _empty_recommendations()

    catalogue = df.copy() if df is not None else get_all_titles()
    if catalogue.empty or len(catalogue) < 2 or "title" not in catalogue.columns:
        return _empty_recommendations()

    # Prepare clean text columns and ensure missing values never break vectorization.
    catalogue = catalogue.reset_index(drop=True)
    catalogue["title_clean"] = catalogue["title"].fillna("").astype(str).str.strip().str.lower()
    desc_series = (
        catalogue["description"].fillna("").astype(str).str.strip().str.lower()
        if "description" in catalogue.columns
        else pd.Series([""] * len(catalogue), index=catalogue.index)
    )
    catalogue["combined_text"] = (catalogue["title_clean"] + " " + desc_series).str.strip()

    query_title = title.strip().lower()
    matching_indices = catalogue.index[catalogue["title_clean"] == query_title].tolist()
    if not matching_indices:
        return _empty_recommendations()

    target_idx = matching_indices[0]

    # Build TF-IDF matrix; handle empty vocabulary (e.g. only stopwords/empty text).
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(catalogue["combined_text"])
    except ValueError:
        return _empty_recommendations()

    scores = cosine_similarity(tfidf_matrix[target_idx], tfidf_matrix).flatten()

    # Pair each row index with its score, excluding the queried title itself.
    ranked = sorted(
        ((idx, float(score)) for idx, score in enumerate(scores) if idx != target_idx),
        key=lambda item: item[1],
        reverse=True,
    )[:n]

    if not ranked:
        return _empty_recommendations()

    results: list[dict[str, object]] = []
    for idx, score in ranked:
        row = catalogue.iloc[idx]
        results.append(
            {
                "title": row.get("title", ""),
                "description": row.get("description", ""),
                "genres": row.get("genres", "unknown"),
                "mood": row.get("mood", "unknown"),
                "theme": row.get("theme", "unknown"),
                "similarity": round(score, 4),
            }
        )

    return pd.DataFrame(results, columns=RECOMMENDATION_COLUMNS)


if __name__ == "__main__":
    sample_query = "solar pulse"
    recs = similar_titles(sample_query, n=5)
    print(f"Top 5 recommendations for '{sample_query}':")
    print(recs[["title", "genres", "mood", "similarity"]].to_string(index=False))

    missing_recs = similar_titles("non existent movie title")
    print(f"\nMissing title rows returned: {len(missing_recs)}")
