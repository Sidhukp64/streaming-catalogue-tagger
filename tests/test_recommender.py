"""Unit tests for the TF-IDF + cosine similarity recommender."""

import pandas as pd

from recommender import similar_titles


def _sample_catalogue() -> pd.DataFrame:
    """Build a small deterministic catalogue DataFrame for similarity tests."""
    return pd.DataFrame(
        [
            {
                "title": "orbit station",
                "description": "astronauts repair a space station near a distant planet",
                "genres": "sci-fi, adventure",
                "mood": "tense",
                "theme": "science",
            },
            {
                "title": "planet rescue",
                "description": "a space crew launches a mission to rescue astronauts on a planet",
                "genres": "sci-fi, action",
                "mood": "tense",
                "theme": "science",
            },
            {
                "title": "sunny bakery",
                "description": "two cheerful bakers compete in a wedding cake comedy",
                "genres": "comedy, romance",
                "mood": "happy",
                "theme": "romance",
            },
            {
                "title": "midnight verdict",
                "description": "a detective uncovers corrupt evidence during a murder trial",
                "genres": "crime, drama",
                "mood": "dark",
                "theme": "crime",
            },
        ]
    )


def test_similar_titles_ranks_related_content_highest() -> None:
    """Querying a space title should rank the other space title #1."""
    df = _sample_catalogue()
    recs = similar_titles("orbit station", n=3, df=df)

    assert len(recs) == 3
    assert recs.iloc[0]["title"] == "planet rescue"
    assert recs.iloc[0]["similarity"] > recs.iloc[1]["similarity"]


def test_similar_titles_excludes_query_and_respects_limit() -> None:
    """The queried title must never appear in its own recommendations, and n caps rows."""
    df = _sample_catalogue()
    recs = similar_titles("ORBIT STATION", n=2, df=df)

    assert len(recs) == 2
    assert "orbit station" not in recs["title"].tolist()


def test_similar_titles_unknown_title_returns_empty() -> None:
    """A title missing from the catalogue should return an empty DataFrame."""
    df = _sample_catalogue()
    recs = similar_titles("totally unknown movie xyz", n=5, df=df)
    assert recs.empty


def test_similar_titles_empty_inputs_return_empty() -> None:
    """Empty query string, None, or empty DataFrame should safely return empty."""
    df = _sample_catalogue()
    assert similar_titles("", n=5, df=df).empty
    assert similar_titles(None, n=5, df=df).empty
    assert similar_titles("orbit station", n=5, df=pd.DataFrame()).empty


def test_similar_titles_handles_empty_descriptions_and_stopwords() -> None:
    """Stopwords-only or empty text must not crash TF-IDF vectorization."""
    stopword_df = pd.DataFrame(
        [
            {"title": "the", "description": "and is", "genres": "unknown", "mood": "unknown", "theme": "unknown"},
            {"title": "of", "description": "", "genres": "unknown", "mood": "unknown", "theme": "unknown"},
        ]
    )
    recs = similar_titles("the", n=5, df=stopword_df)
    assert recs.empty
