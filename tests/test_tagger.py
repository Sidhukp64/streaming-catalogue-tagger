"""Unit tests for keyword-based genre, mood, and theme tagging."""

from tagger import tag_genres, tag_mood, tag_theme, tag_title


def test_tag_title_assigns_expected_tags() -> None:
    """A crime thriller description should receive matching genre, mood, and theme."""
    result = tag_title(
        title="silent precinct",
        description="a veteran detective investigates a dangerous murder conspiracy and corrupt syndicate.",
        listed_in="crime, thriller",
    )
    assert "crime" in result["genres"]
    assert "thriller" in result["genres"]
    assert result["mood"] in {"tense", "dark"}
    assert result["theme"] == "crime"


def test_tag_empty_text_returns_unknown() -> None:
    """Empty strings and None inputs should safely return 'unknown'."""
    assert tag_genres("") == ["unknown"]
    assert tag_mood("") == "unknown"
    assert tag_theme("") == "unknown"
    assert tag_title(None, None, None) == {
        "genres": "unknown",
        "mood": "unknown",
        "theme": "unknown",
    }


def test_tag_unknown_words_returns_unknown() -> None:
    """Unrecognized words that match no rule dictionary should return 'unknown'."""
    text = "zxqplm blargotron quux flimflam"
    assert tag_genres(text, listed_in="") == ["unknown"]
    assert tag_mood(text) == "unknown"
    assert tag_theme(text) == "unknown"


def test_tag_genres_combines_listed_in_and_description() -> None:
    """Genre tagging should pick up keywords from both listed_in and description."""
    genres = tag_genres(
        text="scientists study deep ocean currents and clean energy",
        listed_in="documentary",
    )
    assert "documentary" in genres
    assert "science" in genres


def test_word_boundary_prevents_partial_matches() -> None:
    """Substrings inside unrelated words (like 'glove' or 'darkroom') should not match."""
    assert tag_theme("a lost glove in an empty hallway") == "unknown"
    assert tag_mood("developing photos inside a quiet darkroom") == "unknown"
