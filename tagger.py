"""Keyword-rule tagger for genres, mood, and theme."""

from __future__ import annotations

import re
import pandas as pd

# Editable dictionary of genre rules: genre_tag -> keywords.
GENRE_RULES: dict[str, list[str]] = {
    "crime": ["crime", "criminal", "detective", "murder", "heist", "precinct", "alibi", "syndicate", "corrupt"],
    "drama": ["drama", "grief", "forgive", "sacrifices", "estranged", "struggling", "courtroom", "prosecutor"],
    "thriller": ["thriller", "undercover", "conspiracy", "crisis", "threatens", "racing against", "survival"],
    "comedy": ["comedy", "hilarious", "funny", "laughs", "laughter", "clumsy", "roommates", "bakers"],
    "romance": ["romance", "love", "wedding", "date", "rival", "letters", "heart"],
    "sci-fi": ["sci-fi", "space", "astronauts", "planet", "galaxy", "galaxies", "robot", "ai", "futuristic", "star", "quantum"],
    "action": ["action", "rescue", "fights", "battle", "chase", "mission", "agent"],
    "adventure": ["adventure", "voyage", "expedition", "portal", "frontier", "explore"],
    "family": ["family", "parent", "daughter", "siblings", "generations", "childhood", "home", "hometown"],
    "documentary": ["documentary", "researchers", "scientists", "engineers", "true story", "astronomers"],
    "science": ["science", "climate", "ocean", "oceans", "medical", "energy", "universe", "dna", "robotics"],
    "horror": ["horror", "ghost", "haunted", "nightmares", "curses", "gruesome", "terrifying", "sinister", "chilling"],
    "mystery": ["mystery", "secret", "secrets", "uncover", "investigates", "hidden", "witness", "evidence"],
    "animation": ["animation", "panda", "wizard", "talking toys", "dragon", "magical"],
    "sports": ["sports", "athlete", "coach", "champions", "runner", "team", "squad", "games"],
    "biography": ["biography", "true story", "based on a true"],
}

# Editable dictionary of mood rules: mood_label -> keywords.
MOOD_RULES: dict[str, list[str]] = {
    "happy": ["happy", "joy", "cheerful", "hilarious", "funny", "laughs", "laughter", "bright", "sunny"],
    "tense": ["tense", "racing against", "crisis", "threatens", "undercover", "battle", "survival", "danger", "dangerous", "fail"],
    "emotional": ["emotional", "grief", "loss", "forgive", "heal", "sacrifices", "heartfelt", "estranged", "bond", "memories"],
    "dark": ["dark", "murder", "corrupt", "ruthless", "terrifying", "ghost", "haunted", "curses", "sinister", "nightmares", "gruesome", "chilling", "madness"],
    "inspiring": ["inspiring", "inspire", "courage", "triumph", "overcomes", "hopeful", "grit", "champions", "inventing", "clean energy"],
}

# Editable dictionary of theme rules: theme_label -> keywords.
THEME_RULES: dict[str, list[str]] = {
    "family": ["family", "parent", "daughter", "siblings", "generations", "childhood", "home", "farm", "hometown"],
    "crime": ["crime", "criminal", "detective", "murder", "heist", "syndicate", "corrupt", "gang", "prosecutor"],
    "romance": ["romance", "love", "wedding", "date", "sparking", "bakers"],
    "science": ["science", "scientists", "astronauts", "space", "planet", "galaxy", "galaxies", "robot", "ai", "energy", "climate", "universe", "marine"],
    "friendship": ["friendship", "friends", "team", "teamwork", "loyal", "squad", "roommates", "companions"],
    "supernatural": ["ghost", "haunted", "curses", "wizard", "magical", "portal", "nightmares"],
    "perseverance": ["athlete", "coach", "champions", "runner", "impossible odds", "overcomes", "poverty", "courage"],
}


def _normalize_text(text: str | None) -> str:
    """Safely convert input text into a trimmed lowercase string."""
    if not text or not isinstance(text, str):
        return ""
    return text.strip().lower()


def _count_keyword_matches(text: str, keywords: list[str]) -> int:
    """Count how many rule keywords appear as whole words/phrases in `text`."""
    if not text:
        return 0
    matches = 0
    for keyword in keywords:
        pattern = rf"(?<!\w){re.escape(keyword.lower())}(?!\w)"
        if re.search(pattern, text):
            matches += 1
    return matches


def _best_matching_label(text: str, rules: dict[str, list[str]]) -> str:
    """Return the label with the most keyword matches, or 'unknown' if none match."""
    clean_text = _normalize_text(text)
    if not clean_text:
        return "unknown"

    best_label = "unknown"
    best_score = 0
    for label, keywords in rules.items():
        score = _count_keyword_matches(clean_text, keywords)
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


def tag_genres(text: str | None, listed_in: str | None = "") -> list[str]:
    """Assign matching genre tags from `GENRE_RULES`, or ['unknown'] if none match."""
    combined = f"{_normalize_text(listed_in)} {_normalize_text(text)}".strip()
    if not combined:
        return ["unknown"]

    matched = [
        genre
        for genre, keywords in GENRE_RULES.items()
        if _count_keyword_matches(combined, keywords) > 0
    ]
    return matched if matched else ["unknown"]


def tag_mood(text: str | None) -> str:
    """Assign a single mood label from `MOOD_RULES`, or 'unknown' if none match."""
    return _best_matching_label(text or "", MOOD_RULES)


def tag_theme(text: str | None) -> str:
    """Assign a single theme label from `THEME_RULES`, or 'unknown' if none match."""
    return _best_matching_label(text or "", THEME_RULES)


def tag_title(title: str | None, description: str | None, listed_in: str | None = "") -> dict[str, str]:
    """Return genre tags, mood, and theme for a single title record."""
    combined_text = f"{_normalize_text(title)} {_normalize_text(description)}".strip()
    genres = tag_genres(combined_text, listed_in=listed_in)
    return {
        "genres": ", ".join(genres),
        "mood": tag_mood(combined_text),
        "theme": tag_theme(combined_text),
    }


def tag_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add `genres`, `mood`, and `theme` columns to a cleaned titles DataFrame."""
    tagged = df.copy()
    results = [
        tag_title(
            row.get("title", ""),
            row.get("description", ""),
            row.get("listed_in", ""),
        )
        for _, row in tagged.iterrows()
    ]
    tags_df = pd.DataFrame(results, index=tagged.index)
    tagged["genres"] = tags_df["genres"]
    tagged["mood"] = tags_df["mood"]
    tagged["theme"] = tags_df["theme"]
    return tagged


if __name__ == "__main__":
    from data_loader import load_and_clean_titles

    sample_df = load_and_clean_titles()
    tagged_df = tag_dataframe(sample_df)
    print(tagged_df[["title", "genres", "mood", "theme"]].head(10).to_string(index=False))
    print("\nMood counts:")
    print(tagged_df["mood"].value_counts().to_string())
    print("\nTheme counts:")
    print(tagged_df["theme"].value_counts().to_string())
