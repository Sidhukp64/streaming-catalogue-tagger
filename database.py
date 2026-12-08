"""SQLite storage and query helpers for tagged streaming titles."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "catalogue.db"
TITLE_COLUMNS = ["id", "title", "description", "genres", "mood", "theme"]


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and ensure the parent folder exists."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create the `titles` table if it does not exist yet."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS titles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL,
                genres TEXT NOT NULL,
                mood TEXT NOT NULL,
                theme TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_titles(
    df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
    replace: bool = True,
) -> int:
    """Insert tagged title rows from a DataFrame into SQLite and return row count."""
    init_db(db_path)
    if df.empty:
        return 0

    records = [
        (
            str(row.get("title", "")).strip().lower(),
            str(row.get("description", "")).strip().lower(),
            str(row.get("genres", "unknown")).strip().lower() or "unknown",
            str(row.get("mood", "unknown")).strip().lower() or "unknown",
            str(row.get("theme", "unknown")).strip().lower() or "unknown",
        )
        for _, row in df.iterrows()
        if str(row.get("title", "")).strip()
    ]

    with get_connection(db_path) as conn:
        if replace:
            conn.execute("DELETE FROM titles")
        conn.executemany(
            """
            INSERT OR REPLACE INTO titles (title, description, genres, mood, theme)
            VALUES (?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()

    return len(records)


def query_titles(
    search: str = "",
    genre: str = "all",
    mood: str = "all",
    theme: str = "all",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Query titles using optional search text and genre/mood/theme filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    clean_search = search.strip().lower()
    if clean_search:
        clauses.append("(LOWER(title) LIKE ? OR LOWER(description) LIKE ?)")
        pattern = f"%{clean_search}%"
        params.extend([pattern, pattern])

    clean_genre = genre.strip().lower()
    if clean_genre and clean_genre != "all":
        # Pad with ', ' so 'action' does not partially match another word.
        clauses.append("(', ' || LOWER(genres) || ', ') LIKE ?")
        params.append(f"%, {clean_genre}, %")

    clean_mood = mood.strip().lower()
    if clean_mood and clean_mood != "all":
        clauses.append("LOWER(mood) = ?")
        params.append(clean_mood)

    clean_theme = theme.strip().lower()
    if clean_theme and clean_theme != "all":
        clauses.append("LOWER(theme) = ?")
        params.append(clean_theme)

    sql = "SELECT id, title, description, genres, mood, theme FROM titles"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        return pd.DataFrame(columns=TITLE_COLUMNS)
    return pd.DataFrame([dict(row) for row in rows], columns=TITLE_COLUMNS)


def get_all_titles(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return every title stored in the database."""
    return query_titles(db_path=db_path)


def get_filter_options(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, list[str]]:
    """Return sorted distinct genres, moods, and themes available in the database."""
    df = get_all_titles(db_path=db_path)
    if df.empty:
        return {"genres": [], "moods": [], "themes": []}

    genre_set: set[str] = set()
    for cell in df["genres"].dropna():
        for item in str(cell).split(","):
            cleaned = item.strip()
            if cleaned:
                genre_set.add(cleaned)

    moods = sorted({str(m).strip() for m in df["mood"].dropna() if str(m).strip()})
    themes = sorted({str(t).strip() for t in df["theme"].dropna() if str(t).strip()})
    return {
        "genres": sorted(genre_set),
        "moods": moods,
        "themes": themes,
    }


if __name__ == "__main__":
    from data_loader import load_and_clean_titles
    from tagger import tag_dataframe

    cleaned = load_and_clean_titles()
    tagged = tag_dataframe(cleaned)
    inserted = insert_titles(tagged)
    print(f"Inserted {inserted} titles into {DEFAULT_DB_PATH}")

    sample_results = query_titles(genre="sci-fi", mood="tense")
    print(f"Sci-Fi + Tense matches: {len(sample_results)}")
    print(sample_results[["id", "title", "genres", "mood", "theme"]].head(5).to_string(index=False))
