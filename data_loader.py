"""Load, generate (if missing), and clean the streaming titles CSV."""

from __future__ import annotations

import random
from pathlib import Path
import pandas as pd

# Default location for the input dataset relative to this project folder.
DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data" / "titles.csv"
REQUIRED_COLUMNS = ["title", "description", "listed_in"]

# Realistic story templates used when generating a sample dataset of 200 titles.
# Each entry defines (listed_in genres, title prefixes, title suffixes, description templates).
_SAMPLE_TEMPLATES = [
    (
        "Crime, Drama, Thriller",
        ["Midnight", "Silent", "Broken", "Shadow", "Cold", "Hidden", "Last", "Red", "Iron", "Hollow"],
        ["Harbor", "Witness", "Alibi", "Precinct", "Signal", "Verdict", "Evidence", "Trail", "Case", "Vault"],
        [
            "A veteran detective investigates a dangerous murder conspiracy in {place} while racing against a corrupt syndicate.",
            "After a secret heist goes wrong, an undercover agent must uncover a dark crime network before time runs out.",
            "A tense courtroom battle forces a prosecutor to confront buried secrets and a ruthless criminal gang.",
        ],
    ),
    (
        "Comedy, Romance",
        ["Sunny", "Accidental", "Weekend", "Sweet", "Love in", "Coffee at", "My", "Almost", "Two", "Lucky"],
        ["Bistro", "Paris", "Weddings", "Roommates", "Summer", "Brunch", "Neighbors", "Taxis", "Letters", "Sundays"],
        [
            "Two rival bakers fall in love during a hilarious holiday competition filled with warm family laughs.",
            "A cheerful wedding planner and a cynical musician pretend to date, sparking an unexpected romance.",
            "Best friends share a small apartment and discover joy, laughter, and true love in the big city.",
        ],
    ),
    (
        "Sci-Fi, Action, Adventure",
        ["Orbit", "Quantum", "Starlight", "Neon", "Solar", "Cyber", "Deep", "Galactic", "Nova", "Chrono"],
        ["Station", "Horizon", "Protocol", "Colony", "Drift", "Engine", "Voyage", "Frontier", "Pulse", "Sector"],
        [
            "A fearless crew travels across space to rescue a stranded science colony near a collapsing star.",
            "In a futuristic robot city, a young engineer discovers a secret AI experiment that threatens humanity.",
            "Astronauts aboard a distant planet mission face a tense survival crisis when communications fail.",
        ],
    ),
    (
        "Drama, Family",
        ["Homeward", "Golden", "Autumn", "Little", "Quiet", "Paper", "River", "Old", "Summer", "Bridge"],
        ["Porch", "Orchard", "Promises", "Town", "Letters", "Kitchen", "Roots", "Years", "Street", "House"],
        [
            "Three generations of a family reunite at their childhood home to heal old grief and forgive each other.",
            "A devoted single parent sacrifices everything to give their daughter a hopeful future and warm home.",
            "After a heartfelt loss, two estranged siblings bond over memories and rebuild their family farm.",
        ],
    ),
    (
        "Documentary, Science",
        ["Inside", "Secrets of", "Beyond", "Earth's", "The", "Planet", "Wild", "Living", "Hidden", "Future of"],
        ["Oceans", "Brain", "Volcanoes", "Cosmos", "Forests", "Climate", "Robotics", "DNA", "Glaciers", "Energy"],
        [
            "Scientists explore deep ocean trenches to uncover rare marine life and inspiring climate discoveries.",
            "An inspiring look at how medical researchers and engineers are inventing clean energy for tomorrow.",
            "Astronomers capture breathtaking images of distant galaxies to explain the science of our universe.",
        ],
    ),
    (
        "Horror, Mystery",
        ["Whispering", "Cursed", "Dead", "Pale", "Haunted", "Bleak", "Wicked", "Dark", "Foggy", "Grim"],
        ["Manor", "Cabin", "Asylum", "Woods", "Mirror", "Attic", "Hollow", "Chapel", "Basement", "Island"],
        [
            "A group of friends trapped in an isolated cabin encounter a terrifying ghost and dark curses.",
            "When a journalist investigates a haunted village, sinister nightmares blur reality and madness.",
            "A chilling mystery unfolds as a family moves into an old house with a gruesome hidden past.",
        ],
    ),
    (
        "Animation, Family, Comedy",
        ["Captain", "Mighty", "Tiny", "Happy", "Bouncy", "Brave", "Super", "Magic", "Fuzzy", "Sunny"],
        ["Paws", "Dragon", "Turtles", "Island", "Treehouse", "Band", "Puffins", "Express", "Camp", "Squad"],
        [
            "A cheerful young panda and loyal animal friends go on a funny adventure to save their forest.",
            "A clumsy apprentice wizard teams up with talking toys to bring joy back to a sleepy kingdom.",
            "Siblings discover a magical backyard portal and learn the power of friendship and teamwork.",
        ],
    ),
    (
        "Drama, Sports, Biography",
        ["Final", "Rising", "Chasing", "Underdog", "Heart of", "Victory", "One Last", "Against", "Breakaway", "First"],
        ["Lap", "Glory", "Champion", "Ring", "Court", "Track", "Climb", "Goal", "Sprint", "Dream"],
        [
            "An injured athlete fights back against impossible odds to inspire an entire hometown team.",
            "A determined coach transforms a struggling school squad into champions through grit and friendship.",
            "Based on a true story of courage, a young runner overcomes poverty to triumph at the world games.",
        ],
    ),
]

_PLACES = ["Chicago", "Seattle", "Mumbai", "London", "Tokyo", "Boston", "Lisbon", "Toronto"]


def generate_sample_csv(csv_path: str | Path = DEFAULT_CSV_PATH, num_titles: int = 200) -> Path:
    """Create a realistic sample CSV with `num_titles` unique streaming entries."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    rows: list[dict[str, str]] = []
    used_titles: set[str] = set()

    # Build a shuffled pool of candidate (genre, title, description) entries.
    candidates: list[tuple[str, str, str]] = []
    for genres, prefixes, suffixes, desc_templates in _SAMPLE_TEMPLATES:
        for prefix in prefixes:
            for suffix in suffixes:
                title = f"{prefix} {suffix}"
                desc_template = rng.choice(desc_templates)
                description = desc_template.format(place=rng.choice(_PLACES))
                candidates.append((genres, title, description))

    rng.shuffle(candidates)

    for genres, title, description in candidates:
        if title.lower() in used_titles:
            continue
        used_titles.add(title.lower())
        rows.append(
            {
                "title": title,
                "description": description,
                "listed_in": genres,
            }
        )
        if len(rows) >= num_titles:
            break

    # Fallback in case num_titles exceeds unique template combinations.
    counter = 1
    while len(rows) < num_titles:
        genres, prefixes, suffixes, desc_templates = _SAMPLE_TEMPLATES[counter % len(_SAMPLE_TEMPLATES)]
        title = f"{rng.choice(prefixes)} {rng.choice(suffixes)} {counter}"
        if title.lower() not in used_titles:
            used_titles.add(title.lower())
            rows.append(
                {
                    "title": title,
                    "description": rng.choice(desc_templates).format(place=rng.choice(_PLACES)),
                    "listed_in": genres,
                }
            )
        counter += 1

    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(path, index=False)
    return path


def load_and_clean_titles(csv_path: str | Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load titles CSV (generating 200 samples if missing) and clean text fields."""
    path = Path(csv_path)
    if not path.exists():
        generate_sample_csv(path, num_titles=200)

    # Read all columns as strings so missing values stay predictable.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    # Keep only the expected columns and avoid mutating slices.
    df = df[REQUIRED_COLUMNS].copy()

    # Fill any missing values, trim whitespace, and lowercase all text columns.
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip().str.lower()

    # Drop rows with an empty title, then remove duplicate titles.
    df = df[df["title"] != ""]
    df = df.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)

    return df


if __name__ == "__main__":
    cleaned_df = load_and_clean_titles()
    print(f"Loaded and cleaned {len(cleaned_df)} titles from {DEFAULT_CSV_PATH}")
    print(cleaned_df.head(5).to_string(index=False))
