# Streaming Catalogue Tagger and Recommender

A beginner-friendly AI video-analytics portfolio project that automatically tags streaming titles with **genres**, **mood**, and **theme**, stores them in **SQLite**, recommends similar titles using **TF-IDF + cosine similarity**, and provides an interactive **Streamlit** search and analytics dashboard.

## What It Does

1. **Loads & Cleans Data (`data_loader.py`)**: Reads `data/titles.csv` (`title`, `description`, `listed_in`), or auto-generates 200 realistic sample titles if the CSV does not exist. Removes duplicate titles, fills missing descriptions, and lowercases text.
2. **Tags Titles (`tagger.py`)**: Uses editable keyword dictionaries to assign genre tags, a mood (e.g., `happy`, `tense`, `emotional`, `dark`, `inspiring`), and a theme (e.g., `family`, `crime`, `romance`, `science`, `friendship`), defaulting to `"unknown"` when nothing matches.
3. **Stores & Queries (`database.py`)**: Saves tagged titles in a local SQLite database (`data/catalogue.db`) and supports filtered search by keyword, genre, mood, and theme.
4. **Recommends Similar Titles (`recommender.py`)**: Vectorizes `title + description` with TF-IDF and ranks similar titles using cosine similarity via `similar_titles(title, n=5)`.
5. **Interactive Dashboard (`app.py`)**: Displays search/filter controls, a results table, a "Similar Titles" recommender panel, and two charts (Titles per Genre and Mood Breakdown).

## Tech Used

- **Python 3.10+**
- **pandas** — CSV loading and data cleaning
- **SQLite (`sqlite3`)** — lightweight local database storage
- **scikit-learn** — TF-IDF vectorization and cosine similarity
- **Streamlit** — interactive search UI and charts
- **pytest** — automated unit testing

## Project Structure

```text
streaming-catalogue-tagger/
├── data/
│   ├── titles.csv           # Your CSV (optional) or auto-generated 200 sample titles
│   └── catalogue.db         # SQLite database created when running database.py or app.py
├── tests/
│   ├── conftest.py          # Adds project root to Python path for pytest
│   ├── test_tagger.py       # Unit tests for keyword tagging and edge cases
│   └── test_recommender.py  # Unit tests for TF-IDF recommendations and edge cases
├── data_loader.py           # CSV loader, cleaner, and 200-title sample generator
├── tagger.py                # Editable keyword rules for genres, mood, and theme
├── database.py              # SQLite table creation, insert, and query functions
├── recommender.py           # TF-IDF + cosine similarity recommender
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## How to Run (Exact Commands)

Open a terminal inside the `streaming-catalogue-tagger` folder:

```powershell
cd C:\Users\kpsid\OneDrive\Desktop\streaming-catalogue-tagger
```

1. **Install dependencies** (optional: activate a virtual environment first):

```powershell
python -m pip install -r requirements.txt
```

2. **(Optional) Add your own dataset**:
   Place a CSV at `data/titles.csv` with columns `title`, `description`, `listed_in`. If you skip this step, `data_loader.py` generates 200 sample titles automatically.

3. **Run the pipeline modules individually** (optional verification):

```powershell
python data_loader.py
python tagger.py
python database.py
python recommender.py
```

4. **Launch the Streamlit dashboard**:

```powershell
python -m streamlit run app.py
```

5. **Run the unit tests**:

```powershell
python -m pytest -v
```

## Limitations

1. **Keyword rules miss nuance and synonyms**: `tagger.py` checks exact words/phrases from static dictionaries, so sarcasm, negations (e.g., *"not a comedy"*), or unseen synonyms default to `"unknown"` or can be misclassified.
2. **Bag-of-words similarity ignores context**: TF-IDF only compares shared vocabulary in `title + description` and does not capture deeper plot semantics, cast, or release year.
3. **Recomputes TF-IDF on every query**: `similar_titles()` fits `TfidfVectorizer` on demand each time it is called, which is fast for hundreds of titles but would need precomputed/cached vectors for tens of thousands of titles.

## AI Review Log

