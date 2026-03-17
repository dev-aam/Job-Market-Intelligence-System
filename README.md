# Job Market Intelligence System - Trending Skills Analyzer

An end-to-end Python project for analyzing job postings and extracting trending technical skills for a role (for example, **AI Engineer** or **Data Scientist**).

## What this project does

- Loads a jobs CSV dataset with required columns:
  - `title`
  - `description`
- Cleans text data:
  - lowercase conversion
  - punctuation/special character removal
  - stopword removal
  - missing value handling
- Filters jobs by a target role keyword.
- Extracts skills/terms with 3 approaches:
  1. **Keyword matching** from a predefined technical skill list
  2. **TF-IDF** top terms (1-gram and 2-gram)
  3. **spaCy-based** token/entity keyword extraction
- Computes frequency + combined trend scores.
- Exports results to CSV.
- Generates visualizations:
  - top-skills bar chart
  - optional word cloud
- Includes an optional Streamlit app for interactive analysis.

## Suggested dataset

Use a Kaggle jobs dataset such as:
- **Adzuna Global Job Listings** (or a similar job-description dataset)

After downloading, place your CSV somewhere local, e.g.:

```bash
/data/adzuna_jobs.csv
```

## Installation

### On Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### On macOS/Linux:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> If `en_core_web_sm` is not installed, the project falls back to a blank English spaCy pipeline.

## Run from CLI

```bash
python main.py \
  --csv_path /path/to/jobs.csv \
  --role "AI Engineer" \
  --top_n 20
```

Optional output overrides:

```bash
python main.py \
  --csv_path /path/to/jobs.csv \
  --role "Data Scientist" \
  --output_csv outputs/data_scientist_skills.csv \
  --plot_path outputs/data_scientist_skills.png \
  --wordcloud_path outputs/data_scientist_wordcloud.png
```

## Run Streamlit app (Bonus)

```bash
streamlit run streamlit_app.py
```

Upload your CSV, set role keyword, and view trending skills interactively.

## Output files

The pipeline generates:
- `outputs/top_skills.csv` (combined trend scores)
- `outputs/top_skills.png` (bar chart from keyword counts)
- `outputs/top_skills_wordcloud.png` (optional)

## Project structure

```text
.
├── main.py
├── streamlit_app.py
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    └── job_skill_analyzer.py
```

## Notes

- Keyword list is customizable by passing `skill_list` to `JobSkillAnalyzer`.
- TF-IDF logic is made robust for small filtered datasets.
- Role filtering is literal (regex disabled), avoiding accidental regex issues.
- Word cloud generation is skipped gracefully if `wordcloud` is unavailable.
