"""End-to-end job skill trend analyzer.

This module provides a beginner-friendly pipeline to:
1) load and inspect jobs data,
2) clean text,
3) filter by role,
4) extract skills with keyword, TF-IDF, and spaCy approaches,
5) summarize trending skills,
6) export results and visualizations.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

try:
    import spacy
except Exception:  # pragma: no cover
    spacy = None

try:
    from wordcloud import WordCloud
except Exception:  # pragma: no cover
    WordCloud = None


DEFAULT_SKILL_LIST = [
    "python",
    "machine learning",
    "deep learning",
    "nlp",
    "sql",
    "aws",
    "docker",
    "tensorflow",
    "pytorch",
]


def normalize_text(text: str) -> str:
    """Normalize text by lowercasing and removing punctuation/special chars."""
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def remove_stopwords(text: str, custom_stopwords: Iterable[str] | None = None) -> str:
    """Remove English stopwords from a whitespace-tokenized string."""
    stops = set(ENGLISH_STOP_WORDS)
    if custom_stopwords:
        stops.update(map(str.lower, custom_stopwords))
    tokens = [token for token in text.split() if token not in stops]
    return " ".join(tokens)


class JobSkillAnalyzer:
    """Complete workflow object for job skill trend analysis."""

    def __init__(self, skill_list: list[str] | None = None) -> None:
        self.skill_list = [s.lower().strip() for s in (skill_list or DEFAULT_SKILL_LIST)]
        self.data: pd.DataFrame | None = None
        self.filtered_data: pd.DataFrame | None = None
        self._spacy_nlp = self._load_spacy_model()

    @staticmethod
    def _load_spacy_model():
        """Load spaCy pipeline if possible."""
        if spacy is None:
            return None
        try:
            return spacy.load("en_core_web_sm")
        except Exception:
            return spacy.blank("en")

    def load_data(self, csv_path: str) -> pd.DataFrame:
        """Load CSV and verify required columns."""
        df = pd.read_csv(csv_path)
        required_cols = {"title", "description"}
        missing_cols = required_cols.difference(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {sorted(missing_cols)}")
        self.data = df
        return df

    def show_basic_info(self, sample_rows: int = 5) -> None:
        """Print shape, dtypes, missing values, and sample rows."""
        if self.data is None:
            raise ValueError("No data loaded. Call load_data first.")

        print("\n=== DATASET INFO ===")
        print(f"Rows: {len(self.data):,} | Columns: {len(self.data.columns)}")
        print("\nColumns and dtypes:")
        print(self.data.dtypes)
        print("\nMissing values per column:")
        print(self.data.isna().sum())
        print("\nSample rows:")
        print(self.data.head(sample_rows))

    def clean_data(self) -> pd.DataFrame:
        """Handle missing values and generate cleaned text columns."""
        if self.data is None:
            raise ValueError("No data loaded. Call load_data first.")

        df = self.data.copy()
        df["title"] = df["title"].fillna("").astype(str)
        df["description"] = df["description"].fillna("").astype(str)

        for optional_col in ["company", "location"]:
            if optional_col in df.columns:
                df[optional_col] = df[optional_col].fillna("unknown").astype(str)

        df["raw_text"] = (df["title"] + " " + df["description"]).str.strip()
        df["clean_text"] = df["raw_text"].map(normalize_text)
        df["clean_text_no_stopwords"] = df["clean_text"].map(remove_stopwords)

        self.data = df
        return df

    def filter_by_role(self, role_keyword: str) -> pd.DataFrame:
        """Filter jobs by role keyword in title or description."""
        if self.data is None:
            raise ValueError("No data loaded. Call load_data first.")

        role_keyword = role_keyword.strip().lower()
        if not role_keyword:
            raise ValueError("Role keyword cannot be empty.")

        mask = (
            self.data["title"].str.lower().str.contains(role_keyword, regex=False, na=False)
            | self.data["description"].str.lower().str.contains(role_keyword, regex=False, na=False)
        )
        filtered = self.data.loc[mask].copy()
        self.filtered_data = filtered
        return filtered

    def extract_keyword_skills(self, texts: pd.Series | None = None) -> Counter:
        """Count occurrences of predefined skills in text."""
        text_series = self._resolve_text_series(texts)
        skill_counter: Counter = Counter()

        for text in text_series:
            for skill in self.skill_list:
                # Count all matches, not just presence.
                count = len(re.findall(rf"\b{re.escape(skill)}\b", text))
                if count:
                    skill_counter[skill] += count
        return skill_counter

    def extract_tfidf_terms(
        self,
        texts: pd.Series | None = None,
        top_k: int = 20,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> pd.DataFrame:
        """Extract top TF-IDF terms from texts.

        Adapts `min_df` for small corpora to avoid empty vocabulary errors.
        """
        text_series = self._resolve_text_series(texts)
        if text_series.empty:
            return pd.DataFrame(columns=["term", "tfidf_score"])

        docs = text_series.tolist()
        min_df = 1 if len(docs) < 5 else 2

        try:
            vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=0.95)
            tfidf_matrix = vectorizer.fit_transform(docs)
        except ValueError:
            return pd.DataFrame(columns=["term", "tfidf_score"])

        average_scores = tfidf_matrix.mean(axis=0).A1
        terms = vectorizer.get_feature_names_out()

        result = pd.DataFrame({"term": terms, "tfidf_score": average_scores})
        return result.sort_values("tfidf_score", ascending=False).head(top_k).reset_index(drop=True)

    def extract_spacy_keywords(self, texts: pd.Series | None = None, top_k: int = 30) -> Counter:
        """Extract candidate technical terms via spaCy tokens/entities."""
        text_series = self._resolve_text_series(texts)
        keyword_counter: Counter = Counter()

        if self._spacy_nlp is None or text_series.empty:
            return keyword_counter

        allowed_pos = {"NOUN", "PROPN"}
        for doc in self._spacy_nlp.pipe(text_series.tolist(), batch_size=64):
            for token in doc:
                if token.is_stop or token.is_punct or token.is_space:
                    continue
                if token.like_num or len(token.text) < 2:
                    continue
                token_text = token.lemma_.lower() if token.lemma_ else token.text.lower()
                if token.pos_ in allowed_pos or not token.pos_:
                    keyword_counter[token_text] += 1

            for ent in doc.ents:
                if ent.label_ in {"ORG", "PRODUCT", "LANGUAGE"}:
                    keyword_counter[ent.text.lower()] += 1

        return Counter(dict(keyword_counter.most_common(top_k)))

    def combine_skill_signals(
        self,
        keyword_counts: Counter,
        tfidf_terms: pd.DataFrame,
        spacy_counts: Counter,
    ) -> pd.DataFrame:
        """Combine keyword, TF-IDF, and spaCy scores into one ranking."""
        rows: list[dict] = []

        for skill, count in keyword_counts.items():
            rows.append({"skill": skill, "method": "keyword", "score": float(count)})

        for _, row in tfidf_terms.iterrows():
            rows.append({"skill": row["term"], "method": "tfidf", "score": float(row["tfidf_score"])})

        for skill, count in spacy_counts.items():
            rows.append({"skill": skill, "method": "spacy", "score": float(count)})

        out = pd.DataFrame(rows)
        if out.empty:
            return pd.DataFrame(columns=["skill", "combined_score"])

        summary = out.groupby("skill", as_index=False)["score"].sum()
        summary = summary.rename(columns={"score": "combined_score"})
        return summary.sort_values("combined_score", ascending=False).reset_index(drop=True)

    def frequency_analysis(self, keyword_counts: Counter, top_n: int = 20) -> pd.DataFrame:
        """Top-N frequencies from keyword-based extraction."""
        if not keyword_counts:
            return pd.DataFrame(columns=["skill", "count"])
        freq_df = pd.DataFrame(keyword_counts.items(), columns=["skill", "count"])
        return freq_df.sort_values("count", ascending=False).head(top_n).reset_index(drop=True)

    def compare_roles(self, role_a: str, role_b: str, top_n: int = 15) -> pd.DataFrame:
        """Compare top keyword skill frequencies for two roles."""
        if self.data is None:
            raise ValueError("No data loaded. Call load_data first.")

        role_tables = []
        for role in [role_a, role_b]:
            filtered = self.filter_by_role(role)
            counts = self.extract_keyword_skills(filtered["clean_text"])
            role_df = self.frequency_analysis(counts, top_n=top_n)
            role_df["role"] = role
            role_tables.append(role_df)

        return pd.concat(role_tables, ignore_index=True)

    def plot_top_skills(self, freq_df: pd.DataFrame, title: str, output_path: str | None = None) -> None:
        """Generate a bar chart for top skill counts."""
        if freq_df.empty:
            print("No frequency data to plot.")
            return

        try:
            import matplotlib.pyplot as plt
        except Exception:
            print("matplotlib is not installed; skipping bar chart generation.")
            return

        plt.figure(figsize=(10, 6))
        plt.bar(freq_df["skill"], freq_df["count"], color="steelblue")
        plt.title(title)
        plt.xlabel("Skill")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150)
        plt.close()

    def generate_wordcloud(self, freq_df: pd.DataFrame, output_path: str | None = None) -> None:
        """Generate an optional word cloud from frequency table."""
        if freq_df.empty:
            return
        if WordCloud is None:
            print("wordcloud package is not installed; skipping word cloud generation.")
            return

        cloud = WordCloud(width=1000, height=500, background_color="white")
        frequencies = dict(zip(freq_df["skill"], freq_df["count"]))
        image = cloud.generate_from_frequencies(frequencies)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            image.to_file(output_path)

    def run_pipeline(
        self,
        csv_path: str,
        role_keyword: str,
        output_csv: str = "outputs/top_skills.csv",
        plot_path: str = "outputs/top_skills.png",
        wordcloud_path: str | None = "outputs/top_skills_wordcloud.png",
        top_n: int = 20,
    ) -> dict[str, pd.DataFrame]:
        """Run complete end-to-end analysis and export outputs."""
        self.load_data(csv_path)
        self.show_basic_info()
        self.clean_data()
        filtered = self.filter_by_role(role_keyword)

        if filtered.empty:
            raise ValueError(f"No records found for role keyword: '{role_keyword}'")

        texts = filtered["clean_text"]
        keyword_counts = self.extract_keyword_skills(texts)
        tfidf_terms = self.extract_tfidf_terms(texts, top_k=top_n)
        spacy_counts = self.extract_spacy_keywords(texts, top_k=top_n)

        freq_df = self.frequency_analysis(keyword_counts, top_n=top_n)
        combined_df = self.combine_skill_signals(keyword_counts, tfidf_terms, spacy_counts).head(top_n)

        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(output_csv, index=False)

        self.plot_top_skills(freq_df, title=f"Top Skills for {role_keyword}", output_path=plot_path)
        if wordcloud_path:
            self.generate_wordcloud(freq_df, output_path=wordcloud_path)

        print("\n=== TOP SKILLS (Keyword Frequency) ===")
        print(freq_df)
        print("\n=== TRENDING TERMS (Combined Signal) ===")
        print(combined_df.head(top_n))
        print(f"\nSaved results to: {output_csv}")
        print(f"Saved chart to: {plot_path}")
        if wordcloud_path:
            print(f"Saved word cloud to: {wordcloud_path}")

        return {
            "filtered_jobs": filtered,
            "keyword_frequency": freq_df,
            "tfidf_terms": tfidf_terms,
            "spacy_terms": pd.DataFrame(spacy_counts.items(), columns=["skill", "count"]),
            "combined_trends": combined_df,
        }

    def _resolve_text_series(self, texts: pd.Series | None = None) -> pd.Series:
        """Resolve text source from argument, filtered data, or full data."""
        if texts is not None:
            return texts.fillna("").astype(str)
        if self.filtered_data is not None and "clean_text" in self.filtered_data.columns:
            return self.filtered_data["clean_text"].fillna("").astype(str)
        if self.data is not None and "clean_text" in self.data.columns:
            return self.data["clean_text"].fillna("").astype(str)
        raise ValueError("No text available. Clean/filter data first or pass texts explicitly.")
