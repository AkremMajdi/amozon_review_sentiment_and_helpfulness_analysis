from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from text_utils import clean_text


APP_TITLE = "Amazon Fine Food Reviews | Sentiment & Helpfulness"
REQUIRED_COLUMNS = {
    "Id",
    "ProductId",
    "UserId",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator",
    "Score",
    "Time",
    "Summary",
    "Text",
}
DEFAULT_DATA_PATH = Path("data/Reviews.csv")
SAMPLE_PATH = Path("data/sample_reviews.csv")
MODEL_PATH = Path("models/sentiment_model.joblib")
STATS_PATH = Path("models/full_data_stats.json")

st.set_page_config(page_title=APP_TITLE, page_icon="🍽️", layout="wide")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem;}
        div[data-testid="stMetric"] {background: #f7f8fa; border: 1px solid #e6e8eb;
          padding: 0.8rem; border-radius: 0.6rem;}
        .small-note {color: #6b7280; font-size: 0.86rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def validate_columns(columns: Iterable[str]) -> None:
    missing = REQUIRED_COLUMNS.difference(columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))


@st.cache_data(show_spinner=False)
def read_reviews(source: str | bytes, source_name: str) -> pd.DataFrame:
    """Read a CSV from a path or uploaded bytes and validate its schema."""
    if isinstance(source, bytes):
        df = pd.read_csv(io.BytesIO(source), low_memory=False)
    else:
        df = pd.read_csv(source, low_memory=False)
    validate_columns(df.columns)
    return df


@st.cache_data(show_spinner=False)
def clean_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the notebook's cleaning rules and add dashboard features."""
    work = df.copy()
    stats = {"raw_rows": len(work)}
    work["Date"] = pd.to_datetime(work["Time"], unit="s", errors="coerce")
    work["Summary"] = work["Summary"].fillna("").astype(str)
    work["Text"] = work["Text"].fillna("").astype(str)

    invalid = work["HelpfulnessNumerator"] > work["HelpfulnessDenominator"]
    stats["invalid_helpfulness"] = int(invalid.sum())
    work = work.loc[~invalid].copy()

    before = len(work)
    work = work.drop_duplicates(subset=["UserId", "Time", "Text"])
    stats["duplicate_rows_removed"] = before - len(work)

    # counted after de-duplication so the audit table adds up row by row
    stats["ambiguous_rows_removed"] = int((work["Score"] == 3).sum())
    work = work.loc[work["Score"].isin([1, 2, 4, 5])].copy()
    work["Sentiment"] = np.where(work["Score"] >= 4, "Positive", "Negative")
    work["WordCount"] = work["Text"].str.split().str.len()
    work["Year"] = work["Date"].dt.year
    work["HelpfulRatio"] = np.where(
        work["HelpfulnessDenominator"] > 0,
        work["HelpfulnessNumerator"] / work["HelpfulnessDenominator"],
        np.nan,
    )
    work["FullText"] = (work["Summary"] + ". " + work["Text"]).map(clean_text)
    stats["clean_rows"] = len(work)
    return work, stats


@st.cache_resource(show_spinner=False)
def load_artifact() -> dict | None:
    """Load the pre-trained model exported by build_artifacts.py (if present)."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_full_stats() -> dict | None:
    """Cleaning statistics computed on the full dataset by build_artifacts.py."""
    if not STATS_PATH.exists():
        return None
    return json.loads(STATS_PATH.read_text())


@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame, max_rows: int = 50_000):
    """Train a lightweight exploratory TF-IDF/logistic-regression model on the loaded data."""
    model_df = df.drop_duplicates(subset=["Text"]).copy()
    if len(model_df) > max_rows:
        model_df = model_df.sample(max_rows, random_state=42)
    model_df = model_df.dropna(subset=["FullText", "Sentiment"])
    if model_df["Sentiment"].nunique() < 2:
        raise ValueError("The selected data contains only one sentiment class.")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True
    )
    x = vectorizer.fit_transform(model_df["FullText"])
    model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=42)
    model.fit(x, model_df["Sentiment"])
    return vectorizer, model, model_df


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def render_overview(df: pd.DataFrame, stats: dict[str, int], audit_note: str | None = None) -> None:
    st.subheader("Dataset overview")
    st.caption("The cleaning rules follow the original notebook: invalid vote counts and duplicate reviews are removed; 3-star reviews are treated as ambiguous and excluded from binary sentiment analysis.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Reviews analyzed", f"{len(df):,}")
    with c2:
        metric_card("Positive sentiment", f"{(df['Sentiment'].eq('Positive').mean()):.1%}")
    with c3:
        voted = df["HelpfulnessDenominator"].gt(0).mean()
        metric_card("With helpfulness votes", f"{voted:.1%}")
    with c4:
        metric_card("Average score", f"{df['Score'].mean():.2f} / 5")

    left, right = st.columns(2)
    with left:
        counts = df["Score"].value_counts().sort_index().rename_axis("Score").reset_index(name="Reviews")
        fig = px.bar(counts, x="Score", y="Reviews", color="Score", text_auto=".3s", title="Review volume by star score")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        yearly = df.groupby("Year", as_index=False).agg(Reviews=("Id", "count"), AverageScore=("Score", "mean"))
        fig = go.Figure()
        fig.add_bar(x=yearly["Year"], y=yearly["Reviews"], name="Reviews")
        fig.add_scatter(x=yearly["Year"], y=yearly["AverageScore"], name="Average score", yaxis="y2", mode="lines+markers")
        fig.update_layout(title="Review volume and average score by year", yaxis_title="Reviews", yaxis2=dict(title="Average score", overlaying="y", side="right", range=[1, 5.2]))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Cleaning audit"):
        if audit_note:
            st.caption(audit_note)
        audit = pd.DataFrame(
            {"Step": ["Raw rows", "Invalid helpfulness rows removed", "Duplicate rows removed", "3-star rows removed", "Rows in analysis"],
             "Rows": [stats["raw_rows"], stats["invalid_helpfulness"], stats["duplicate_rows_removed"], stats["ambiguous_rows_removed"], stats["clean_rows"]]}
        )
        st.dataframe(audit, hide_index=True, use_container_width=True)


def render_sentiment(df: pd.DataFrame) -> None:
    st.subheader("Sentiment analysis")
    left, right = st.columns(2)
    with left:
        sentiment = df["Sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
        fig = px.pie(sentiment, names="Sentiment", values="Reviews", hole=0.55, color="Sentiment", color_discrete_map={"Positive": "#2ca02c", "Negative": "#d62728"}, title="Binary sentiment balance")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        plot_df = df[df["WordCount"] <= df["WordCount"].quantile(0.99)]
        fig = px.box(plot_df, x="Sentiment", y="WordCount", color="Sentiment", color_discrete_map={"Positive": "#2ca02c", "Negative": "#d62728"}, title="Review length by sentiment (99th percentile clipped)")
        st.plotly_chart(fig, use_container_width=True)

    yearly = df.groupby(["Year", "Sentiment"], as_index=False).size().rename(columns={"size": "Reviews"})
    fig = px.area(yearly, x="Year", y="Reviews", color="Sentiment", title="Sentiment volume over time", color_discrete_map={"Positive": "#2ca02c", "Negative": "#d62728"})
    st.plotly_chart(fig, use_container_width=True)


def render_helpfulness(df: pd.DataFrame) -> None:
    st.subheader("Helpfulness analysis")
    votes = df[df["HelpfulnessDenominator"] > 0].copy()
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Reviews with votes", f"{len(votes):,}")
    with c2:
        metric_card("Median helpful ratio", f"{votes['HelpfulRatio'].median():.1%}" if not votes.empty else "n/a")
    with c3:
        metric_card("Highly helpful (≥80%)", f"{(votes['HelpfulRatio'].ge(.8).mean()):.1%}" if not votes.empty else "n/a")

    if votes.empty:
        st.info("There are no reviews with helpfulness votes in the selected data.")
        return
    left, right = st.columns(2)
    with left:
        fig = px.histogram(votes, x="HelpfulRatio", nbins=20, range_x=[0, 1], title="Distribution of helpfulness ratios")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(votes.sample(min(len(votes), 10_000), random_state=42), x="HelpfulnessDenominator", y="HelpfulRatio", color="Sentiment", hover_data=["Score", "Summary"], opacity=.45, title="Helpfulness ratio vs. vote volume", color_discrete_map={"Positive": "#2ca02c", "Negative": "#d62728"})
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Most helpful reviews by helpful votes**")
    cols = ["Score", "Sentiment", "Summary", "HelpfulnessNumerator", "HelpfulnessDenominator", "HelpfulRatio", "Date"]
    st.dataframe(votes.sort_values(["HelpfulnessNumerator", "HelpfulRatio"], ascending=False)[cols].head(20), hide_index=True, use_container_width=True)


def render_explorer(df: pd.DataFrame) -> None:
    st.subheader("Review explorer")
    c1, c2, c3 = st.columns(3)
    with c1:
        sentiment = st.multiselect("Sentiment", ["Positive", "Negative"], default=["Positive", "Negative"])
    with c2:
        scores = st.multiselect("Star score", [1, 2, 4, 5], default=[1, 2, 4, 5])
    with c3:
        search = st.text_input("Search summary or review text")
    filtered = df[df["Sentiment"].isin(sentiment) & df["Score"].isin(scores)].copy()
    if search.strip():
        mask = filtered["FullText"].str.contains(re.escape(search.strip()), case=False, na=False)
        filtered = filtered[mask]
    st.caption(f"Showing {len(filtered):,} matching reviews")
    display_cols = ["Date", "Score", "Sentiment", "Summary", "Text", "HelpfulnessNumerator", "HelpfulnessDenominator"]
    st.dataframe(filtered.sort_values("Date", ascending=False)[display_cols].head(500), hide_index=True, use_container_width=True)
    st.download_button("Download filtered reviews", filtered.to_csv(index=False).encode("utf-8"), "filtered_reviews.csv", "text/csv")


def top_terms(vectorizer, model, k: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Highest- and lowest-weighted terms (positive weight = positive sentiment)."""
    coefs = model.coef_[0]
    terms = np.asarray(vectorizer.get_feature_names_out())
    order = np.argsort(coefs)
    negative = pd.DataFrame({"Term": terms[order[:k]], "Weight": coefs[order[:k]]})
    positive = pd.DataFrame({"Term": terms[order[-k:][::-1]], "Weight": coefs[order[-k:][::-1]]})
    return negative, positive


def explain_review(vectorizer, model, x, k: int = 5) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Terms in this review that pushed the prediction most towards each class."""
    terms = vectorizer.get_feature_names_out()
    coo = x.tocoo()
    weights = coo.data * model.coef_[0][coo.col]
    pairs = sorted(zip(coo.col, weights), key=lambda p: p[1])
    negative = [(terms[i], float(w)) for i, w in pairs[:k] if w < 0]
    positive = [(terms[i], float(w)) for i, w in pairs[::-1][:k] if w > 0]
    return negative, positive


def render_pretrained_model() -> None:
    artifact = load_artifact()
    if artifact is None:
        st.warning(
            "No pre-trained model found at models/sentiment_model.joblib. "
            "Run `python build_artifacts.py` once on the full dataset, then commit the model file."
        )
        return

    if artifact.get("sklearn_version") != sklearn.__version__:
        st.warning(
            f"The model was trained with scikit-learn {artifact.get('sklearn_version')} "
            f"but this environment has {sklearn.__version__}. Pin the training version in requirements.txt."
        )

    vectorizer, model, threshold = artifact["vectorizer"], artifact["model"], artifact["threshold"]
    metrics = artifact.get("metrics", {})
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Test macro-F1 (2012)", f"{metrics['test_macro_f1']:.3f}", "Held-out 2012 reviews, evaluated once.")
        with c2:
            metric_card("Test accuracy", f"{metrics['test_accuracy']:.1%}")
        with c3:
            metric_card("Negative precision", f"{metrics['test_negative_precision']:.1%}")
        with c4:
            metric_card("Negative recall", f"{metrics['test_negative_recall']:.1%}")
        st.caption(
            f"Trained on {artifact.get('trained_on', 'historical reviews')}. "
            f"Decision threshold P(positive) > {threshold:.2f} was tuned on validation data only."
        )

    text = st.text_area("Paste a review", "The product arrived quickly and tastes great.", height=130)
    if st.button("Predict sentiment", type="primary"):
        if not text.strip():
            st.info("Enter some review text first.")
        else:
            x = vectorizer.transform([clean_text(text)])
            p_pos = float(model.predict_proba(x)[0, 1])
            label = "Positive" if p_pos > threshold else "Negative"
            st.metric("Prediction", label, f"{p_pos:.1%} positive probability")
            neg, pos = explain_review(vectorizer, model, x)
            left, right = st.columns(2)
            with left:
                st.markdown("**Pushing towards negative**")
                st.write(", ".join(f"`{t}`" for t, _ in neg) or "—")
            with right:
                st.markdown("**Pushing towards positive**")
                st.write(", ".join(f"`{t}`" for t, _ in pos) or "—")

    negative, positive = top_terms(vectorizer, model)
    left, right = st.columns(2)
    with left:
        st.markdown("**Terms associated with negative sentiment**")
        st.dataframe(negative, hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Terms associated with positive sentiment**")
        st.dataframe(positive, hide_index=True, use_container_width=True)


def render_exploratory_training(df: pd.DataFrame) -> None:
    """Optional: train a throw-away model on whatever data is currently loaded."""
    with st.expander("Advanced: train an exploratory model on the loaded data"):
        st.caption("Trains on the data currently loaded in the sidebar (random split, no threshold tuning). Use the pre-trained model above for the reported results.")
        if len(df) < 10_000:
            st.info("Too few reviews are loaded for exploratory training. Upload the full Reviews.csv in the sidebar to enable it.")
            return
        upper = (min(50_000, len(df)) // 5_000) * 5_000
        max_rows = st.slider("Maximum training rows", 5_000, upper, min(25_000, upper), step=5_000)
        if st.button("Train exploratory model"):
            st.session_state["train_model"] = True
        if not st.session_state.get("train_model"):
            return
        try:
            with st.spinner("Training TF–IDF model…"):
                vectorizer, model, model_df = train_model(df, max_rows)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.success(f"Trained on {len(model_df):,} unique-text reviews.")
        text = st.text_area("Review to score with the exploratory model", "Stale and overpriced.", height=90, key="explore_text")
        if st.button("Predict with exploratory model"):
            x = vectorizer.transform([clean_text(text)])
            positive_idx = list(model.classes_).index("Positive")
            p_pos = model.predict_proba(x)[0][positive_idx]
            st.metric("Prediction", "Positive" if p_pos >= 0.5 else "Negative", f"{p_pos:.1%} positive probability")


def render_predict(df: pd.DataFrame) -> None:
    st.subheader("TF–IDF sentiment model")
    st.caption("An interpretable baseline: TF–IDF word and bigram features with balanced logistic regression. It is intended for exploration, not as a production moderation system.")
    render_pretrained_model()
    render_exploratory_training(df)


def main() -> None:
    inject_css()
    st.title("🍽️ Review sentiment and helpfulness analysis")
    st.markdown("Explore review quality, sentiment balance, helpfulness voting, and an interpretable text-classification baseline.")

    with st.sidebar:
        st.header("Data source")
        uploaded = st.file_uploader("Upload Reviews.csv", type=["csv"])
        local_path = st.text_input("Or local CSV path", str(DEFAULT_DATA_PATH))
        st.caption("Expected source: Kaggle's Amazon Fine Food Reviews dataset. Without a full CSV, the app shows a year-proportional sample of the cleaned reviews; the sentiment model is pre-trained on the full data.")

    using_sample = False
    try:
        if uploaded is not None:
            raw = read_reviews(uploaded.getvalue(), uploaded.name)
            source_label = uploaded.name
        elif Path(local_path).exists():
            raw = read_reviews(local_path, str(local_path))
            source_label = local_path
        else:
            if SAMPLE_PATH.exists():
                raw = read_reviews(str(SAMPLE_PATH), str(SAMPLE_PATH))
                source_label = str(SAMPLE_PATH)
                using_sample = True
            else:
                st.warning("No data file found. Upload Reviews.csv in the sidebar or place it at data/Reviews.csv.")
                st.stop()
        clean, stats = clean_reviews(raw)
    except Exception as exc:
        st.error(f"Could not load the review data: {exc}")
        st.stop()

    st.sidebar.success(f"Loaded {len(raw):,} raw rows from {source_label}")

    audit_stats, audit_note = stats, None
    if using_sample:
        full_stats = load_full_stats()
        st.info(
            f"Dashboard charts are based on a {len(raw):,}-review sample, drawn proportionally by year from the cleaned data. "
            "Upload the full Reviews.csv in the sidebar to analyze everything."
        )
        if full_stats:
            audit_stats = full_stats
            audit_note = "Cleaning statistics below come from the full dataset, not the sample."

    tab_overview, tab_sentiment, tab_help, tab_explore, tab_predict = st.tabs(["Overview", "Sentiment", "Helpfulness", "Explore", "Predict"])
    with tab_overview:
        render_overview(clean, audit_stats, audit_note)
    with tab_sentiment:
        render_sentiment(clean)
    with tab_help:
        render_helpfulness(clean)
    with tab_explore:
        render_explorer(clean)
    with tab_predict:
        render_predict(clean)

    st.divider()
    st.caption("Method note: 1–2 stars are labeled negative, 4–5 stars positive, and 3 stars are excluded as ambiguous. Duplicate texts are removed before training, and the model is evaluated on a time-based hold-out (trained up to 2010, tuned on 2011, tested on 2012).")


if __name__ == "__main__":
    main()
