from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score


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
    stats["ambiguous_rows_removed"] = int((df["Score"] == 3).sum())
    stats["clean_rows"] = len(work)
    return work, stats


def clean_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", str(value))
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame, max_rows: int = 50_000):
    """Train a lightweight, reproducible TF-IDF/logistic-regression baseline."""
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


def render_overview(df: pd.DataFrame, stats: dict[str, int]) -> None:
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


def render_predict(df: pd.DataFrame) -> None:
    st.subheader("TF–IDF sentiment model")
    st.caption("This is an interpretable baseline trained on the loaded data. It is intended for exploration, not as a production moderation system.")
    max_rows = st.slider("Maximum training rows", 5_000, min(50_000, max(5_000, len(df))), min(25_000, max(5_000, len(df))), step=5_000)
    if st.button("Train / refresh model", type="primary"):
        st.session_state["train_model"] = True
    if not st.session_state.get("train_model"):
        st.info("Click the button to train the cached model.")
        return
    try:
        with st.spinner("Training TF–IDF model…"):
            vectorizer, model, model_df = train_model(df, max_rows)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.success(f"Model trained on {len(model_df):,} unique-text reviews with balanced logistic regression.")
    text = st.text_area("Paste a review", "The product arrived quickly and tastes great.", height=130)
    if st.button("Predict sentiment"):
        x = vectorizer.transform([clean_text(text)])
        probabilities = model.predict_proba(x)[0]
        positive_idx = list(model.classes_).index("Positive")
        positive_probability = probabilities[positive_idx]
        label = "Positive" if positive_probability >= 0.5 else "Negative"
        st.metric("Prediction", label, f"{positive_probability:.1%} positive probability")

    coefs = model.coef_[0]
    terms = np.array(vectorizer.get_feature_names_out())
    top_negative = pd.DataFrame({"Term": terms[np.argsort(coefs)[:15]], "Weight": np.sort(coefs)[:15]})
    top_positive = pd.DataFrame({"Term": terms[np.argsort(coefs)[-15:][::-1]], "Weight": np.sort(coefs)[-15:][::-1]})
    left, right = st.columns(2)
    with left:
        st.markdown("**Terms associated with negative sentiment**")
        st.dataframe(top_negative, hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Terms associated with positive sentiment**")
        st.dataframe(top_positive, hide_index=True, use_container_width=True)


def main() -> None:
    inject_css()
    st.title("🍽️ Review sentiment and helpfulness analysis")
    st.markdown("Explore review quality, sentiment balance, helpfulness voting, and an interpretable text-classification baseline.")

    with st.sidebar:
        st.header("Data source")
        uploaded = st.file_uploader("Upload Reviews.csv", type=["csv"])
        local_path = st.text_input("Or local CSV path", str(DEFAULT_DATA_PATH))
        st.caption("Expected source: Kaggle's Amazon Fine Food Reviews dataset. The repository includes a tiny real sample for smoke testing; use the full CSV for meaningful analysis.")

    try:
        if uploaded is not None:
            raw = read_reviews(uploaded.getvalue(), uploaded.name)
            source_label = uploaded.name
        elif Path(local_path).exists():
            raw = read_reviews(local_path, str(local_path))
            source_label = local_path
        else:
            sample_path = Path("data/sample_reviews.csv")
            if sample_path.exists():
                raw = read_reviews(str(sample_path), str(sample_path))
                source_label = "data/sample_reviews.csv"
            else:
                st.warning("No data file found. Upload Reviews.csv in the sidebar or place it at data/Reviews.csv.")
                st.stop()
        clean, stats = clean_reviews(raw)
    except Exception as exc:
        st.error(f"Could not load the review data: {exc}")
        st.stop()

    st.sidebar.success(f"Loaded {len(raw):,} raw rows from {source_label}")
    tab_overview, tab_sentiment, tab_help, tab_explore, tab_predict = st.tabs(["Overview", "Sentiment", "Helpfulness", "Explore", "Predict"])
    with tab_overview:
        render_overview(clean, stats)
    with tab_sentiment:
        render_sentiment(clean)
    with tab_help:
        render_helpfulness(clean)
    with tab_explore:
        render_explorer(clean)
    with tab_predict:
        render_predict(clean)

    st.divider()
    st.caption("Method note: 1–2 stars are labeled negative, 4–5 stars positive, and 3 stars are excluded as ambiguous. Duplicate texts are retained for descriptive charts but removed inside the model-training function to reduce leakage.")


if __name__ == "__main__":
    main()
