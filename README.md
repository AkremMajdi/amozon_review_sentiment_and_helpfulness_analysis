# Review sentiment and helpfulness dashboard

A polished Streamlit dashboard for the **Amazon Fine Food Reviews** dataset. It turns the exploratory notebook into an interactive app with cached loading and cleaning, Plotly charts, filtering, CSV export, and an optional TF–IDF + balanced logistic-regression sentiment baseline.

## What is included

- `app.py` — the deployable Streamlit application.
- `requirements.txt` — runtime dependencies.
- `.streamlit/config.toml` — default theme and server settings.
- `data/sample_reviews.csv` — a tiny real-data fixture copied from the notebook's first five rows, useful for a smoke test only.
- `Reviews.ipynb` — the original exploratory notebook, if you choose to keep it alongside the app.

## Data

The app expects the `Reviews.csv` file from the [Amazon Fine Food Reviews dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews). The full file is intentionally **not** committed to GitHub because it is large and the repository should remain lightweight.

You can provide data in either of these ways:

1. Download `Reviews.csv` from Kaggle and place it at `data/Reviews.csv`; or
2. Start the app and upload `Reviews.csv` through the sidebar.

If neither is available, the app loads `data/sample_reviews.csv` so the interface can still be tested. The five-row sample is not statistically meaningful.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown by Streamlit. For a full analysis, use the full Kaggle CSV rather than the bundled sample.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload this project.
2. In Streamlit Community Cloud, choose **Deploy an app**.
3. Select the repository, branch, and `app.py` as the main file.
4. Deploy.
5. Upload `Reviews.csv` in the app sidebar, or add it to the deployed environment through a suitable private storage workflow. Do not commit credentials or large raw data files unless you explicitly want a large repository.

Streamlit Community Cloud installs the packages from `requirements.txt` automatically.

## Dashboard guide

- **Overview**: row counts, sentiment balance, score distribution, and review volume/average score over time.
- **Sentiment**: positive/negative balance, review length, and sentiment volume over time.
- **Helpfulness**: vote coverage, helpfulness-ratio distribution, vote-volume relationship, and the most helpful reviews.
- **Explore**: filter by sentiment, score, and text; inspect up to 500 matching rows and download the filtered result.
- **Predict**: train a cached TF–IDF bigram model on a configurable sample of the loaded data and score a pasted review.

## Methodology

The original notebook's rules are preserved but made explicit in the interface:

- Convert Unix timestamps to dates.
- Replace missing summaries with an empty string.
- Remove rows where helpful votes exceed total votes.
- Remove duplicate reviews using `UserId`, `Time`, and `Text`.
- Exclude 3-star reviews as ambiguous.
- Label 1–2 stars as **Negative** and 4–5 stars as **Positive**.
- Keep duplicate texts for descriptive analysis, but remove duplicate texts within the model-training function to reduce text leakage.

The model is an interpretable baseline, not a production-grade moderation or safety classifier. It uses TF–IDF features and balanced logistic regression; use a proper time-based holdout and domain-specific evaluation before relying on it operationally.

## Optional Git commands

```bash
git init
git add app.py requirements.txt README.md .gitignore .streamlit data/sample_reviews.csv
git commit -m "Turn review analysis notebook into Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
