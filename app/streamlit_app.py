r"""Streamlit demo for the MovieLens-100K hybrid recommender.

Run from the repository root:
    .venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

Optional movie metadata:
    data/raw/ml-100k/u.item

The demo uses the repository's configured training split and the original
CompleteThesisRecommender. Offline evaluation results shown here come from
separate experiments and should not be attributed to this demo session.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASET_CONFIGS
from src.data_loader import load_thesis_data
from src.recommender import CompleteThesisRecommender
from src.movie_data_bootstrap import ensure_movielens_100k

MOVIE_METADATA_PATH = PROJECT_ROOT / "data" / "raw" / "ml-100k" / "u.item"
WARM_RATING_RESULTS_PATH = (
    PROJECT_ROOT / "results" / "casm_comparison" / "rating_all_warm_summary.csv"
)

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


@st.cache_resource(show_spinner="Training the MovieLens-100K recommender (first run only)...")
def train_model():
    """Train the existing recommender once per Streamlit server session."""
    ensure_movielens_100k()
    config = DATASET_CONFIGS["100K"].copy()
    train_df, _test_df, dataset_info = load_thesis_data(config)
    recommender = CompleteThesisRecommender(config)
    recommender.fit(train_df)
    return recommender, dataset_info


@st.cache_data(show_spinner=False)
def load_movie_metadata(path: str, modified_ns: int):
    """Read MovieLens-100K's u.item, indexed by the original movie IDs.

    modified_ns is included in the cache key so replacing u.item refreshes it.
    Movie IDs in the ratings and u.item must refer to the same 100K dataset.
    """
    del modified_ns
    columns = [
        "movieId", "title", "release_date", "video_release_date", "imdb_url",
        *GENRES,
    ]
    try:
        raw = pd.read_csv(
            path,
            sep="|",
            header=None,
            names=columns,
            encoding="latin-1",
        )
        raw["movieId"] = pd.to_numeric(raw["movieId"], errors="coerce")
        raw = raw.dropna(subset=["movieId", "title"])
        raw = raw.drop_duplicates(subset=["movieId"], keep="first")

        movies = {}
        for _index, row in raw.iterrows():
            movie_id = int(row["movieId"])
            genres = [
                genre
                for genre in GENRES
                if pd.notna(row[genre]) and int(row[genre]) == 1
            ]
            url = row["imdb_url"]
            url = str(url).strip() if pd.notna(url) else ""
            if not url.startswith(("http://", "https://")):
                url = ""
            movies[movie_id] = {
                "title": str(row["title"]),
                "genres": ", ".join(genres) if genres else "Not specified",
                "imdb_url": url,
            }
        return movies, None
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return {}, str(exc)


@st.cache_data(show_spinner=False)
def load_research_results(path: str, modified_ns: int):
    """Load stored offline metrics; this does not evaluate the demo model."""
    del modified_ns
    return pd.read_csv(path)


def show_recommendation_cards(recommendations, metadata):
    """Show a two-column card layout with genuine model predictions."""
    for offset in range(0, len(recommendations), 2):
        columns = st.columns(2, gap="medium")
        for column, recommendation in zip(columns, recommendations[offset:offset + 2]):
            movie_id = recommendation["movie_id"]
            movie = metadata.get(movie_id, {})
            title = movie.get("title", f"Movie #{movie_id}")
            genres = movie.get("genres", "Genres unavailable")

            with column:
                with st.container(border=True):
                    st.markdown(f"**{recommendation['rank']}. {title}**")
                    st.caption(f"Movie ID: {movie_id}")
                    st.write(f"**Genres:** {genres}")
                    st.metric(
                        "Predicted rating (hybrid model)",
                        f"{recommendation['predicted_rating']:.2f} / 5",
                    )
                    imdb_url = movie.get("imdb_url", "")
                    if imdb_url:
                        st.link_button("View on IMDb", imdb_url)


def main():
    st.set_page_config(page_title="Movie Recommender System", page_icon="🎬", layout="wide")

    st.title("🎬 Movie Recommender System")
    st.write(
        "An MSc thesis-inspired movie recommendation demo combining "
        "confidence-aware collaborative filtering (CASM), matrix factorization "
        "and hybrid rating prediction."
    )

    try:
        model, dataset_info = train_model()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Unable to load/train the demo model: {exc}")
        st.info(
            "Prepare the MovieLens-100K ratings at "
            "`data/processed/ratings_100k.csv` before starting the app. "
            "Run the project from the repository root."
        )
        st.stop()

    st.subheader("Dataset overview")
    stats = st.columns(4)
    stats[0].metric("Ratings", f"{dataset_info['total_ratings']:,}")
    stats[1].metric("Users", f"{dataset_info['total_users']:,}")
    stats[2].metric("Movies", f"{dataset_info['total_items']:,}")
    stats[3].metric("Sparsity", f"{dataset_info['sparsity'] * 100:.2f}%")

    # MovieLens-100K's u.item is optional, but the ratings must use its original IDs.
    metadata = {}
    if MOVIE_METADATA_PATH.is_file():
        metadata, metadata_error = load_movie_metadata(
            str(MOVIE_METADATA_PATH), MOVIE_METADATA_PATH.stat().st_mtime_ns
        )
        if metadata_error:
            st.warning(f"Movie metadata could not be loaded: {metadata_error}")
    else:
        st.info(
            "To display movie titles, genres and IMDb links, place the official "
            "MovieLens-100K `u.item` file at `data/raw/ml-100k/u.item`. "
            "Recommendations work without it, but will show IDs instead."
        )

    st.divider()
    st.subheader("Find your next movie")

    trained_user_ids = sorted(int(user) for user in model.user_ratings.keys())
    if not trained_user_ids:
        st.warning("There are no users in the training data.")
        st.stop()

    input_column, options_column = st.columns([1, 1], gap="large")
    with input_column:
        preferred_index = trained_user_ids.index(1) if 1 in trained_user_ids else 0
        user_id = st.selectbox(
            "Choose a user from the training data",
            options=trained_user_ids,
            index=preferred_index,
            format_func=lambda value: f"User {value}",
        )
        n_items = st.slider("Number of recommendations", min_value=5, max_value=20, value=10, step=5)

    user_id = int(user_id)
    seen_items = set(model.user_ratings[user_id])
    unseen_items = sorted(int(item_id) for item_id in model.item_ratings if item_id not in seen_items)

    with options_column:
        st.metric("Movies rated by this user (training)", len(seen_items))
        st.metric("Unseen movies in training catalog", len(unseen_items))
        full_catalog = st.checkbox(
            "Score the entire training catalog (slower)",
            value=False,
            help=(
                "Off: recommendations rank a reproducible sample of up to 300 "
                "unseen training-catalog movies. On: all unseen training-catalog "
                "movies are ranked. Neither option uses test labels to choose candidates."
            ),
        )

    if st.button(
        "Generate recommendations",
        type="primary",
        width='stretch',
        disabled=(len(unseen_items) == 0),
    ):
        with st.spinner("Scoring candidate movies..."):
            chosen = model.recommend_items(
                user_id=user_id,
                n_items=int(n_items),
                candidate_sample_size=300,
                candidate_items=unseen_items if full_catalog else None,
            )
            recommendations = [
                {
                    "rank": rank,
                    "movie_id": int(movie_id),
                    "predicted_rating": float(model.predict_rating(user_id, int(movie_id))),
                }
                for rank, movie_id in enumerate(chosen, start=1)
            ]
            st.session_state["recommendation_result"] = {
                "settings": (user_id, int(n_items), bool(full_catalog)),
                "recommendations": recommendations,
            }

    saved = st.session_state.get("recommendation_result")
    if saved and saved["settings"] == (user_id, int(n_items), bool(full_catalog)):
        recommendations = saved["recommendations"]
        if not recommendations:
            st.warning("No unseen movies are available for this user.")
        else:
            st.subheader(f"Top {len(recommendations)} recommendations for User {user_id}")
            if full_catalog:
                st.caption("Ranked over every unseen movie in the training catalog.")
            else:
                st.caption(
                    "Ranked over a fixed-seed sample of up to 300 unseen "
                    "training-catalog movies; these are not necessarily the "
                    "top movies across the entire catalog."
                )
            st.caption(
                "Predicted rating is the model's estimated score on a 0.5–5 scale, "
                "not a probability or a rating given by the user."
            )
            show_recommendation_cards(recommendations, metadata)

    st.divider()
    with st.expander("Research results (separate offline validation experiments)"):
        st.write(
            "The following metrics were measured in earlier controlled "
            "Train/Validation experiments. This interactive demo uses its own "
            f"configured `{dataset_info.get('split_strategy', 'random')}` training split "
            "and the repository's original hybrid scoring rule. "
            "**Do not interpret these offline numbers as live demo performance.**"
        )
        if WARM_RATING_RESULTS_PATH.is_file():
            results = load_research_results(
                str(WARM_RATING_RESULTS_PATH),
                WARM_RATING_RESULTS_PATH.stat().st_mtime_ns,
            )
            columns = [
                column for column in
                ["model", "warm_rmse", "warm_mae", "warm_interactions", "warm_users"]
                if column in results.columns
            ]
            st.dataframe(results[columns].round(4), hide_index=True, width='stretch')
        else:
            st.info("Saved offline validation metrics are not available in this checkout.")
        st.caption(
            "On the reported validation experiments, full CASM reduced warm rating "
            "prediction error relative to Pearson, but did not show a consistent "
            "Top-10 ranking advantage. These exploratory results are not an "
            "independent confirmation of superiority."
        )

    with st.expander("How the system works and its limitations"):
        st.markdown(
            """
            **Components:** Baseline rating biases, user-based CASM collaborative
            filtering, SGD matrix factorization and weighted hybrid prediction.

            **Cold start:** The recommendation UI allows only users observed in
            training; unseen-user prediction remains limited.

            **Incremental updates:** The repository supports approximate online
            MF updates and CASM cache invalidation; the complete ISSSU algorithm
            and a measured speedup over retraining are not implemented.

            **Evaluation:** Rating prediction (RMSE/MAE) and ranking
            (NDCG@K/MRR@K) are separate objectives.
            """
        )

    st.caption("MovieLens-100K demo · Research prototype · Not a production recommendation service")


if __name__ == "__main__":
    main()
