import os
import pickle
import random

import pandas as pd
import requests
import streamlit as st

# --------------------------------------------------------------------------
# Page config & styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

PLACEHOLDER_POSTER = "https://placehold.co/500x750?text=No+Poster&font=roboto"

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 2rem; }
    .movie-card {
        background: rgba(255,255,255,0.03);
        border-radius: 14px;
        padding: 10px 10px 16px 10px;
        text-align: center;
        transition: transform 0.15s ease;
    }
    .movie-card:hover { transform: translateY(-4px); }
    .movie-card img {
        border-radius: 10px;
        width: 100%;
    }
    .movie-title {
        font-weight: 600;
        font-size: 0.95rem;
        margin-top: 8px;
        line-height: 1.25rem;
        min-height: 2.5rem;
    }
    .movie-rating {
        font-size: 0.85rem;
        opacity: 0.8;
        margin-top: 2px;
    }
    .genre-badge {
        display: inline-block;
        background: rgba(255,90,95,0.15);
        color: #ff5a5f;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.7rem;
        margin: 2px 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# TMDB API key
# --------------------------------------------------------------------------
def get_api_key() -> str:
    """Read the TMDB API key from st.secrets, then env var, then fail loudly.

    Never hardcode the key in source control. Add it to
    .streamlit/secrets.toml locally (see .streamlit/secrets.toml.example)
    or as an environment variable / Streamlit Cloud secret in production.
    """
    if "TMDB_API_KEY" in st.secrets:
        return st.secrets["TMDB_API_KEY"]
    if os.environ.get("TMDB_API_KEY"):
        return os.environ["TMDB_API_KEY"]
    st.error(
        "No TMDB API key found. Add one to `.streamlit/secrets.toml` as "
        "`TMDB_API_KEY = \"your_key_here\"` (get a free key at "
        "https://www.themoviedb.org/settings/api), or set the TMDB_API_KEY "
        "environment variable."
    )
    st.stop()


API_KEY = get_api_key()


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_resource
def load_data():
    model_dir = "model"
    movie_list_path = os.path.join(model_dir, "movie_list.pkl")
    similarity_path = os.path.join(model_dir, "similarity.pkl")

    if not (os.path.exists(movie_list_path) and os.path.exists(similarity_path)):
        st.error(
            "Model files not found in `model/`. Run `python train_model.py` "
            "first to generate `movie_list.pkl` and `similarity.pkl` from the "
            "TMDB dataset (see README for setup steps)."
        )
        st.stop()

    with open(movie_list_path, "rb") as f:
        movies = pickle.load(f)
    with open(similarity_path, "rb") as f:
        similarity = pickle.load(f)
    return movies, similarity


movies, similarity = load_data()


# --------------------------------------------------------------------------
# TMDB API helpers
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def fetch_movie_details(movie_id: int) -> dict:
    """Fetch poster, rating, genres, and overview for a movie. Fails soft."""
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    params = {"api_key": API_KEY, "language": "en-US"}
    try:
        response = requests.get(url, params=params, timeout=6)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return {
            "poster": PLACEHOLDER_POSTER,
            "rating": None,
            "genres": [],
            "overview": "Details unavailable right now.",
        }

    poster_path = data.get("poster_path")
    poster = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else PLACEHOLDER_POSTER

    return {
        "poster": poster,
        "rating": data.get("vote_average"),
        "genres": [g["name"] for g in data.get("genres", [])][:3],
        "overview": data.get("overview") or "No overview available.",
    }


def recommend(movie: str, n: int = 5):
    matches = movies[movies["title"] == movie]
    if matches.empty:
        return []

    index = matches.index[0]
    distances = sorted(
        list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1]
    )

    results = []
    for i, score in distances[1 : n + 1]:
        row = movies.iloc[i]
        details = fetch_movie_details(row.movie_id)
        results.append(
            {
                "title": row.title,
                "score": score,
                **details,
            }
        )
    return results


def render_movie_card(movie: dict):
    rating = f"⭐ {movie['rating']:.1f}" if movie.get("rating") else ""
    genres_html = "".join(f'<span class="genre-badge">{g}</span>' for g in movie.get("genres", []))
    st.markdown(
        f"""
        <div class="movie-card">
            <img src="{movie['poster']}" />
            <div class="movie-title">{movie['title']}</div>
            <div class="movie-rating">{rating}</div>
            <div>{genres_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Overview"):
        st.write(movie.get("overview", "No overview available."))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎬 CineMatch")
    st.write(
        "A content-based movie recommender built on the TMDB 5000 dataset. "
        "Pick a movie you like, and it finds similar ones using cosine "
        "similarity over genres, cast, crew, and keywords."
    )
    num_recs = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)
    st.markdown("---")
    st.caption("Built with Streamlit + scikit-learn · Data via TMDB API")


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🎬 CineMatch")
st.subheader("Find your next favorite movie")

movie_list = sorted(movies["title"].values)

col_select, col_button = st.columns([4, 1])
with col_select:
    selected_movie = st.selectbox(
        "Type or select a movie you enjoyed",
        movie_list,
        index=None,
        placeholder="e.g. Avatar, The Dark Knight, Inception...",
    )
with col_button:
    st.write("")
    st.write("")
    surprise = st.button("🎲 Surprise me")

if surprise:
    selected_movie = random.choice(movie_list)
    st.toast(f"How about: {selected_movie}?")

show_recs = st.button("Show Recommendations", type="primary") or surprise

if show_recs and selected_movie:
    with st.spinner(f"Finding movies like *{selected_movie}*..."):
        recommendations = recommend(selected_movie, n=num_recs)

    if not recommendations:
        st.warning("Couldn't find that movie in the dataset. Try another title.")
    else:
        st.markdown(f"#### Because you liked **{selected_movie}**")
        cols = st.columns(len(recommendations))
        for col, movie in zip(cols, recommendations):
            with col:
                render_movie_card(movie)
elif show_recs and not selected_movie:
    st.info("Pick a movie first, or hit 'Surprise me'.")