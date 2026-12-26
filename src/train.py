"""Movie Recommender System using User-Based, Item-Based, and SVD Collaborative Filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

sns.set_theme(style="whitegrid", palette="deep")


def split_ratings_per_user(ratings: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    test_indices = []
    for _, grp in ratings.groupby("user_id"):
        n_test = max(3, int(round(len(grp) * test_ratio)))
        chosen = rng.choice(grp.index.to_numpy(), size=min(n_test, len(grp) - 5), replace=False)
        test_indices.extend(chosen.tolist())
    test_mask = ratings.index.isin(test_indices)
    return ratings[~test_mask].reset_index(drop=True), ratings[test_mask].reset_index(drop=True)


class CollaborativeMovieRecommender:
    def __init__(self, movies: pd.DataFrame, train_ratings: pd.DataFrame, n_factors: int = 20, k_neighbors: int = 25) -> None:
        self.movies = movies.copy()
        self.train_ratings = train_ratings.copy()
        self.k_neighbors = k_neighbors

        self.user_item = train_ratings.pivot(index="user_id", columns="movie_id", values="rating")
        self.user_ids = self.user_item.index.to_numpy()
        self.movie_ids = self.user_item.columns.to_numpy()
        self.user_to_pos = {u: i for i, u in enumerate(self.user_ids)}
        self.movie_to_pos = {m: j for j, m in enumerate(self.movie_ids)}

        self.global_mean = float(train_ratings["rating"].mean())
        self.user_means = self.user_item.mean(axis=1).fillna(self.global_mean).to_numpy()
        self.item_means = self.user_item.mean(axis=0).fillna(self.global_mean).to_numpy()

        # Mean-centered sparse matrix (fill missing with 0 after user centering)
        centered = self.user_item.sub(self.user_means, axis=0).fillna(0.0).to_numpy()
        self.centered = centered

        # 1. User-User Cosine Similarity
        self.user_sim = cosine_similarity(centered)
        np.fill_diagonal(self.user_sim, 0.0)

        # 2. Item-Item Adjusted Cosine Similarity
        self.item_sim = cosine_similarity(centered.T)
        np.fill_diagonal(self.item_sim, 0.0)

        # 3. Matrix Factorization via TruncatedSVD on user-centered matrix
        n_comp = min(n_factors, min(centered.shape) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        U_k = svd.fit_transform(centered)
        Vt_k = svd.components_
        self.svd_explained_var = float(svd.explained_variance_ratio_.sum())
        self.svd_pred_matrix = np.clip(self.user_means[:, None] + (U_k @ Vt_k), 1.0, 5.0)

    def predict_user_cf(self, user_id: int, movie_id: int) -> float:
        if user_id not in self.user_to_pos or movie_id not in self.movie_to_pos:
            return self.global_mean
        u = self.user_to_pos[user_id]
        m = self.movie_to_pos[movie_id]
        rated_mask = ~np.isnan(self.user_item.iloc[:, m].to_numpy())
        sims = self.user_sim[u] * rated_mask
        top_idx = np.argsort(np.abs(sims))[::-1][: self.k_neighbors]
        top_sims = sims[top_idx]
        denom = np.sum(np.abs(top_sims))
        if denom < 1e-8:
            return float(self.user_means[u])
        pred = self.user_means[u] + np.sum(top_sims * self.centered[top_idx, m]) / denom
        return float(np.clip(pred, 1.0, 5.0))

    def predict_item_cf(self, user_id: int, movie_id: int) -> float:
        if user_id not in self.user_to_pos or movie_id not in self.movie_to_pos:
            return self.global_mean
        u = self.user_to_pos[user_id]
        m = self.movie_to_pos[movie_id]
        user_row = self.user_item.iloc[u].to_numpy()
        rated_mask = ~np.isnan(user_row)
        sims = self.item_sim[m] * rated_mask
        top_idx = np.argsort(np.abs(sims))[::-1][: self.k_neighbors]
        top_sims = sims[top_idx]
        denom = np.sum(np.abs(top_sims))
        if denom < 1e-8:
            return float(self.user_means[u])
        pred = self.user_means[u] + np.sum(top_sims * self.centered[u, top_idx]) / denom
        return float(np.clip(pred, 1.0, 5.0))

    def predict_svd(self, user_id: int, movie_id: int) -> float:
        if user_id not in self.user_to_pos or movie_id not in self.movie_to_pos:
            return self.global_mean
        return float(self.svd_pred_matrix[self.user_to_pos[user_id], self.movie_to_pos[movie_id]])

    def recommend_for_user(self, user_id: int, method: str = "svd", top_n: int = 10) -> pd.DataFrame:
        u = self.user_to_pos[user_id]
        already_rated = set(self.train_ratings.loc[self.train_ratings["user_id"] == user_id, "movie_id"].tolist())
        candidates = []
        for mid in self.movie_ids:
            if mid in already_rated:
                continue
            if method == "svd":
                score = self.predict_svd(user_id, int(mid))
            elif method == "item_cf":
                score = self.predict_item_cf(user_id, int(mid))
            else:
                score = self.predict_user_cf(user_id, int(mid))
            candidates.append((int(mid), round(score, 3)))
        rec_df = pd.DataFrame(candidates, columns=["movie_id", "predicted_rating"]).sort_values("predicted_rating", ascending=False).head(top_n)
        return rec_df.merge(self.movies, on="movie_id", how="left").reset_index(drop=True)

    def find_similar_movies(self, movie_title: str, top_n: int = 10) -> pd.DataFrame:
        matches = self.movies.loc[self.movies["title"].str.lower() == movie_title.strip().lower(), "movie_id"]
        if matches.empty:
            raise ValueError(f"Movie '{movie_title}' not found.")
        mid = int(matches.iloc[0])
        pos = self.movie_to_pos[mid]
        sims = self.item_sim[pos]
        top_idx = np.argsort(sims)[::-1][:top_n]
        sim_df = pd.DataFrame({"movie_id": self.movie_ids[top_idx], "item_similarity": np.round(sims[top_idx], 4)})
        return sim_df.merge(self.movies, on="movie_id", how="left")


def evaluate_ranking(recommender: CollaborativeMovieRecommender, test_ratings: pd.DataFrame, method: str, k: int = 10, rel_thresh: float = 4.0) -> dict[str, float]:
    y_true, y_pred = [], []
    predict_fn = {
        "user_cf": recommender.predict_user_cf,
        "item_cf": recommender.predict_item_cf,
        "svd": recommender.predict_svd,
    }[method]

    for row in test_ratings.itertuples(index=False):
        y_true.append(row.rating)
        y_pred.append(predict_fn(int(row.user_id), int(row.movie_id)))

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    # User-level Precision@K, Recall@K, NDCG@K over held-out items
    precisions, recalls, ndcgs = [], [], []
    recommended_items = set()
    test_by_user = test_ratings.groupby("user_id")
    for uid, grp in test_by_user:
        relevant = set(grp.loc[grp["rating"] >= rel_thresh, "movie_id"].tolist())
        if not relevant:
            continue
        recs = recommender.recommend_for_user(int(uid), method=method, top_n=k)["movie_id"].tolist()
        recommended_items.update(recs)

        # Evaluate hit rate among held-out test set + top-k ranking of user's unseen catalog
        scored_test = sorted(
            [(int(r.movie_id), predict_fn(int(uid), int(r.movie_id)), float(r.rating)) for r in grp.itertuples(index=False)],
            key=lambda x: x[1],
            reverse=True,
        )
        top_k_test = scored_test[:min(k, len(scored_test))]
        hits = sum(1 for mid, _, rating in top_k_test if rating >= rel_thresh)
        precisions.append(hits / len(top_k_test))
        recalls.append(hits / len(relevant))

        dcg = sum((1.0 / np.log2(idx + 2)) for idx, (_, _, rating) in enumerate(top_k_test) if rating >= rel_thresh)
        ideal_hits = min(len(relevant), len(top_k_test))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "method": method,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        f"precision_at_{k}": round(float(np.mean(precisions)), 4),
        f"recall_at_{k}": round(float(np.mean(recalls)), 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)), 4),
        "catalog_coverage": round(float(len(recommended_items) / len(recommender.movies)), 4),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    movies = pd.read_csv(root / "data" / "movies.csv")
    ratings = pd.read_csv(root / "data" / "ratings.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_r, test_r = split_ratings_per_user(ratings, test_ratio=0.2, seed=42)
    recommender = CollaborativeMovieRecommender(movies, train_r, n_factors=20, k_neighbors=25)

    comparison_rows = [
        evaluate_ranking(recommender, test_r, m, k=10)
        for m in ["user_cf", "item_cf", "svd"]
    ]
    comp_df = pd.DataFrame(comparison_rows).sort_values("rmse")
    comp_df.to_csv(out_dir / "cf_model_comparison.csv", index=False)

    sample_user_recs = recommender.recommend_for_user(user_id=1, method="svd", top_n=10)
    sample_user_recs.to_csv(out_dir / "sample_user1_recommendations.csv", index=False)

    similar_inception = recommender.find_similar_movies("Inception", top_n=8)
    similar_inception.to_csv(out_dir / "similar_to_inception.csv", index=False)

    # Plot 1: Rating Distribution & Sparsity Overview
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.countplot(data=ratings, x="rating", hue="rating", legend=False, palette="viridis", ax=axes[0])
    axes[0].set_title("Movie Rating Distribution (1.0 – 5.0 Stars)")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Count")

    user_counts = ratings.groupby("user_id")["movie_id"].count()
    sns.histplot(user_counts, bins=25, kde=True, color="#1f77b4", ax=axes[1])
    axes[1].set_title("Ratings per User Distribution")
    axes[1].set_xlabel("Number of Rated Movies")
    fig.tight_layout()
    fig.savefig(out_dir / "ratings_eda.png", dpi=150)
    plt.close(fig)

    # Plot 2: Collaborative Filtering Model Comparison (RMSE & NDCG@10)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=comp_df, x="method", y="rmse", hue="method", legend=False, palette="mako", ax=axes[0])
    axes[0].set_title("Test Rating RMSE (Lower is Better)")
    axes[0].set_ylabel("RMSE")
    axes[0].set_xlabel("")

    sns.barplot(data=comp_df, x="method", y="ndcg_at_10", hue="method", legend=False, palette="crest", ax=axes[1])
    axes[1].set_title("Ranking Quality NDCG@10 (Higher is Better)")
    axes[1].set_ylabel("NDCG@10")
    axes[1].set_xlabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "cf_benchmark_comparison.png", dpi=150)
    plt.close(fig)

    sparsity = 1.0 - len(ratings) / (ratings["user_id"].nunique() * len(movies))
    results = {
        "n_movies": int(len(movies)),
        "n_users": int(ratings["user_id"].nunique()),
        "n_ratings": int(len(ratings)),
        "matrix_sparsity_pct": round(float(sparsity * 100.0), 2),
        "svd_explained_variance": round(recommender.svd_explained_var, 4),
        "models": comparison_rows,
        "top_5_for_user_1_svd": sample_user_recs.head(5)[["title", "genres", "predicted_rating"]].to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
