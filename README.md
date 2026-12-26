# Collaborative Filtering Recommendation (Movie Recommender)

> **Data Science Masterclass — Project 16**

Personalized Movie Recommender System implementing and benchmarking three **Collaborative Filtering** paradigms on a MovieLens-style user-item rating matrix:
1. **User-Based Collaborative Filtering** (user-mean centered cosine similarity, top-25 neighbors)
2. **Item-Based Collaborative Filtering** (adjusted item-item cosine similarity, top-25 neighbors)
3. **SVD Matrix Factorization** (20-factor `TruncatedSVD` over mean-centered ratings)

## Dataset Overview
- **Files:** `data/movies.csv` (150 movies with genres & release year) and `data/ratings.csv` (14,838 ratings across 300 users; `67.03%` matrix sparsity)
- **Evaluation Split:** Stratified per-user 80/20 train/test rating holdout (`relevance >= 4.0` for top-10 ranking metrics)

## Verified Benchmark Results

| Method | Test RMSE | Test MAE | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage |
|---|---:|---:|---:|---:|---:|---:|
| **Item-Based CF** | **0.6113** | **0.4839** | 0.6247 | 0.9675 | 0.8916 | 0.8533 |
| **User-Based CF** | 0.6119 | 0.4848 | **0.6254** | **0.9690** | **0.8942** | 0.8867 |
| **SVD Matrix Factorization (k=20)** | 0.6538 | 0.5186 | 0.6129 | 0.9462 | 0.8633 | **0.9733** |

Neighborhood methods (`Item-CF` / `User-CF`) achieved the lowest rating error (`RMSE = 0.6113`) and highest ranking fidelity (`NDCG@10 = 0.8942`), while **SVD** delivered the broadest **Catalog Coverage (`97.33%`)**.

### Sample Top-5 SVD Recommendations (User 1)
1. *Schindler's List* (`4.592`)
2. *Dangal* (`4.534`)
3. *The Dark Knight* (`4.508`)
4. *Dil Chahta Hai* (`4.445`)
5. *Logan* (`4.407`)

## Visualizations

![Movie Ratings EDA](outputs/ratings_eda.png)
![Collaborative Filtering Benchmark](outputs/cf_benchmark_comparison.png)

## Project Structure

```text
├── data/
│   ├── movies.csv
│   └── ratings.csv
├── notebooks/movie_recommender_collaborative_filtering.ipynb
├── outputs/
│   ├── metrics.json
│   ├── cf_model_comparison.csv
│   ├── sample_user1_recommendations.csv
│   ├── similar_to_inception.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
