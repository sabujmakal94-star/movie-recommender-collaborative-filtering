from pathlib import Path
from src.train import run_pipeline


def test_movie_collaborative_filtering():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    models = {m["method"]: m for m in results["models"]}
    assert models["svd"]["rmse"] < 1.0
    assert models["item_cf"]["ndcg_at_10"] >= 0.70

    for fname in [
        "metrics.json",
        "cf_model_comparison.csv",
        "sample_user1_recommendations.csv",
        "similar_to_inception.csv",
        "ratings_eda.png",
        "cf_benchmark_comparison.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
