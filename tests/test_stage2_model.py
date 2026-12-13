import numpy as np
import pandas as pd

from src.personalizerecommender.ann import BruteForceIndex
from src.personalizerecommender.baselines import popularity_scores
from src.personalizerecommender.cold_start import ColdStartRecommender
from src.personalizerecommender.metrics import latency_summary


def test_bruteforce_index():
    vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    index = BruteForceIndex(vectors, ids=["a", "b", "c"])
    result = index.search(np.array([1, 0], dtype=np.float32), 2)
    assert result[0][0] == "a"
    assert len(result) == 2


def test_popularity_scores():
    train = pd.DataFrame({"news_id": ["a", "a", "b"], "label": [1, 1, 1]})
    eval_df = pd.DataFrame({"news_id": ["a", "b", "c"], "label": [1, 0, 0]})
    scores = popularity_scores(train, eval_df)
    assert scores.tolist() == [2.0, 1.0, 0.0]


def test_cold_start_new_user():
    news = pd.DataFrame({
        "news_id": ["a", "b", "c", "d"],
        "title": ["A", "B", "C", "D"],
        "category": ["x", "x", "y", "z"],
    })
    train = pd.DataFrame({
        "news_id": ["a", "a", "b", "c"],
        "label": [1, 1, 1, 0],
        "user_idx": [0, 1, 2, 3],
        "item_idx": [0, 0, 1, 2],
    })
    rec = ColdStartRecommender(news, train, models_dir="/tmp")
    result = rec.recommend_new_user(k=3)
    assert len(result) == 3
    assert result[0]["news_id"] == "a"


def test_latency_summary():
    result = latency_summary([1, 2, 3, 4, 5])
    assert result["p50_ms"] == 3.0
    assert result["p95_ms"] >= result["p50_ms"]
