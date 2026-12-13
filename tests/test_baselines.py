import pandas as pd

from src.personalizerecommender.baselines import popularity_scores


def test_popularity_baseline():
  train = pd.DataFrame(
      {
          "news_id": ["a", "a", "b"],
          "label": [1, 1, 1],
      }
  )
  eval_df = pd.DataFrame(
      {
          "news_id": ["a", "b", "c"],
          "label": [1, 0, 0],
      }
  )
  scores = popularity_scores(train, eval_df)
  assert scores.tolist() == [2.0, 1.0, 0.0]
