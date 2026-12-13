import pandas as pd

from src.personalizerecommender.preprocessing import build_content_text, summarize_interactions


def test_processed_interaction_summary():
  interactions = pd.DataFrame(
      {
          "user_idx": [0, 0, 1],
          "item_idx": [0, 1, 1],
          "news_id": ["n1", "n2", "n2"],
          "label": [1, 0, 1],
      }
  )
  summary = summarize_interactions(interactions)
  assert summary.rows == 3
  assert summary.users == 2
  assert summary.items == 2
  assert summary.positives == 2
  assert summary.positive_rate == 2 / 3


def test_content_text():
  news = pd.DataFrame(
      {"news_id": ["n1"], "title": ["AI article"], "category": ["technology"]}
  )
  assert build_content_text(news).iloc[0] == "technology AI article"
