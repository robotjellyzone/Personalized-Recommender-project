import importlib


def test_settings_prefer_personalizerecommender_paths_and_keep_generic_fallback(
    monkeypatch,
):
  from src.personalizerecommender import config

  try:
    with monkeypatch.context() as scoped:
      scoped.setenv("PERSONALIZERECOMMENDER_DATA_DIR", "/app/new-data")
      scoped.setenv("DATA_DIR", "/app/legacy-data")
      scoped.setenv("PERSONALIZERECOMMENDER_MODELS_DIR", "/app/new-models")
      scoped.setenv("MODELS_DIR", "/app/legacy-models")
      scoped.setenv("PERSONALIZERECOMMENDER_ARTIFACTS", "/app/new-artifacts")
      scoped.setenv("ARTIFACTS", "/app/legacy-artifacts")

      settings = importlib.reload(config).settings
      assert settings.data_dir == "/app/new-data"
      assert settings.models_dir == "/app/new-models"
      assert settings.artifacts == "/app/new-artifacts"

      scoped.delenv("PERSONALIZERECOMMENDER_DATA_DIR")
      scoped.delenv("PERSONALIZERECOMMENDER_MODELS_DIR")
      scoped.delenv("PERSONALIZERECOMMENDER_ARTIFACTS")
      settings = importlib.reload(config).settings
      assert settings.data_dir == "/app/legacy-data"
      assert settings.models_dir == "/app/legacy-models"
      assert settings.artifacts == "/app/legacy-artifacts"
  finally:
    importlib.reload(config)
