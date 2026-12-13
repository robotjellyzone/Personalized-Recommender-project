# Contributing

1. Create a branch: `feature/<name>` or `fix/<name>`.
2. Make small commits using imperative messages.
3. Run `ruff check .`.
4. Run `mypy src`.
5. Run `python -m compileall -q src scripts tests`.
6. Run `PYTHONPATH=src pytest -q`.
7. For API changes, add request/response tests under `tests/test_api.py`.
8. For CLI changes, add execution coverage under `tests/test_cli_execution.py` and preserve each command's `--help` contract.
9. For model/retrieval changes, include offline metric deltas, retrieval recall and leakage analysis.
10. Do not merge with failing CI.
