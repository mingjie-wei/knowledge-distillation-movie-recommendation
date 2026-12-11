# Tests

Run `python -m pytest -q` from the repository root.

The tests check data preparation, models, tuning, evaluation, attribution, and the notebook workflow. `conftest.py` supplies synthetic data, including training, validation, and test examples.

`test_final_validation.py` also checks the independent feature audit, final statistical comparisons, and regeneration of the version-2 report tables. Notebook checks accept saved successful outputs.
