# Contributing

Bug reports and reproducibility fixes are welcome. For benchmark changes that alter labels, QA pairs, category definitions, evaluation behavior or the Table Router DSL, please open an issue first and describe the expected effect on published results.

Before submitting a pull request:

```bash
pip install -e '.[dev]'
pytest -q
python -m compileall -q src scripts apps
```
