# Contributing

Bug reports and reproducibility fixes are welcome. For benchmark changes that alter labels, QA pairs, category definitions, evaluation behaviour or the Table Router DSL, please open an issue first and describe the expected effect on published results.

**Privacy:** DenTab images come from real documents. If you notice personal information in any image, please report it privately to the authors instead of opening a public issue that quotes it.

Before submitting a pull request:

```bash
pip install -e '.[dev]'
ruff check src scripts tests && ruff format --check src scripts tests
pytest -q
```

The tests run on CPU and need neither a GPU nor model downloads.
