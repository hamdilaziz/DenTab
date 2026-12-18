# DenTab dataset format

The dataset is available on [Zenodo](https://zenodo.org/records/22058372). It contains **2,000 table images**, split into **1,600 training** and **400 test** samples. The test set comes with **2,208 TableVQA question-answer pairs in 11 categories**.

## Files

| File | Content |
|---|---|
| `images/` | `table_0001.png` … `table_2000.png` (train first, then test) |
| `annotations.csv` | all annotations |
| `train.csv`, `test.csv` | the official split (same columns) |
| `qa_labels.json` | TableVQA labels for test images |
| `dataset_stats.json`, `qa_category_summary.csv` | summary statistics |
| `SHA256SUMS.txt` | checksums of every file, images included |

Check a download with `dentab check-release <folder>` (grammar, grid statistics, image sizes, split/QA consistency) and `sha256sum -c SHA256SUMS.txt`.

## Images

Images are RGB PNG crops of real dental estimates. Images whose longest side exceeded **2048 px** were downscaled with Lanczos resampling so that their longest side is exactly 2048 px. Smaller images keep their native resolution. The same rule is implemented in `dentab.release.to_release_image`.

## Table annotations

| Column | Description |
|---|---|
| `filename` | image filename |
| `html` | ground-truth HTML table |
| `height`, `width` | image size in pixels (of the released PNG) |
| `rows`, `cols` | logical grid size after span expansion |
| `spanning_cells` | number of cells with `rowspan > 1` or `colspan > 1` |
| `set_name` | `train` or `test` |

The grammar is intentionally compact: `<table>`, `<thead>`, `<tbody>`, `<tr>`, `<td>`, with positive-integer `rowspan`/`colspan` attributes only. Every annotation forms a rectangular grid without overlaps (`dentab validate annotations.csv`).

## TableVQA labels

`qa_labels.json` is keyed by test image filename. Each entry holds aligned `questions`, `answers` and `categories` lists, plus the `supported_categories` of the table. See the README for the category taxonomy and [QA_CURATION.md](QA_CURATION.md) for how the pairs were curated.

## Privacy

The tables come from real documents. Release images were reviewed for personal information (names, social-security numbers, dates of birth, contact details); tables showing such information were replaced in v1.1. If you find personal information in any image, please open an issue or contact the authors, and do not redistribute it.
