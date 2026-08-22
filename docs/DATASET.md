# DenTab dataset format

The complete dataset is available on [Zenodo](https://zenodo.org/records/22058372).

DenTab contains **2,000 table images**, split into **1,600 training** and **400 test** samples. The test set is accompanied by **2,208 TableVQA question-answer pairs across 11 categories**.

## Table annotations

`annotations.csv` contains:

| Column | Description |
|---|---|
| `filename` | Image filename |
| `html` | Ground-truth HTML table |
| `height` | Image height |
| `width` | Image width |
| `rows` | Number of table rows |
| `cols` | Number of table columns |
| `spanning_cells` | Number of cells with `rowspan` or `colspan` |
| `set_name` | `train` or `test` |

The ground-truth grammar is intentionally compact: `<table>`, `<thead>`, `<tbody>`, `<tr>`, `<td>`, with positive-integer `rowspan` and `colspan` attributes.

## TableVQA labels

`qa_labels.json` stores the questions, answers, category labels, and supported categories for each test image. See the repository README for the category taxonomy and counts.
