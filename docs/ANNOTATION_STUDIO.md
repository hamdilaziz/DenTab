# DenTab Annotation Studio

The Streamlit application provides an interactive interface for reviewing and editing table annotations. It supports cell-text editing, header-row control, `rowspan`/`colspan` editing, live HTML preview, progress tracking, and source/final comparison.

## Run the included demo

```bash
pip install -e '.[app]'
streamlit run apps/annotator.py
```

The repository includes three sample tables and matching pre-annotations, so the application can be opened immediately after installation.

## Use your own data

```bash
DENTAB_IMAGES_DIR=/path/to/images \
DENTAB_PREANNOTATIONS=/path/to/pre_annotations.json \
DENTAB_ANNOTATOR_WORKDIR=/path/to/workdir \
streamlit run apps/annotator.py
```

The application writes edited annotations and progress state to the configured work directory.
