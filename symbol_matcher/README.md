# symbol_matcher

The application code. See the top-level
[`../README.md`](../README.md) for the project overview and results.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install tesseract            # macOS; apt-get install tesseract-ocr on Linux
```

For the Claude Vision verifier, add an Anthropic key to the project root:

```bash
echo 'ANTHROPIC_API_KEY=sk-ant-...' > ../.env
```

## Run

```bash
bash run_ui.sh
# opens http://localhost:8501
```

## Tests

```bash
pytest -q
```

## Module map

| File | Purpose |
|---|---|
| `symbol_matcher/ui.py`            | Streamlit web app — the main deliverable |
| `symbol_matcher/matcher.py`       | PDF rasterization + multi-scale × multi-rotation NCC + NMS |
| `symbol_matcher/page_selector.py` | The three scopes (this page / similar plan / same pageType) |
| `symbol_matcher/verify.py`        | OCR (Tesseract) and Claude Vision verifiers |
| `symbol_matcher/pattern.py`       | Bonus mode — histogram-tile matching for hatches / shading |
| `symbol_matcher/db_sim.py`        | Writes `drawingItems.json`, captures, annotated PDF |
| `symbol_matcher/embed.py`         | DINOv2 embedding re-rank (kept as a fallback) |
| `symbol_matcher/cli.py`           | Programmatic entry point (used internally by the UI) |
| `tests/test_matcher.py`           | Smoke tests against the bundled sample drawing |
