# MiLoom Engine

A Flask web application for building reviewable SFT data from Tibetan, traditional Mongolian, and Uyghur text.

## Contents

- `app.py` — Flask backend and HTTP API
- `core/` — document parsing, language profiles, script-aware chunking, example loader, and OpenAI-compatible vLLM client
- `static/` — single-page web interface (`index.html`, `logo.svg`)
- `config.example.json` — sample configuration
- `requirements.txt`, `run.bat`, `stop.bat` — dependencies and Windows start/stop helpers

The repository root contains `examples/outputs/` with 135 bundled records (3 languages × 3 task families × 15 records; JSON, JSONL, and CSV).

## Run

Requires Python 3.10+.

```bash
cd engine
pip install -r requirements.txt
cp config.example.json config.json
python app.py
```

Open <http://127.0.0.1:5051/>.

## Preview mode (default)

No model weights, API key, or hosted endpoint are included. Out of the box `mode` is `"mock"`: the app loads the bundled examples for browsing, editing, approving, and export, and supports uploading/pasting and chunking text, but generation is disabled.

To generate with a real model, configure your own OpenAI-compatible vLLM endpoint in `config.json`. The engine sends the selected `task`, `language`, and raw chunk `text` (as the user message) with no prompt templates bundled, so your local service can select its own prompt from `task` and `language` and generate:

```json
{
  "mode": "vllm",
  "vllm": {
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "your-model-name",
    "api_key": "",
    "enable_thinking": false,
    "timeout": 300
  }
}
```

## Supported inputs

TXT, Markdown, DOCX, JSON, JSONL, and CSV. For JSON/JSONL/CSV, the Data & Chunk screen lets you select one or more fields (nested paths are flattened) and click Re-extract; leaving all unchecked uses auto-detection. PDF is not supported.

## Export

Approved records export as Alpaca or ShareGPT in JSONL, JSON, or CSV. Alpaca fields are `language`, `task`, `raw`, `instruction`, `input`, `output` (`input` is empty for single-turn QA). ShareGPT fields are `language`, `task`, `raw`, `conversations` in JSON/JSONL, or `language`, `task`, `raw`, `human`, `gpt` in CSV.

## API

Main routes: `/api/health`, `/api/examples`, `/api/upload`, `/api/extract`, `/api/chunk`, `/api/generate`, `/api/export`, `/api/download/<filename>`. `/api/generate` streams server-sent events and requires `mode: "vllm"`. The Flask config endpoint has no authentication; run the app locally and do not expose it directly to the public internet.

## License

Apache 2.0 for source code. See [`LICENSE`](LICENSE). The illustrative records in `../examples/outputs/` are derived from MC² texts (CC0 1.0).
