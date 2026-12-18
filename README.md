<h1 align="center"><img src="images/miloom-sheep.png" height="36" align="absbottom" alt="MiLoom sheep mascot"> MiLoom</h1>

<p align="center">
  <strong>A script-aware engine that turns Tibetan, traditional Mongolian, and Uyghur text into reviewable SFT data.</strong>
</p>

<p align="center">
  <img alt="languages" src="https://img.shields.io/badge/languages-Tibetan%20%7C%20Mongolian%20%7C%20Uyghur-0E7490">
  <img alt="license" src="https://img.shields.io/badge/license-Apache%202.0-green">
</p>

<p align="center">
  <a href="#introduction">Introduction</a> &bull;
  <a href="#features">Features</a> &bull;
  <a href="#screenshots">Screenshots</a> &bull;
  <a href="#engine">Open-source Engine</a>
</p>

---

<a id="introduction"></a>

## 📖 Introduction

MiLoom turns raw Tibetan, traditional Mongolian, and Uyghur text into source-grounded supervised fine-tuning (SFT) data, with a human reviewer in the loop.

The project has two stages. Offline, a **Generator–Solver–Judge–Experts (GSJE)** workflow builds teacher data and distils the **MiLoom Generator**. At runtime, the **MiLoom Engine** serves that Generator: it splits a document into script-aware chunks, generates one SFT pair per chunk, and keeps every pair beside its source so a reviewer can edit or reject it before export.

This split confines API cost and expert effort to the construction stage, keeps community texts from being sent to commercial LLM APIs during generation, and gives every user the same Generator.

<a id="features"></a>

## ✨ Features

- **Source-grounded.** Every pair is tied to a retrieved passage and can be checked against it.
- **Human-auditable.** Reviewers edit, approve, or reject each pair before export.
- **Script-aware by design.** Tibetan is counted in syllables and split at tsheg and shad; traditional Mongolian keeps FVS and MVS attached and previews vertically; Uyghur is shown right to left and preserves ZWNJ.
- **Three task families.** Fact-Detail, Logical-Reasoning, and Unanswerable questions, each grounded in one passage.
- **Distilled Generator.** Generation uses the distilled MiLoom Generator rather than commercial LLM APIs; commercial models are used only during offline teacher-data construction.
- **Approved-only export.** Alpaca or ShareGPT schema, as JSONL, JSON, or CSV, with task, language, and source provenance.

<a id="screenshots"></a>

## 🖼️ Screenshots

### 1 · Task and language

Pick the target language and one of the three task families.

<img src="images/ui-step-1-task-language.png" alt="Task and language">

### 2 · Import and segment

The Engine reports the detected script, character count, and encoding, then chunks the document with the language profile.

<img src="images/ui-step-2-data-chunk.png" alt="Import and segment">

### 3 · Generate

Each chunk is sent with the selected task and target language to the distilled Generator. Progress streams live, and parse failures are reported rather than silently exported.

<img src="images/ui-step-3-generate.png" alt="Generate">

### 4 · Review and export

Each pair appears beside its source chunk. Edit, approve, or reject it, then export the approved records.

<img src="images/ui-step-4-review-export.png" alt="Review and export">

## 🧵 How it works

### Runtime: the MiLoom Engine

The Engine imports TXT, Markdown, DOCX, JSON, JSONL, and CSV, applies script-aware chunking, generates one pair per chunk, and exposes review and approved-only export in a single page.

| Language | Sentence end | Clause split | Length unit |
|---|---|---|---|
| Tibetan | shad U+0F0D, double shad U+0F0E, U+0F14 | tsheg U+0F0B | Syllables |
| Traditional Mongolian | U+1803, U+1809, `.` `。` `!` `?` | U+1802, `,` `;` | Words |
| Uyghur | U+06D4, U+061F, `!` `?` `.` `。` | U+060C, `,` `;` | Words |

Unicode ranges identify scripts, not languages, so the target language is chosen explicitly and the detection result is shown. A mismatch surfaces before chunking.

<a id="engine"></a>

## 💻 Open-source MiLoom Engine

The MiLoom Engine runtime is now open source in this repository under `engine/` (Apache 2.0). It contains the Flask backend, the single-page web interface, script-aware chunking for Tibetan, traditional Mongolian, and Uyghur, structured document import (TXT, Markdown, DOCX, JSON, JSONL, and CSV), an OpenAI-compatible streaming client, review, and approved-only export.

```
MiLoom/
├── engine/                  # Flask app, web UI, chunking, API
└── examples/outputs/        # 135 illustrative SFT records (9 files: JSON, JSONL, CSV)
```

**Quick start**

```bash
cd engine
pip install -r requirements.txt
cp config.example.json config.json
python app.py
# open http://127.0.0.1:5051/
```

By default, the Engine runs in preview mode with 135 bundled examples. Live generation requires a configured Generator endpoint.

Engine usage, configuration, and supported inputs are summarized in [`engine/README.md`](engine/README.md).

## 🗺️ Status

MiLoom covers Tibetan, traditional Mongolian, and Uyghur in three source-grounded task families. The MiLoom Engine runtime is now open-sourced in this repository under Apache 2.0 (see [Open-source MiLoom Engine](#engine) and `engine/README.md`). Eligible portions of the generated SFT data will be released with the publication.

## 🔌 API

The MiLoom Generator is served behind an OpenAI-compatible API: each request takes a source text chunk, a task type, and a target language, and returns a single question–answer pair. While self-hosting the generator requires the model weights and suitable GPU hardware, end users can access it directly via the API. Upon publication, we will make this API available for non-commercial research.

The local Flask API is implemented in [`engine/app.py`](engine/app.py); see [`engine/README.md`](engine/README.md) for engine usage and configuration.

## 📄 License

Apache 2.0 for source code. The illustrative records in `examples/outputs/` are derived from MC² texts (CC0 1.0).
