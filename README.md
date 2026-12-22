# League Macro Coach Agent

A Flask-based, personalised League of Legends macro-coaching agent developed for INFS4205 Assignment 3. The application combines Gemini generation with retrieval from macro-play notes and labelled screenshot cases. It can accept an uploaded screenshot, retain recent queries as simple conversational memory, and provide a grounded recommendation.

## Features

- Answers mid-lane macro questions in a consistent format:
  - Recommended action
  - Why
  - Next 30-60 seconds
  - Evidence used
- Analyses uploaded screenshots and normalises visible context into structured facts.
- Retrieves evidence from:
  - Markdown macro notes
  - Caption-labelled screenshot cases
  - Optional OpenCLIP image embeddings
- Uses a LangGraph workflow with a fallback runner when LangGraph is unavailable.
- Supports an answer verifier for the full `final` system variant.
- Includes a web interface with streaming responses and a repeatable ablation suite.

## Recommended actions

The coach is designed to recommend one of:

- `catch_wave`
- `crash_wave`
- `recall`
- `look_for_pick`
- `stay_mid`
- `move_objective`

## Project structure

```text
app.py                         Flask web application and API
templates/index.html           Browser interface
src/macro_coach/
  config.py                    Paths and environment loading
  embeddings.py                Local hash embedding and cosine similarity
  graph.py                     LangGraph agent workflow
  image_index.py               OpenCLIP image-index implementation
  llm.py                      Gemini model configuration
  retrieval.py                 Note and screenshot-case retrieval
  schemas.py                   Pydantic state and evidence models
  tools.py                     Screenshot analysis, retrieval, answer and verification
data/
  macro_notes/                 Macro coaching guidance
  screenshot_cases/cases.jsonl  Labelled screenshot metadata
  screenshots/                 Screenshot image files
scripts/
  build_image_index.py         Initialise and build the OpenCLIP image index
  run_ablation_tests.py        Run and rate the ablation matrix
ablation_tests/
  */examples.json              Query families used for evaluation
  results/                     Generated ablation results and summaries
```

## Requirements

- Python 3.10 or later
- A Gemini API key
- Optional GPU support is used automatically by PyTorch/OpenCLIP when available

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Using a virtual environment is recommended:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Configuration

Create the environment file:

```powershell
Copy-Item .env.example .env
```

Set the values in `.env`:

```text
GEMINI_API_KEY=your_api_key_here
MACRO_COACH_GEMINI_MODEL=gemini-3.1-flash-lite-preview
```

`GEMINI_API_KEY` or `GOOGLE_API_KEY` must be available as an environment variable or in `.env`. The model can be changed with `MACRO_COACH_GEMINI_MODEL`.

## Build the image index

The image index uses OpenCLIP to embed the screenshots listed in `data/screenshot_cases/cases.jsonl`. The command initialises the index and caches it in `data/image_index/`.

```powershell
python scripts\build_image_index.py
```

The first run may download the OpenCLIP model and take longer than subsequent runs. If OpenCLIP, PyTorch, or the model is unavailable, caption-based retrieval still works and the status endpoint reports the fallback reason.

## Run the web application

Start Flask:

```powershell
python app.py
```

Open:

```text
http://localhost:5001
```

The interface allows you to:

- Upload a screenshot or select a project screenshot case
- Enter a macro question
- Add recent query memory
- Choose a system variant
- View the response as Server-Sent Events stream

## Web API

### `GET /api/status`

Returns API configuration, model, case count, and image-index status.

### `POST /api/generate`

Streams a coach response using JSON:

```json
{
  "prompt": "Dragon is spawning soon. What should I do?",
  "image": null,
  "variant": "final",
  "memory": {
    "recent_queries": []
  }
}
```

Uploaded images can be supplied as a base64 string or as a `data:image/...;base64,...` data URL. The server converts accepted uploads to PNG and limits them to 8 MB.

## System variants

The app and ablation runner compare four configurations:

| Variant | Retrieval and verification behavior |
|---|---|
| `plain` | No macro notes or screenshot cases are included |
| `caption_only` | Retrieves from text captions and macro notes |
| `caption+image_embeddings` | Uses caption retrieval plus OpenCLIP image retrieval |
| `final` | Uses image/caption retrieval, macro notes, and the grounding verifier |

When a screenshot is uploaded, the image is also encoded into the retrieval query for the image-enabled variants.

## Run ablation tests

The suite contains four query families with five examples each:

- Factual retrieval
- Cross-modal retrieval
- Multi-hop synthesis
- Conversational follow-up

Check the discovered examples without calling the model:

```powershell
python scripts\run_ablation_tests.py --dry-run
```

Run the full matrix:

```powershell
python scripts\run_ablation_tests.py
```

Useful options include:

```powershell
# Run only the final variant
python scripts\run_ablation_tests.py --variants final

# Run a quick subset of each family
python scripts\run_ablation_tests.py --limit 2

# Resume successful rows from an existing result file
python scripts\run_ablation_tests.py --resume

# Change the recall and top-1 evaluation cutoff
python scripts\run_ablation_tests.py --retrieval-k 5
```

The runner writes:

- `ablation_tests/results/ablation_results.json`
- `ablation_tests/results/ablation_summary.json`
- `ablation_tests/results/ablation_summary.csv`
- `ablation_tests/results/human_rating_template.csv`

### Human explanation rating

After a run, rate the explanations interactively from 1 to 5:

```powershell
python scripts\run_ablation_tests.py --rate
```

Ratings are stored in `ablation_tests/results/human_ratings.json` and added to the summary.

## Evaluation metrics

The ablation runner reports:

- **Recall@k:** fraction of expected evidence IDs found in the top-k results
- **Top-1 retrieval accuracy:** whether the top result is expected evidence or a screenshot case recommending the expected action
- **Action accuracy:** whether the answer names the expected macro action
- **Human explanation rating:** interactive 1-5 quality score
- **Latency:** mean answer-generation latency per family and variant

## Adding project data

### Macro notes

Add Markdown files to `data/macro_notes/`. Optional YAML-style frontmatter can specify an ID and tags:

```markdown
---
id: note_my_macro_rule
tags: mid, lane_priority
---

# My Macro Rule

Explain the rule and the conditions under which it applies.
```

### Screenshot cases

Append one JSON object per line to `data/screenshot_cases/cases.jsonl`:

```json
{"id":"case_custom","image_path":"data/screenshots/Case_Custom.png","caption":"Describe the visible lane state.","tags":["mid","custom"],"recommended_action":"catch_wave","rationale":"Explain why this action fits."}
```

After adding or changing cases, rebuild the image index:

```powershell
python scripts\build_image_index.py
```

