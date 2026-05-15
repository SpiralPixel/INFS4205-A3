# League Macro Coach Agent

A personalised multimodal agent scaffold for INFS4205 A3.

## Project Layout

```text
data/
  macro_notes/           Curated text strategy notes.
  screenshot_cases/      Labelled screenshot case metadata.
  screenshots/           Place your screenshot images here.
eval/
  benchmark.jsonl        Structured evaluation questions.
scripts/
  run_eval.py            Runs baseline/final variants over benchmark.
  run_ablation_tests.py  Runs the full ablation suite.
src/macro_coach/
  graph.py               LangGraph workflow.
  llm.py                 Gemini LLM setup.
  retrieval.py           Text/case retrieval and caption+image_embeddings scoring.
  tools.py               Agent tool functions.
  schemas.py             Typed state and data models.
app.py                   Flask web app entry point.
```

## Setup

Install the requirements.

```powershell
pip install -r requirements.txt
```

Then add your Gemini API key into your .env file:

```powershell
Copy-Item .env.example .env
```

```text
GEMINI_API_KEY=your_key_here
MACRO_COACH_GEMINI_MODEL=gemini-3.1-flash-lite-preview
```

## Run The App

Flask website:

```powershell
python app.py
```

Then open:

```text
http://localhost:5001
```

