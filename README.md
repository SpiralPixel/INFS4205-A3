# League Macro Coach Agent

A personalised multimodal agent scaffold for UQ INFS4205/7205 A3.

The project investigates whether a **screenshot-aware, retrieval-augmented League of Legends macro coach** can recommend better next actions than a plain LLM/VLM or caption-only retrieval system.

## Research Question

Does hybrid visual-text retrieval plus agentic verification improve League macro coaching compared with caption-only retrieval and plain VLM reasoning?

## Modalities

- **Image-derived evidence:** gameplay screenshots represented by captions, labels, optional OCR, and later image embeddings.
- **Text evidence:** curated macro notes about objective setup, recall timing, warding, wave state, and role-specific macro principles.
- **Structured state:** role, champion, location, objective timing, health state, nearby allies/enemies, confidence scores, and user preferences.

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
src/macro_coach/
  graph.py               LangGraph workflow.
  llm.py                 Gemini LLM setup.
  retrieval.py           Text/case retrieval and hybrid scoring.
  tools.py               Agent tool functions.
  schemas.py             Typed state and data models.
  cli.py                 Command-line demo entry point.
```

## Setup

```powershell
cd league-macro-coach-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Or install from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

Then create `.env` and add your Gemini key:

```powershell
Copy-Item .env.example .env
```

```text
GEMINI_API_KEY=your_key_here
MACRO_COACH_GEMINI_MODEL=gemini-3.1-flash-lite-preview
```

## Run A Demo Query

Interactive chat mode:

```powershell
python scripts/run_cli.py
```

Useful chat commands:

```text
/case case_001
/case none
/memory
/memory {"preferred_style":"low-risk","common_mistakes":["overstaying after wave crashes"]}
exit
```

After installing with `pip install -e .`:

```powershell
python -m macro_coach.cli --question "I'm Lux support, dragon is up soon, low HP, and alone near river. Should I ward or reset?"
```

With a screenshot case:

```powershell
python -m macro_coach.cli --question "What should I do here?" --case-id case_001
```

Before installing, use the script wrapper:

```powershell
python scripts/run_cli.py --question "What should I do here?" --case-id case_001
```

## Run Evaluation

```powershell
python scripts/run_eval.py --variant final
python scripts/run_eval.py --variant caption_only
python scripts/run_eval.py --variant no_verifier
```

## Suggested Ablations

- `plain`: Gemini answer without retrieved macro notes/cases.
- `caption_only`: retrieve macro notes and screenshot cases using captions/tags only.
- `hybrid`: caption retrieval plus image-embedding score when screenshots are available.
- `no_verifier`: Gemini answer without the Gemini grounding verifier.
- `final`: retrieval, memory, state extraction, Gemini answer generation, and Gemini verifier.

## Next Data Tasks

1. Add 30-60 screenshot cases to `data/screenshot_cases/cases.jsonl`.
2. Put matching screenshots in `data/screenshots/`.
3. Expand `data/macro_notes/*.md` with your own macro notes.
4. Add 20 benchmark rows to `eval/benchmark.jsonl`.
5. Replace placeholder screenshot analysis in `tools.py` with Gemini vision/OCR output.
