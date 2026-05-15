# League Macro Coach Agent

A personalised multimodal agent scaffold for INFS4205 A3.

## Setup

Install the requirements. (You can make a .venv environment if you want, but I got issues when trying to run the app)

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

Finally, build the image indexes
```powershell
python scripts\build_image_index.py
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

