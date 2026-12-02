# CollegeAdvisor

CollegeAdvisor is a Streamlit app that compares colleges against a student's priorities. It gives a recommendation when the supplied information supports one, explains strengths and tradeoffs, and highlights details to verify.

## Features

- Compare one or more colleges based on your priorities.
- Add your own college details, or enter college names for a cautious general overview.
- Review the recommendation, college comparison, missing information, and suggested next steps.
- View the best-college result as structured JSON.

## Requirements

- Python 3.10 or newer
- A Google AI API key with access to the selected Gemini model

## Setup

Open a terminal in the project folder and create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your API key:

```dotenv
GOOGLE_API_KEY=your_google_ai_api_key
# Optional: override the default model
GOOGLE_MODEL=gemini-3.5-flash-lite
```

Keep `.env` private. It is excluded from Git by `.gitignore`.

## Run the web app

From the project root, with the virtual environment activated:

```bash
streamlit run UIcollegesage.py
```

Streamlit prints a local URL in the terminal, usually `http://localhost:8501`. Open it in your browser, enter your priorities and college information, then select **Get college advice**.

## Run in the terminal

The command-line version asks for your priorities and college information, then prints the best-college result as JSON:

```bash
python collegesageai.py
```

It uses the same `GOOGLE_API_KEY` and optional `GOOGLE_MODEL` settings from `.env`.

## Project files

- `UIcollegesage.py` — Streamlit interface
- `collegesageai.py` — command-line interface
- `college_advisor.py` — response schema and comparison prompt
- `requirements.txt` — Python dependencies
- `tests/` — UI behavior tests

## Notes

College names alone can produce a basic assessment from the model's general knowledge; the app does not perform a live web lookup. Fees, admissions requirements, courses, and other current details may be incomplete or out of date. Verify important information with each college.
