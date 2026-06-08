# Health Prediction Application

Simple Streamlit app to manage patient blood test records and generate AI-powered remarks.

Features:
- Create, Read, Update, Delete patient records
- Input validation for email, date of birth, and numeric blood values
- Persistent storage using SQLite (`patients.db`)
- AI/ML integration: calls Hugging Face Inference API if `HUGGINGFACE_API_TOKEN` is set, otherwise uses a local rule-based fallback
 - AI/ML integration: calls Hugging Face Inference API if `HUGGINGFACE_API_TOKEN` is set, otherwise uses a local rule-based fallback
- Actionable suggestions: the app generates concise `suggestions` based on lab values (e.g., lifestyle changes, GP review, re-tests). If all measures are normal it returns a "normal" message.
- External stylesheet: UI styling is moved into `assets/styles.css` so styles are cleanly separated from application logic.
- CSV export: patient records can be downloaded as `patients.csv` from the dashboard.

Run locally:

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. (Optional) Set `HUGGINGFACE_API_TOKEN` in a `.env` file for better AI remarks.

3. Start the app:

```bash
streamlit run streamlit_app.py
```

Notes:
- Remove any API keys before uploading to GitHub.
- The app stores data in `patients.db` in the project folder.
