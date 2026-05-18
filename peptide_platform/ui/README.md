## UI

Run the API in one terminal:

```bash
uvicorn peptide_platform.api.main:app --reload
```

Run the UI in another terminal:

```bash
streamlit run peptide_platform/ui/app.py
```

Feedback is appended to `peptide_platform/data/feedback.jsonl`.

