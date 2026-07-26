# Auto Email / Ticket Categorizer (Dummy Dataset)

## What this is
A lightweight NLP text classifier that routes support tickets into:
**Billing / Technical / HR / General** using **TF‑IDF + Logistic Regression**.

## Live Demo (Streamlit)
- Streamlit App: https://ticket-categorizer.streamlit.app/
- GitHub Repo: https://github.com/Dhipin1/ticket-categorizer

---

## Project structure
```txt
ticket-categorizer/
  data/
    tickets.csv
  models/
    ticket_model.joblib
  reports/
    metrics.txt
    confusion_matrix.png
  src/
    make_dummy_data.py
    train.py
    predict_cli.py
    streamlit_app.py
    utils.py
  requirements.txt
  README.md
  .gitignore