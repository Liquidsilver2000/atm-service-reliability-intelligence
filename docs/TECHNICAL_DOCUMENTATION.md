# Technical documentation

Seeded telemetry records are generated for each fictional ATM at six-hour intervals. Rows are sorted by timestamp; all rows at the cutoff timestamp are held for the later period. A scaled, class-weighted logistic regression is fitted only on earlier observations and scores the holdout. The dispatch ranking is model score multiplied by a synthetic access-impact weight. Holdout ROC-AUC, average precision, and precision/recall at the dispatch-slot count are computed at runtime.

The rank is not a calibrated expected-loss value. Tests validate chronological holdout boundaries, reproducibility, and slot limits. Install `requirements-dev.txt`, run `pytest -q`, and start with `streamlit run app.py`.
