# ATM Service Reliability & Dispatch Intelligence

A local synthetic workbench for ranking likely near-horizon service events by model score and fictional access-impact weight, subject to a limited dispatch capacity.

## Business problem and objectives

Maintenance teams must balance incident signals and member access. This demo contrasts temporal model evaluation and impact-aware queue ordering without claiming to forecast actual ATM failures.

- Generate deterministic six-hour sensor histories and next-24-hour synthetic outcomes.
- Train on earlier timestamps and score a later holdout.
- Compare average precision and ROC-AUC; report precision/recall at dispatch capacity.
- Rank the holdout by risk score multiplied by fictional impact weight.

## Technical methodology and evaluation

Standardized telemetry feeds a class-weighted logistic-regression classifier. The temporal split keeps all observations at the cutoff timestamp in the holdout. Runtime metrics use only the later synthetic period; the impact-weighted dispatch rank is a heuristic, not calibrated expected loss.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The project uses Python, pandas, NumPy, scikit-learn, Streamlit, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic ATM reliability controls, service KPIs, and representative telemetry.*

![Telemetry exploration](assets/screenshots/02_analytical_workflow.png)

*Telemetry exploration: examines the generated service-event distribution and reliability signals.*

## Repository structure

`app.py` contains controls and visualizations; `src/model.py` simulates telemetry, evaluates a temporal holdout, and ranks candidates; `tests/` covers chronology and queue capacity; `docs/` contains data, technical, model-card, and user guides.

## Installation and local execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

Use Python 3.11–3.13. All sensor records and incidents are generated locally.

## Synthetic data, limitations, and responsible use

No real ATM, telemetry, service event, or community impact is represented. A temporal holdout on synthetic data does not validate real-world reliability. Scores are not calibrated and must not trigger dispatch without inspection and human approval.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Add censoring-aware service data, calibration, cost-aware maintenance windows, and independently validated incident lead times.

Author: Sital Nayee
