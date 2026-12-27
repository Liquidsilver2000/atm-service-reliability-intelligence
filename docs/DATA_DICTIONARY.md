# Data dictionary

All fields and outcomes are synthetic.

| Field | Meaning |
|---|---|
| `atm_id` | Fictional ATM identifier |
| `event_time` | Synthetic UTC reading timestamp |
| `vibration_rms`, `temperature_c` | Simulated sensor readings |
| `cash_utilization` | Synthetic utilization ratio |
| `connectivity_loss_min`, `recent_error_count` | Simulated reliability signals |
| `service_impact_weight` | Fictional access-impact weight, not customer count |
| `incident_next_24h` | Synthetic near-horizon event label |
| `incident_risk_score` | Uncalibrated temporal-holdout score |
| `impact_weighted_priority` | Score multiplied by synthetic impact weight |
| `dispatch_rank`, `selected_for_dispatch` | Priority order and capacity selection |
