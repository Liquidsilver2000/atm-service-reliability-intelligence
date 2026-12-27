# Model card — synthetic ATM incident ranker

**Intended use:** Educational time-aware ranking and dispatch-capacity analysis on fictional telemetry.

**Inappropriate use:** Predicting actual failure, replacing inspection, or automatically dispatching service.

**Data:** Seeded sensor features and synthetic next-24-hour labels; no real equipment or service data.

**Method and evaluation:** Scaled class-weighted logistic regression trained on the earlier timestamp period; later-period ROC-AUC, average precision, and precision/recall at capacity.

**Limitations and ethics:** Scores are uncalibrated; event rates, sensor relationships, and impact weights are simulated. Real service decisions require engineering review and independently validated telemetry.
