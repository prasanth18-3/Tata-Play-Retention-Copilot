# Overview

Tata Play Subscriber Retention & Support Copilot: fictional synthetic data only. Cleans recharge exports, predicts April 2026 churn, segments subscribers, estimates conditional spend, and supports policy-grounded retention decisions. No real Tata Play policies or data are represented.

# Reproduce

Use Python 3.11 or 3.12. The ONNX embedding model downloads once. Windows PowerShell commands (on Linux/macOS activate with `source .venv/bin/activate` instead).

1. `python -m venv .venv`
2. `.venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python support.py`
9. `python rag_assistant.py`
10. `python copilot.py`
11. `python build_readme.py`

Versions: <!-- VERSIONS -->

# Part A

<!-- PART_A -->

# Part B

<!-- PART_B -->

# Part C

<!-- PART_C -->

# Part D

<!-- PART_D -->

# Limitations and Next Steps

- Synthetic data and simulated costs may not reflect real subscriber behaviour.
- Single observation window; validate on later time periods before deployment.
- Deterministic mock does not measure real LLM robustness or security.
- Priority list uses a test cohort with known outcomes; spend model is conditional on staying and may not generalise to churners.
- Retrieval threshold has a narrow calibration margin and was evaluated on the same small question set used for calibration.
- Offer history, consent, coupons and live closure requests are unavailable; human eligibility checks remain necessary.
