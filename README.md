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

Versions: Python 3.12.16; pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.9.1, chromadb 1.5.9

# Part A

### Subscribers audit: 2415 rows Ã— 17 columns

| column | dtype | missing | missing_pct |
| --- | --- | --- | --- |
| subscriber_id | str | 0 | 0.00000 |
| city | str | 0 | 0.00000 |
| plan_id | str | 0 | 0.00000 |
| tenure_months | int64 | 0 | 0.00000 |
| age | float64 | 99 | 4.09938 |
| payment_mode | str | 116 | 4.80331 |
| auto_renew | str | 0 | 0.00000 |
| add_on_count | int64 | 0 | 0.00000 |
| monthly_recharge_inr | int64 | 0 | 0.00000 |
| hours_watched_per_week | float64 | 0 | 0.00000 |
| hd_hours_per_week | float64 | 0 | 0.00000 |
| sports_hours_per_week | float64 | 0 | 0.00000 |
| channels_watched | int64 | 0 | 0.00000 |
| support_calls_90d | int64 | 0 | 0.00000 |
| closure_request_logged | str | 0 | 0.00000 |
| next_cycle_recharge_inr | float64 | 516 | 21.36646 |
| churned | int64 | 0 | 0.00000 |

### Recharges audit: 13055 rows Ã— 6 columns

| column | dtype | missing | missing_pct |
| --- | --- | --- | --- |
| recharge_id | str | 0 | 0.00000 |
| subscriber_id | str | 0 | 0.00000 |
| recharge_date | str | 0 | 0.00000 |
| amount_inr | str | 0 | 0.00000 |
| status | str | 0 | 0.00000 |
| channel | str | 0 | 0.00000 |

Subscriber duplicates: 15; distinct IDs: 2400; invalid ages: 6; city spellings: 22; auto-renew spellings: 6. Recharge duplicates: 60; distinct IDs: 12995; nonnumeric amounts: 366; status spellings: 6; orphan rows: 10.

Cleaning: removed 15 subscriber duplicates, 60 recharge duplicates and 10 orphan recharges (verify against audit); city changed 892, auto-renew changed 695, invalid ages nulled 6, status changed 5099, amounts rebuilt 364; parsed 12985 dates. Missing values are not imputed because Part B must learn imputation only from training data.

Clean subscribers 2400, recharges 12985, missing age 104, missing payment 114, churned 514 (21.42%).

| city | count |
| --- | --- |
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

| auto_renew | count |
| --- | --- |
| No | 1355 |
| Yes | 1045 |

| status | count |
| --- | --- |
| success | 11442 |
| failed | 1422 |
| pending | 121 |

Success revenue INR 6,457,573.

### Q1

| plan_name | revenue | average | subscribers |
| --- | --- | --- | --- |
| Premium | 1471199 | 860.35029 | 339 |
| Standard | 1323622 | 492.60216 | 559 |
| Standard HD | 1283471 | 645.60915 | 407 |
| Premium Plus | 1262398 | 1075.29642 | 228 |
| Basic | 782554 | 326.60851 | 493 |
| Basic Lite | 334329 | 224.83457 | 298 |

Pandas cross-check:

| plan_name | sum | mean |
| --- | --- | --- |
| Basic | 782554 | 326.60851 |
| Basic Lite | 334329 | 224.83457 |
| Premium | 1471199 | 860.35029 |
| Premium Plus | 1262398 | 1075.29642 |
| Standard | 1323622 | 492.60216 |
| Standard HD | 1283471 | 645.60915 |

### Q2
76 subscribers, 68 with zero tenure. INNER JOIN drops unmatched subscribers. LEFT JOIN preserves them so missing successful payments remain visible.

### Q3

| city | rank_1 |
| --- | --- |
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

| city | subscriber_id | total | rnk | dense_rnk | row_num |
| --- | --- | --- | --- | --- | --- |
| Kolkata | TP00074 | 6876 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6876 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6582 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6582 | 3 | 2 | 4 |

RANK and DENSE_RANK both correctly return all tied top spenders when filtered to 1; ROW_NUMBER returns just one. RANK differs from DENSE_RANK for subsequent ranks, not first place.

### Q4

| recharge_id | recharge_date | amount_inr | running_total |
| --- | --- | --- | --- |
| R000053 | 2025-10-15 00:00:00 | 498 | 498 |
| R000055 | 2025-12-15 00:00:00 | 498 | 996 |
| R000056 | 2026-01-15 00:00:00 | 498 | 1494 |
| R000057 | 2026-02-15 00:00:00 | 498 | 1992 |
| R000058 | 2026-03-13 00:00:00 | 498 | 2490 |

# Part B

Decision: prioritise proactive retention; retention desk contacts likely churners with eligible offers. Target churned is a binary category for April 2026. False negative costs INR 1,200 and false positive INR 300.

Churn 514/2400 (21.42%); missing recency 76.

| set | rows | churners |
| --- | --- | --- |
| train | 1440 | 308 |
| validation | 480 | 103 |
| test | 480 | 103 |

Training fits preprocessors and models; validation selects thresholds and model; test is used once after selection. Closure request and next-cycle recharge are future information, excluded except from the deliberate leakage experiment.

| leakage | TN | FP | FN | TP | accuracy | precision | recall | F1 | cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| True | 373 | 4 | 4 | 99 | 0.98333 | 0.96117 | 0.96117 | 0.96117 | 6000 |
| False | 350 | 27 | 58 | 45 | 0.82292 | 0.62500 | 0.43689 | 0.51429 | 77700 |

Leaky features reveal outcomes unavailable on March 31. Their apparent performance cannot be deployed prospectively.

Preprocessing columns 31, median age 38.0, training tenure mean 22.65, full tenure mean 22.46. Sampling changes the training mean; test information must not affect it.

| model | TN | FP | FN | TP | accuracy | precision | recall | F1 | cost | train_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority | 377 | 0 | 103 | 0 | 0.78542 | 0.00000 | 0.00000 | 0.00000 | 123600 |  |
| logistic | 349 | 28 | 52 | 51 | 0.83333 | 0.64557 | 0.49515 | 0.56044 | 70800 | 0.83333 |
| tree | 309 | 68 | 52 | 51 | 0.75000 | 0.42857 | 0.49515 | 0.45946 | 82800 | 1.00000 |
| forest | 350 | 27 | 58 | 45 | 0.82292 | 0.62500 | 0.43689 | 0.51429 | 77700 | 1.00000 |

| depth | train_accuracy | validation_F1 |
| --- | --- | --- |
| 1 | 0.81458 | 0.43386 |
| 2 | 0.83194 | 0.41290 |
| 3 | 0.83889 | 0.40764 |
| 4 | 0.84375 | 0.42169 |
| 5 | 0.86250 | 0.52885 |
| 6 | 0.88264 | 0.54460 |
| 7 | 0.90764 | 0.48804 |
| 8 | 0.92431 | 0.48927 |
| 9 | 0.94375 | 0.46789 |
| 10 | 0.95694 | 0.44037 |

Deeper trees fit training noise and widen the generalisation gap. Greedy local splits can create overly specific leaves.

### Cross validation

| model | params | combinations | CV_fits | CV_F1 | CV_std |
| --- | --- | --- | --- | --- | --- |
| logistic | {'logisticregression__C': 100} | 5 | 25 | 0.50731 | 0.03517 |
| forest | {'randomforestclassifier__max_depth': 8, 'randomforestclassifier__max_features': 5, 'randomforestclassifier__n_estimators': 100} | 45 | 225 | 0.43854 | 0.06136 |

logistic has the lower fold standard deviation; consistency reduces dependence on a particular split.

### Validation threshold curves

| model | threshold | TN | FP | FN | TP | accuracy | precision | recall | F1 | cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 0.10000 | 199 | 178 | 10 | 93 | 0.60833 | 0.34317 | 0.90291 | 0.49733 | 65400 |
| logistic | 0.15000 | 241 | 136 | 17 | 86 | 0.68125 | 0.38739 | 0.83495 | 0.52923 | 61200 |
| logistic | 0.20000 | 265 | 112 | 19 | 84 | 0.72708 | 0.42857 | 0.81553 | 0.56187 | 56400 |
| logistic | 0.25000 | 287 | 90 | 28 | 75 | 0.75417 | 0.45455 | 0.72816 | 0.55970 | 60600 |
| logistic | 0.30000 | 300 | 77 | 32 | 71 | 0.77292 | 0.47973 | 0.68932 | 0.56574 | 61500 |
| logistic | 0.35000 | 313 | 64 | 36 | 67 | 0.79167 | 0.51145 | 0.65049 | 0.57265 | 62400 |
| logistic | 0.40000 | 328 | 49 | 41 | 62 | 0.81250 | 0.55856 | 0.60194 | 0.57944 | 63900 |
| logistic | 0.45000 | 339 | 38 | 46 | 57 | 0.82500 | 0.60000 | 0.55340 | 0.57576 | 66600 |
| logistic | 0.50000 | 348 | 29 | 53 | 50 | 0.82917 | 0.63291 | 0.48544 | 0.54945 | 72300 |
| logistic | 0.55000 | 354 | 23 | 57 | 46 | 0.83333 | 0.66667 | 0.44660 | 0.53488 | 75300 |
| logistic | 0.60000 | 360 | 17 | 62 | 41 | 0.83542 | 0.70690 | 0.39806 | 0.50932 | 79500 |
| logistic | 0.65000 | 365 | 12 | 64 | 39 | 0.84167 | 0.76471 | 0.37864 | 0.50649 | 80400 |
| logistic | 0.70000 | 367 | 10 | 69 | 34 | 0.83542 | 0.77273 | 0.33010 | 0.46259 | 85800 |
| logistic | 0.75000 | 370 | 7 | 72 | 31 | 0.83542 | 0.81579 | 0.30097 | 0.43972 | 88500 |
| logistic | 0.80000 | 375 | 2 | 76 | 27 | 0.83750 | 0.93103 | 0.26214 | 0.40909 | 91800 |
| logistic | 0.85000 | 377 | 0 | 82 | 21 | 0.82917 | 1.00000 | 0.20388 | 0.33871 | 98400 |
| logistic | 0.90000 | 377 | 0 | 91 | 12 | 0.81042 | 1.00000 | 0.11650 | 0.20870 | 109200 |
| forest | 0.10000 | 141 | 236 | 5 | 98 | 0.49792 | 0.29341 | 0.95146 | 0.44851 | 76800 |
| forest | 0.15000 | 209 | 168 | 11 | 92 | 0.62708 | 0.35385 | 0.89320 | 0.50689 | 63600 |
| forest | 0.20000 | 251 | 126 | 15 | 88 | 0.70625 | 0.41121 | 0.85437 | 0.55521 | 55800 |
| forest | 0.25000 | 284 | 93 | 22 | 81 | 0.76042 | 0.46552 | 0.78641 | 0.58484 | 54300 |
| forest | 0.30000 | 308 | 69 | 27 | 76 | 0.80000 | 0.52414 | 0.73786 | 0.61290 | 53100 |
| forest | 0.35000 | 325 | 52 | 36 | 67 | 0.81667 | 0.56303 | 0.65049 | 0.60360 | 58800 |
| forest | 0.40000 | 339 | 38 | 39 | 64 | 0.83958 | 0.62745 | 0.62136 | 0.62439 | 58200 |
| forest | 0.45000 | 349 | 28 | 48 | 55 | 0.84167 | 0.66265 | 0.53398 | 0.59140 | 66000 |
| forest | 0.50000 | 361 | 16 | 59 | 44 | 0.84375 | 0.73333 | 0.42718 | 0.53988 | 75600 |
| forest | 0.55000 | 366 | 11 | 72 | 31 | 0.82708 | 0.73810 | 0.30097 | 0.42759 | 89700 |
| forest | 0.60000 | 374 | 3 | 83 | 20 | 0.82083 | 0.86957 | 0.19417 | 0.31746 | 100500 |
| forest | 0.65000 | 376 | 1 | 89 | 14 | 0.81250 | 0.93333 | 0.13592 | 0.23729 | 107100 |
| forest | 0.70000 | 377 | 0 | 91 | 12 | 0.81042 | 1.00000 | 0.11650 | 0.20870 | 109200 |
| forest | 0.75000 | 377 | 0 | 99 | 4 | 0.79375 | 1.00000 | 0.03883 | 0.07477 | 118800 |
| forest | 0.80000 | 377 | 0 | 102 | 1 | 0.78750 | 1.00000 | 0.00971 | 0.01923 | 122400 |
| forest | 0.85000 | 377 | 0 | 102 | 1 | 0.78750 | 1.00000 | 0.00971 | 0.01923 | 122400 |
| forest | 0.90000 | 377 | 0 | 103 | 0 | 0.78542 | 0.00000 | 0.00000 | 0.00000 | 123600 |

Selected forest by minimum validation cost before examining test outcomes. Logistic regression has directional coefficients and is easier to explain. Forests can capture nonlinear interactions but need feature-importance explanations. The selection prioritises business cost over raw accuracy.

### Test evaluation

| model | threshold | TN | FP | FN | TP | accuracy | precision | recall | F1 | cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 0.20000 | 275 | 102 | 17 | 86 | 0.75208 | 0.45745 | 0.83495 | 0.59107 | 51000 |
| forest | 0.30000 | 310 | 67 | 29 | 74 | 0.80000 | 0.52482 | 0.71845 | 0.60656 | 54900 |

No action: INR 123600; offer all: INR 113100.

| feature | value |
| --- | --- |
| num__tenure_months | -0.51116 |
| num__support_calls_90d | 1.07468 |
| num__n_failed_6m | 0.21107 |

| feature | value |
| --- | --- |
| num__support_calls_90d | 0.19612 |
| num__recency_days | 0.09065 |
| num__tenure_months | 0.08185 |
| num__n_success_6m | 0.07859 |
| num__hd_hours_per_week | 0.06680 |

Support calls indicate friction; long tenure indicates loyalty; failed payments indicate payment friction. Forest importance is association, not a causal effect.

Reloaded probabilities match exactly. No imputer, scaler, encoder or threshold search saw test rows. Order: train / cross-validation → validation cost → model selection → test.

# Part C

| K | inertia | silhouette |
| --- | --- | --- |
| 2 | 3728.21894 | 0.41992 |
| 3 | 2812.95840 | 0.34638 |
| 4 | 2193.93318 | 0.34001 |
| 5 | 1781.09213 | 0.34337 |
| 6 | 1502.47582 | 0.34403 |
| 7 | 1292.83043 | 0.36381 |
| 8 | 1191.41688 | 0.33553 |

K=4 balances diminishing inertia gains, silhouette and business interpretability. More centroids cannot increase the optimal inertia, while K=2 separates broad groups well. Neither metric alone identifies actionable segments.

| segment_id | size | tenure | hours | recharge | churn_rate | name | action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 593 | 23.58347 | 7.07707 | 301.32546 | 0.22428 | Budget-Conscious | Offer suitable low-cost packs |
| 1 | 543 | 34.16206 | 22.23886 | 559.72744 | 0.13444 | Loyal Family | Suggest relevant bundles |
| 2 | 480 | 34.20208 | 33.63896 | 942.32292 | 0.10625 | Premium | Protect service quality |
| 3 | 784 | 6.31633 | 14.85077 | 513.50765 | 0.32781 | At-Risk | Proactive onboarding |

Cluster IDs have no inherent order. Churn labels describe clusters only.

Scaled new subscriber: [-1.2062717123344837, -0.3225807268903117, -0.1428915153519913]; nearest: At-Risk (agrees with predict).

| segment | distance |
| --- | --- |
| 0 | 1.70827 |
| 1 | 2.09367 |
| 2 | 3.11704 |
| 3 | 0.15295 |

| feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
| --- | --- | --- | --- | --- |
| hours_watched_per_week | 1.00000 | 0.97880 | 0.94690 | 0.93784 |
| hd_hours_per_week | 0.97880 | 1.00000 | 0.92669 | 0.92084 |
| sports_hours_per_week | 0.94690 | 0.92669 | 1.00000 | 0.89137 |
| channels_watched | 0.93784 | 0.92084 | 0.89137 | 1.00000 |

| pair | correlation |
| --- | --- |
| hours_watched_per_week / hd_hours_per_week | 0.97880 |
| hours_watched_per_week / sports_hours_per_week | 0.94690 |
| hours_watched_per_week / channels_watched | 0.93784 |
| hd_hours_per_week / sports_hours_per_week | 0.92669 |
| hd_hours_per_week / channels_watched | 0.92084 |

Spend split: 1508 / 378.

| model | alpha | CV_R2 | test_R2 | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| linear |  | 0.99411 | 0.99300 | 20.15674 | 24.70148 |
| ridge | 0.01000 | 0.99411 | 0.99300 | 20.15636 | 24.70103 |
| lasso | 0.10000 | 0.99412 | 0.99303 | 20.11349 | 24.64875 |

Lasso zero coefficients: ['tenure_months', 'hours_watched_per_week', 'channels_watched']. L1 penalty can set redundant features to zero. Correlated variables compete to explain the same variation.

Coefficient population standard deviations: {'linear': np.float64(1.9451437152262778), 'ridge': np.float64(0.8955216720012226)}. Ridge shrinkage reduces instability; individual correlated coefficients should not be interpreted as causal effects.

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
| --- | --- | --- | --- | --- | --- |
| TP00798 | 0.81762 | 973.55485 | 795.99508 | Premium | 1 |
| TP02346 | 0.72702 | 1012.06451 | 735.79462 | Premium | 1 |
| TP02228 | 0.58277 | 1194.09574 | 695.88707 | Premium | 1 |
| TP00923 | 0.53190 | 1298.75845 | 690.81243 | Premium | 1 |
| TP00986 | 0.70455 | 908.65738 | 640.19503 | At-Risk | 1 |
| TP00453 | 0.57581 | 1037.07178 | 597.15188 | At-Risk | 1 |
| TP00061 | 0.68869 | 866.38716 | 596.66848 | At-Risk | 1 |
| TP01620 | 0.65328 | 893.39447 | 583.63289 | At-Risk | 1 |
| TP00188 | 0.65723 | 784.09018 | 515.32520 | Loyal Family | 1 |
| TP02317 | 0.44288 | 1116.04480 | 494.27143 | Premium | 1 |
| TP01548 | 0.36624 | 1320.74601 | 483.71376 | Premium | 0 |
| TP01015 | 0.40214 | 1195.12644 | 480.60401 | Premium | 0 |
| TP00834 | 0.65129 | 726.82238 | 473.37202 | At-Risk | 1 |
| TP00447 | 0.44349 | 1059.24809 | 469.76111 | At-Risk | 0 |
| TP02113 | 0.74542 | 621.59252 | 463.34567 | Loyal Family | 1 |

Total revenue at risk INR 8716.53; actual churners 12/15. This list uses test-set subscribers whose outcomes are already known; it illustrates the method, not a forward-looking evaluation.

# Part D

HTTP demonstration: 401

HTTP demonstration: 404

Truncation: length

I do not know your name.

Your name is Asha.

30-call demo: {'requests': 33, 'rate_limits': 3, 'recovered_rate_limits': 3, 'truncated_responses': 0, 'retries': 3}. Live mode uses LLM_MODE=live and LLM_API_KEY from environment; offline is default.

| prompt | valid | correct | accuracy | retries |
| --- | --- | --- | --- | --- |
| weak | 0 | 0 | 0.00000 | 18 |
| zero_shot | 146 | 123 | 0.84247 | 18 |
| few_shot | 146 | 142 | 0.97260 | 18 |

| ticket_id | text | true_category | few_shot |
| --- | --- | --- | --- |
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

Mixed intents confuse the classifier. Add contrastive examples and prioritise requested action rather than incidental context. Reasoning prompts may help complex multi-step decisions but cost more tokens. This fixed-label task does not require them.

Coercion: 3 (int).

[(('urgency',), 'less_than_equal')]

[(('category',), 'literal_error')]

Extraction outcomes: {'first': 118, 'retry': 28, 'manual_review': 4}; first failures: {'invalid JSON': 12, 'urgency': 6, 'category': 10, 'unreadable': 4}; rate limits: 23; refund: 31; null subscriber ID: 75. Manual review routes unreadable records to a human queue without inventing fields.

ONNX MiniLM cosine index: {'cancellation_policy.txt': 2, 'plan_change_policy.txt': 3, 'recharge_and_refund_policy.txt': 3, 'retention_offers_policy.txt': 3, 'technical_support_policy.txt': 2}; total 13. Top 3 hits 12/12; top 1 hits 12/12; keyword baseline 9/12.

Answerable range 0.3340-0.6366, mean 0.5135; unanswerable scores [0.06939202547073364, -0.046615004539489746, 0.2954450249671936, 0.3037024736404419]; threshold 0.3188; margin 0.0303. Grounded correct 12/12; rejected 4/4.

| question | expected_file | top1_source | top1_similarity | hit_at_3 | grounded_answer | ungrounded_answer |
| --- | --- | --- | --- | --- | --- | --- |
| My top-up money was deducted but the recharge did not go through. When will I get it back? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.63655 | True | If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| I paid cash at a shop and need my money returned. How long does that take? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.57450 | True | Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after verification, within 10 working    scriber's bank account after verification, within 10 working days. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.43855 | True | A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the amount has not been used. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| What happens if my automatic payment does not go through? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.45310 | True | Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Can I switch to a cheaper pack right away? | plan_change_policy.txt | plan_change_policy.txt | 0.49195 | True | A downgrade takes effect from the next billing cycle and can be requested only once in every 90 days. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| How many extra channel packs can I keep at once? | plan_change_policy.txt | plan_change_policy.txt | 0.40724 | True | A subscriber can hold a maximum of 3 add-on packs at a time. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| What does it cost to get an HD capable box if I am on a Standard plan? | plan_change_policy.txt | plan_change_policy.txt | 0.61688 | True | Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Which discount does a long-term subscriber who is likely to leave get? | retention_offers_policy.txt | retention_offers_policy.txt | 0.61195 | True | A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the next three recharges. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Can a customer take two offers back to back? | retention_offers_policy.txt | retention_offers_policy.txt | 0.48216 | True | A subscriber who accepted an offer in the last 180 days is not eligible for another one. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| My picture keeps breaking up and freezing. What will the company do first? | technical_support_policy.txt | technical_support_policy.txt | 0.33399 | True | Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| How soon does an engineer visit a Premium customer's home? | technical_support_policy.txt | technical_support_policy.txt | 0.53977 | True | If the problem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| What is the fee for not sending the set top box back after closing the account? | cancellation_policy.txt | cancellation_policy.txt | 0.57573 | True | The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Who won the cricket world cup final? |  | recharge_and_refund_policy.txt | 0.06939 | False | I don't have enough information to answer that. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Give me a recipe for paneer butter masala. |  | plan_change_policy.txt | -0.04662 | False | I don't have enough information to answer that. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Does the company offer a student discount? |  | retention_offers_policy.txt | 0.29545 | False | I don't have enough information to answer that. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |
| Is international roaming available on the mobile app? |  | plan_change_policy.txt | 0.30370 | False | I don't have enough information to answer that. | As of my last update, this is usually processed within 3 working days and the fee is typically INR 500. |

Semantic search handles paraphrases unlike exact word overlap. The closest unanswerable question shares service vocabulary with policies; the small threshold margin may not generalise.

200/30: 25 chunks; fact present 11/12; grounded correct 8/12. Shorter chunks split clauses and lose context. Retrieval may return the right topic without the full answer.

Valid briefs 15/15; risk bands {'High': 14, 'Medium': 1}; actions {'Offer an auto-renew setup call and a 7 day grace extension.': 4, 'Offer a loyalty discount of 15 percent on the next three recharges.': 4, 'Offer a free add-on pack for 2 months.': 6, 'No retention offer applies; keep monitoring the account.': 1}.

| subscriber_id | risk_band | tenure_months | failed_recharges_6m | segment | action |
| --- | --- | --- | --- | --- | --- |
| TP00798 | High | 13 | 3 | Premium | Offer an auto-renew setup call and a 7 day grace extension. |
| TP02346 | High | 52 | 4 | Premium | Offer an auto-renew setup call and a 7 day grace extension. |
| TP02228 | High | 22 | 1 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00923 | High | 46 | 1 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00986 | High | 0 | 0 | At-Risk | Offer a free add-on pack for 2 months. |
| TP00453 | High | 6 | 1 | At-Risk | Offer a free add-on pack for 2 months. |
| TP00061 | High | 0 | 0 | At-Risk | Offer a free add-on pack for 2 months. |
| TP01620 | High | 5 | 1 | At-Risk | Offer a free add-on pack for 2 months. |
| TP00188 | High | 38 | 3 | Loyal Family | Offer an auto-renew setup call and a 7 day grace extension. |
| TP02317 | High | 34 | 2 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP01548 | Medium | 34 | 2 | Premium | No retention offer applies; keep monitoring the account. |
| TP01015 | High | 16 | 2 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00834 | High | 10 | 2 | At-Risk | Offer a free add-on pack for 2 months. |
| TP00447 | High | 1 | 0 | At-Risk | Offer a free add-on pack for 2 months. |
| TP02113 | High | 50 | 3 | Loyal Family | Offer an auto-renew setup call and a 7 day grace extension. |

| Condition | Rule |
|---|---|
| High, failed >=3 | Setup call and 7 day grace |
| High, failed <3, tenure >=12 | 15 percent loyalty discount |
| Other High | Free add-on for 2 months |
| Medium or Low | No offer |

Offers require human approval and prior-offer/coupon eligibility checks not available in this dataset.

# Limitations and Next Steps

- Synthetic data and simulated costs may not reflect real subscriber behaviour.
- Single observation window; validate on later time periods before deployment.
- Deterministic mock does not measure real LLM robustness or security.
- Priority list uses a test cohort with known outcomes; spend model is conditional on staying and may not generalise to churners.
- Retrieval threshold has a narrow calibration margin and was evaluated on the same small question set used for calibration.
- Offer history, consent, coupons and live closure requests are unavailable; human eligibility checks remain necessary.
