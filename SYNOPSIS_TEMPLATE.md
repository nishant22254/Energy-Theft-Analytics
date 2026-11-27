# PROJECT SYNOPSIS

## Title
**Electricity Theft Detection and Abnormal Consumption Analytics Using Smart Meter Data**

## Introduction
Electricity distribution systems may experience non-technical losses due to unauthorized consumption, meter tampering, billing irregularities and other discrepancies. Unusual readings can also arise from legitimate changes in demand, meter defects or communication problems. This project proposes a software-based analytics system to identify unusual consumer consumption patterns and prioritize cases for human review.

## Problem Statement
Identifying potentially suspicious electricity consumption from historical smart-meter readings is difficult because theft labels may be incomplete, theft cases may be rare, and legitimate events can also produce abnormal readings. The system must therefore aim to reduce false alarms and must not treat an anomaly as conclusive evidence of theft.

## Aim
To design and experimentally evaluate a hybrid machine-learning framework for electricity theft detection and abnormal consumption analytics using smart-meter data.

## Objectives
1. Prepare and validate a documented smart-meter dataset.
2. Extract statistical and consumption-pattern features.
3. Train supervised classification baselines.
4. Apply unsupervised anomaly detection.
5. Combine model outputs into a risk-ranking score for investigation prioritization.
6. Evaluate models using precision, recall, F1-score, PR-AUC, ROC-AUC, MCC and false-positive rate.
7. Develop a Streamlit dashboard for data review, model comparison and ranked alerts.

## Proposed Methodology
The system accepts a labelled CSV dataset. It validates the selected target and meter-reading columns, handles missing values, and derives consumer-level statistical features. Logistic Regression and Random Forest are used as supervised baselines. Isolation Forest produces an anomaly score. A hybrid score combines a supervised score and normalized anomaly score. Model performance is evaluated on a held-out test partition, and high-ranked cases are presented in a Streamlit dashboard.

## Software and Tools
- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib
- Visual Studio Code
- Git and GitHub

## Expected Output
The prototype is intended to produce model evaluation metrics, a ranked list of cases for review, visual comparisons and a dashboard. Actual performance values will be reported only after running experiments on a documented dataset.

## Scope and Limitations
This is a software-only prototype. It does not require physical smart meters or a live utility connection. Dataset labels may be noisy or incomplete, and unusual consumption does not prove theft. Results from a benchmark dataset may not generalize to every utility. Final decisions must remain with qualified human investigators.

## Conclusion
The project combines feature engineering, supervised learning, anomaly detection and dashboard-based review to support electricity theft investigation. Its usefulness must be established through reproducible experiments and transparent reporting of false positives and limitations.
