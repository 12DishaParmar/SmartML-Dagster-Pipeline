# SmartML – Reproducible Machine Learning Pipeline Using Dagster

## Project Overview
SmartML is a reproducible machine learning pipeline built using Dagster. It organizes the machine learning workflow into independent, connected assets, making execution, monitoring and selective reruns easier.

## Dataset
**Telco Customer Churn Dataset**

Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

- Total records: 7,043
- Features: 20 (after removing customer ID)
- Target variable: Churn

## Machine Learning Models
1. Decision Tree
2. Random Forest
3. Logistic Regression
4. Support Vector Machine (SVM)

## Dagster Pipeline Assets
The pipeline contains nine assets:

1. Raw Data
2. Cleaned Data
3. Train-Test Data
4. Decision Tree Model
5. Random Forest Model
6. Logistic Regression Model
7. SVM Model
8. Model Evaluation
9. Model Comparison

## Model Evaluation Results

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Decision Tree | 74.10% | 61.86% |
| Random Forest | 78.21% | 53.27% |
| Logistic Regression | 73.81% | 61.36% |
| SVM | 74.38% | 61.55% |

## Selective Rerun Demonstration

Dagster's persistent storage and asset selection were used to demonstrate selective execution.

- Complete pipeline execution: 8.07 seconds
- Selective rerun: 3.18 seconds
- Time saved: 4.89 seconds (60.57%)

*These timings were measured during one Google Colab execution and may vary between runs.*

## Technologies Used
- Python
- Google Colab
- Dagster
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn

## Repository Contents
- `SmartML_Dagster_Pipeline.ipynb` – Complete Colab notebook
- `smartml_pipeline.py` – Standalone Dagster pipeline
- `Dagster_Asset_Graph.png` – Dagster asset graph screenshot
- `model_metrics.csv` – Model evaluation results
- Accuracy and F1 comparison graphs

## Project Objective
To demonstrate a reproducible, organized and efficient machine learning workflow using Dagster, with dependency tracking and selective asset execution.
