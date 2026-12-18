# 🏨 City Hotel Booking Demand

**CSE382 · Introduction to Machine Learning**

A machine learning project using City Hotel bookings to predict room rates, estimate cancellation risk, and discover booking segments.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)

[📄 Project brief](CSE382_Project_Description_Milestones.pdf) · [📊 Clustering report](outputs/clustering/results_summary.md) · [GitHub repository](https://github.com/Sahhar-eng/Hotel_demand_ML)

[Overview](#project-overview) · [Classification](#classification-results) · [Clustering](#clustering-results) · [Regression](#regression) · [Quick start](#quick-start) · [Team](#team)

---

## Project overview

The project uses **H2**, the City Hotel portion of the Hotel Booking Demand dataset. The original H2 dataset contains **79,330 bookings**. The shared EDA notebook prepares the cleaned input, and each task uses the features and data splits appropriate to its objective.

| Task | Objective | Current status |
| --- | --- | --- |
| **Regression** | Predict the Average Daily Rate (`ADR`) | ✅ 4 models (baseline & tuned), leakage audit, and saved `hist_gradient_boosting` pipeline |
| **Classification** | Predict whether a booking will be canceled (`IsCanceled`) | ✅ 5+ models (baseline & tuned), PCA & LDA experiments, final test evaluation, and saved `XGBoost` pipeline |
| **Clustering** | Identify booking segments from booking attributes | ✅ Baseline and tuned experiments, PCA plots, dendrogram, and saved K-Means predictor |
| **Application** | Present predictions and model analysis through a shared interface | ✅ Integrated FastAPI booking desk & Model Analysis dashboard (`booking_app/`) |

```mermaid
flowchart LR
    H2["H2 City Hotel bookings"] --> EDA["Shared EDA and cleaning"]
    EDA --> REG["Regression: predict ADR"]
    EDA --> CLS["Classification: estimate cancellation risk"]
    EDA --> CLU["Clustering: discover booking segments"]
    REG --> RV["HistGradientBoosting tuned (Test R² 0.70)"]
    CLS --> CV["XGBoost tuned + PCA/LDA (Test ROC-AUC 0.83)"]
    CLU --> CM["K-Means k=2 + complete-link demo (Test Sil. 0.289)"]
    RV --> APP["FastAPI booking desk & analysis UI"]
    CV --> APP
    CM --> APP
```

## Classification results

The [classification workflow](src/Notebooks/classification_models_and_tuning.ipynb) and modular [booking_app/pipelines.py](booking_app/pipelines.py) predict cancellation (`IsCanceled`) at booking creation using **20 booking-time features** (11 numeric including `RequiredCarParkingSpaces` and `TotalOfSpecialRequests`, plus 9 categoricals). Numeric imputation (`median`) + `RobustScaler` and categorical imputation (`most_frequent`) + `OneHotEncoder(min_frequency=20)` are fitted strictly on training data (170 encoded dimensions).

### Chronological splits

| Split | Bookings | Booking date range | Cancellation rate |
| --- | ---: | --- | ---: |
| Training | 31,959 | 2014-10-17 → 2016-10-02 | 29.41% |
| Validation | 10,576 | 2016-10-03 → 2017-01-30 | 33.00% |
| Test | 10,740 | 2017-01-31 → 2017-08-30 | 29.35% |

[Split summary](src/data/classification_features/basic/split_summary.csv) · [Feature preparation notebook](src/Notebooks/classification_feature.ipynb) · [Full test comparison](outputs/classification/final_test_comparison.csv) · [PCA & LDA comparison](outputs/classification/pca_lda_comparison.csv)

### Baseline vs. tuned test performance (selected by validation PR-AUC)

| Model | Config | Test Accuracy | Test ROC-AUC | Test PR-AUC | Test F1 | Deployed |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| Logistic regression | Baseline / Tuned | 74.19% / 74.56% | 0.7884 / 0.7877 | 0.5857 / 0.5821 | 0.5905 / 0.5853 | |
| KNN | Baseline / Tuned | 73.88% / 74.59% | 0.7341 / 0.7461 | 0.5200 / 0.5458 | 0.5059 / 0.5135 | |
| Random Forest | Baseline / Tuned | 75.07% / 75.07% | 0.8160 / 0.8160 | 0.6164 / 0.6164 | 0.6109 / 0.6109 | |
| **XGBoost** | Baseline / **Tuned** | 75.23% / **76.17%** | 0.8272 / **0.8275** | 0.6333 / **0.6321** | 0.6330 / **0.6194** | ✅ |
| Stacking ensemble | Baseline / Tuned | 72.01% / 72.64% | 0.8212 / 0.8233 | 0.6194 / 0.6234 | 0.6254 / 0.6285 | |

### PCA & LDA dimensionality reduction (Section 9)

PCA fitted on training data compresses **170 encoded dimensions → 45 components** at **95% explained variance**; binary LDA projects to **1 discriminant component**. On validation, 1D LDA slightly improved Logistic Regression (`PR-AUC 0.6608 → 0.6634`), PCA improved KNN (`ROC-AUC 0.7907 → 0.7938`), while Random Forest and XGBoost performed best on original features.

<details>
<summary>Classification EDA figures</summary>

![Cancellation class balance in the classification workflow](src/data/classification_features/basic/plots/class_balance.png)

[Numeric cancellation rates](src/data/classification_features/basic/plots/numeric_cancellation_rates.png) · [Categorical cancellation rates](src/data/classification_features/basic/plots/categorical_cancellation_rates.png) · [Arrival-month cancellation rates](src/data/classification_features/basic/plots/arrival_month_rates.png)

</details>

## Clustering results

The [clustering notebook](src/Notebooks/clustering_model.ipynb) uses advance booking time, total nights, party size, meal plan, market segment, and customer type. It excludes cancellation and final-status fields. The search evaluated **73 configurations** using three primary algorithms and one backup.

| Algorithm | Baseline test silhouette | Tuned test silhouette | Tuned test Davies–Bouldin |
| --- | ---: | ---: | ---: |
| **K-Means** | 0.211 | **0.289** | **1.399** |
| Complete-link Agglomerative | 0.142 | 0.200 | 1.565 |
| MBSAS | 0.264 | 0.264 | 1.504 |
| Gaussian Mixture · backup | 0.044 | 0.300 | 1.343 |

**Selected primary model.** Two-cluster K-Means led among eligible primary candidates on validation silhouette. Its held-out groups had median lead times of **87 days** and **6 days**. Gaussian Mixture remains available as a backup. The six-cluster complete-link hierarchy provides a more detailed view for the demo.

![PCA visualization of the two selected K-Means booking segments](outputs/clustering/pca_clusters.png)

<details>
<summary>Complete-link PCA, dendrogram, and experiment files</summary>

![PCA visualization of the six complete-link booking segments](outputs/clustering/hierarchical_pca_clusters.png)

![Complete-link dendrogram with the six-cluster cut](outputs/clustering/hierarchical_dendrogram.png)

[Full clustering report](outputs/clustering/results_summary.md) · [Model comparison](outputs/clustering/model_comparison.csv) · [All grid trials](outputs/clustering/grid_search.csv) · [Cluster-count chart](outputs/clustering/cluster_count_search.png) · [Hierarchical cluster profiles](outputs/clustering/hierarchical_cluster_profiles.csv)

</details>

> [!TIP]
> Run the clustering notebook to generate `artifacts/clustering/booking_segments.joblib`. The application can load the fitted predictor once and pass it a booking row. See the [loading example](outputs/clustering/results_summary.md#8-load-the-fitted-model-from-the-application).

## Regression

The [ADR regression workflow](ADR_Regression/main.py) predicts **Average Daily Rate (`ADR`)** at booking creation using **36 engineered booking-time features** on a temporal grouped split (`54,658` train / `11,718` val / `11,746` test), excluding 6 post-booking leakage columns (`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`).

| Model | Baseline Test RMSE | Tuned Test RMSE | Tuned Test MAE | Tuned Test $R^2$ | Deployed |
| --- | ---: | ---: | ---: | ---: | :---: |
| Linear Ridge | 25.35 | 25.35 | 19.24 | 0.6123 | |
| KNN Regressor | 38.56 | 37.66 | 28.66 | 0.1444 | |
| Random Forest | 25.05 | 25.56 | 18.87 | 0.6059 | |
| **HistGradientBoosting** | 24.31 | **22.31** | **16.07** | **0.6998** | ✅ |

[Regression comparison](ADR_Regression/outputs/regression/model_comparison.csv) · [Leakage audit](ADR_Regression/outputs/regression/leakage_audit.csv) · [Metadata](ADR_Regression/artifacts/regression/metadata.json)

## Quick start

From the repository root, create and use **one single virtual environment (`.venv`)** for all notebooks, training scripts, and the web application:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m booking_app.train
.\.venv\Scripts\python -m uvicorn booking_app.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the booking desk UI or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive API docs.

- `python -m booking_app.train` **loads** the saved per-task artifacts (`ADR_Regression/artifacts/regression/best_model.joblib`, `artifacts/classification/best_classifier.joblib`, `artifacts/clustering/booking_segments.joblib`) and packages them into `runtime/models.joblib` without retraining.
- Pass `--retrain` to rebuild locked classification and clustering artifacts from Python, or `--retune` to also re-run chronological CV hyperparameter tuning for classification.

| Step | Notebook / Entrypoint | Output |
| --- | --- | --- |
| 1 · Clean and explore H2 | [general_EDA.ipynb](src/Notebooks/general_EDA.ipynb) | Cleaned City Hotel CSV and EDA |
| 2 · Prepare classification data | [classification_feature.ipynb](src/Notebooks/classification_feature.ipynb) | Chronological splits and EDA figures |
| 3 · Classification + PCA/LDA + export | [classification_models_and_tuning.ipynb](src/Notebooks/classification_models_and_tuning.ipynb) or `python -m booking_app.train --retune` | Baseline vs. tuned comparisons, PCA/LDA tables, final test results, and `artifacts/classification/best_classifier.joblib` |
| 4 · Regression (ADR) | [ADR_Regression/main.py](ADR_Regression/main.py) | Comparison tables, figures, and `ADR_Regression/artifacts/regression/best_model.joblib` |
| 5 · Clustering | [clustering_model.ipynb](src/Notebooks/clustering_model.ipynb) | Comparison tables, figures, profiles, and `artifacts/clustering/booking_segments.joblib` |
| 6 · Launch web app | `.\.venv\Scripts\python -m uvicorn booking_app.api:app --host 127.0.0.1 --port 8000` | End-to-end FastAPI booking desk & model analysis dashboard |

If you are using the existing cleaned CSV and classification splits, you can open the corresponding model notebook directly. For a Colab-backed clustering run, use `PROJECT_ROOT` or `CLEANED_CSV` if the data is in a different location on the remote kernel.

## Repository structure

```text
Hotel_demand_ML/
├── CSE382_Project_Description_Milestones.pdf
├── README.md
├── requirements.txt
├── ADR_Regression/                 # Task A: modular regression pipeline, outputs & artifact
├── booking_app/                    # Unified FastAPI backend + web UI (all 3 pipelines)
├── src/
│   ├── Notebooks/
│   │   ├── general_EDA.ipynb
│   │   ├── classification_feature.ipynb
│   │   ├── classification_models_and_tuning.ipynb
│   │   └── clustering_model.ipynb
│   └── data/
│       ├── raw/H2.csv
│       ├── processed_EDA/H2_cleaned.csv
│       └── classification_features/basic/
├── outputs/
│   ├── classification/             # Baseline vs tuned, PCA/LDA, and final test tables
│   └── clustering/                 # Reports, metrics, profiles, and figures
├── artifacts/
│   ├── classification/             # Local best_classifier.joblib (excluded from ZIP)
│   └── clustering/                 # Local booking_segments.joblib (excluded from ZIP)
├── runtime/                        # Local models.joblib + SQLite DB (excluded from ZIP)
└── tests/
    └── test_booking_flow.py        # End-to-end HTTP integration tests
```

## Evaluation and reproducibility

| Workflow | Evaluation design |
| --- | --- |
| Classification | Chronological split with train-only preprocessing, 3-fold expanding chronological CV tuning, PCA/LDA comparison, validation-only selection, and final test scoring. |
| Clustering | Seeded 70/15/15 split. All candidates use the same transformed features and validation rows. Complete linkage uses a fixed sample of 3,500 training bookings. |
| Regression | Temporal grouped split (`ADR_Regression/config.yaml`), 36 booking-time features, train-only target winsorization, CV hyperparameter tuning, and held-out test metrics. |

> [!NOTE]
> The shared EDA’s target-dependent zero-guest filtering and deduplication assumptions should be discussed explicitly in the Leakage Audit section of the final report.

## Project checklist

- [x] Shared H2 exploration and cleaning
- [x] Chronological classification splits, 5-family baseline & tuned comparisons, and held-out test evaluation
- [x] Supervised PCA and LDA dimensionality reduction experiments
- [x] Regression 4-family baseline & tuned comparisons, leakage audit, and saved pipeline
- [x] Clustering baseline and tuned comparisons, PCA plots, dendrogram, and saved predictor
- [x] Unified FastAPI booking desk & Model Analysis application tested end-to-end

## Team

| Member | Project task |
| --- | --- |
| Abraam | Regression |
| Samer | Regression |
| Sahhar | Classification |
| Kero | Classification |
| Khateeb | Clustering |
| Hisham | Clustering |

## References

- [CSE382 project description and milestones](CSE382_Project_Description_Milestones.pdf)
- [Hotel Booking Demand datasets — António, Almeida, and Nunes](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- [Clustering report and saved-model handoff](outputs/clustering/results_summary.md)
