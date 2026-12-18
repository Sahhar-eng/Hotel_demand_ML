# 🏨 City Hotel Booking Demand

**CSE382 · Introduction to Machine Learning**

A machine learning project using City Hotel bookings to predict room rates, estimate cancellation risk, and discover booking segments.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-supplementary-F37626?style=flat-square&logo=jupyter&logoColor=white)

[📄 Project brief](CSE382_Project_Description_Milestones.pdf) · [📊 Clustering report](outputs/clustering/results_summary.md) · [GitHub repository](https://github.com/Sahhar-eng/Hotel_demand_ML)

[Overview](#-project-overview) · [Classification](#-classification-results) · [Clustering](#-clustering-results) · [Regression](#-regression-results) · [Quick start](#-quick-start) · [Structure](#-repository-structure) · [Team](#-team)

---

## 🧭 Project overview

The project uses **H2**, the City Hotel portion of the Hotel Booking Demand dataset. The original H2 dataset contains **79,330 bookings**. The shared EDA notebook prepares the cleaned input, and each task uses the features and data splits appropriate to its objective.

| Task | Objective | Code (main implementation) | Status |
| --- | --- | --- | --- |
| **Regression** | Predict the Average Daily Rate (`ADR`) | [`src/regression/main.py`](src/regression/main.py) · `python -m src.regression.main` | ✅ 4 models (baseline & tuned), leakage audit, and saved `hist_gradient_boosting` pipeline |
| **Classification** | Predict whether a booking will be canceled (`IsCanceled`) | [`src/classification/pipeline.py`](src/classification/pipeline.py) · `python -m src.classification.pipeline --retune` | ✅ 5+ models (baseline & tuned), PCA & LDA experiments, final test evaluation, and saved `XGBoost` pipeline |
| **Clustering** | Identify booking segments from booking attributes | [`src/clustering/pipeline.py`](src/clustering/pipeline.py) · `python -m src.clustering.pipeline` | ✅ 3 algorithms (baseline & tuned), PCA plots, dendrogram, segment profiles, and saved K-Means predictor |
| **Application** | Present predictions and model analysis through a shared interface | [`booking_app/`](booking_app/) | ✅ Integrated FastAPI booking desk & Model Analysis dashboard |

> [!NOTE]
> Notebooks in `src/Notebooks/` are supplementary walkthroughs. The runnable code is in the Python modules above and the application.

```mermaid
flowchart LR
    H2["H2 City Hotel bookings"] --> EDA["Shared EDA and cleaning"]
    EDA --> REG["Regression: predict ADR"]
    EDA --> CLS["Classification: estimate cancellation risk"]
    EDA --> CLU["Clustering: discover booking segments"]
    REG --> RV["HistGradientBoosting tuned (Test R² 0.70)"]
    CLS --> CV["XGBoost tuned + PCA/LDA (Test ROC-AUC 0.83)"]
    CLU --> CM["K-Means k=2 (Test Sil. 0.289)"]
    RV --> APP["FastAPI booking desk & analysis UI"]
    CV --> APP
    CM --> APP
```

---

## 🎯 Classification results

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

---

## 🧩 Clustering results

[`src/clustering/pipeline.py`](src/clustering/pipeline.py) groups bookings by **lead time, total nights, party size, meal plan, market segment, and customer type**. These are booking-time fields only. Cancellation, final status, and fields that change after booking are excluded. [`clustering_model.ipynb`](src/Notebooks/clustering_model.ipynb) walks through the same functions step by step.

| Step | What happens |
| --- | --- |
| Cohort | 53,275 cleaned bookings → remove 11 zero-guest bookings (guest counts only, no outcome) → **53,264** |
| Split | Seeded 70 / 15 / 15 → **37,284** train · **7,990** validation · **7,990** test |
| Features | `log1p` + standard scaling (lead time, nights), standard scaling (party size), one-hot × 1/√2 (categories) → **18 features**, fitted on train only |
| Search | **45 settings** scored on validation with Silhouette, Davies–Bouldin, and a 2% minimum cluster size |
| Selection | Highest validation silhouette → lower Davies–Bouldin → fewer clusters → baseline, fixed before seeing results |
| Test | The 6 frozen baseline and tuned settings are scored once on test |

| Algorithm | Baseline | Tuned | Baseline test silhouette | Tuned test silhouette | Tuned test Davies–Bouldin |
| --- | --- | --- | ---: | ---: | ---: |
| **K-Means** | k=4 | **k=2** | 0.211 | **0.289** | **1.399** |
| Complete-link Agglomerative (3,500-row sample) | k=4 | k=2 | 0.186 | 0.280 | 1.486 |
| MBSAS | cap 4, threshold 1.75 | no improvement (baseline kept) | 0.264 | 0.264 | 1.504 |

**Selected model: K-Means with 2 clusters**, chosen on validation silhouette among settings where every cluster holds at least 2% of bookings.

| Segment (test set) | Share | Median lead time | Median nights | Median guests | Online TA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Plan-ahead, longer stays | 67.7% | 87 days | 3 | 2 | 72% |
| 2 · Last-minute, short stays | 32.3% | 6 days | 1 | 2 | 54% |

Complete-link clustering, tuned separately, found the same split and agrees with K-Means on **87%** of test bookings.

![PCA visualization of the two selected K-Means booking segments](outputs/clustering/pca_clusters.png)

<details>
<summary>Complete-link PCA, dendrogram, cluster-count search, and experiment files</summary>

![Validation silhouette by number of clusters](outputs/clustering/cluster_count_search.png)

![PCA visualization of the complete-link booking segments](outputs/clustering/hierarchical_pca_clusters.png)

![Complete-link dendrogram with the two-cluster cut](outputs/clustering/hierarchical_dendrogram.png)

[Full clustering report](outputs/clustering/results_summary.md) · [Model comparison](outputs/clustering/model_comparison.csv) · [All grid trials](outputs/clustering/grid_search.csv) · [K-Means profiles](outputs/clustering/cluster_profiles.csv) · [Hierarchical profiles](outputs/clustering/hierarchical_cluster_profiles.csv) · [Market segment mix](outputs/clustering/market_segment_mix.png)

</details>

> [!TIP]
> `python -m src.clustering.pipeline` (about 25 s) regenerates every clustering table and figure and `artifacts/clustering/booking_segments.joblib`. The app loads that file to predict a segment for each booking. See the [loading example](outputs/clustering/results_summary.md#8-loading-the-model-in-the-application).

---

## 💰 Regression results

The [ADR regression workflow](src/regression/main.py) predicts **Average Daily Rate (`ADR`)** at booking creation using **36 engineered booking-time features** on a temporal grouped split (`54,658` train / `11,718` val / `11,746` test), excluding 6 post-booking leakage columns (`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`).

| Model | Baseline Test RMSE | Tuned Test RMSE | Tuned Test MAE | Tuned Test $R^2$ | Deployed |
| --- | ---: | ---: | ---: | ---: | :---: |
| Linear Ridge | 25.35 | 25.35 | 19.24 | 0.6123 | |
| KNN Regressor | 38.56 | 37.66 | 28.66 | 0.1444 | |
| Random Forest | 25.05 | 25.56 | 18.87 | 0.6059 | |
| **HistGradientBoosting** | 24.31 | **22.31** | **16.07** | **0.6998** | ✅ |

[Regression comparison](outputs/regression/model_comparison.csv) · [Leakage audit](outputs/regression/leakage_audit.csv) · [Metadata](artifacts/regression/metadata.json)

---

## 🚀 Quick start

From the repository root, create and use **one single virtual environment (`.venv`)** for all notebooks, training scripts, and the web application:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m booking_app.train
.\.venv\Scripts\python -m uvicorn booking_app.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the booking desk UI or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive API docs.

- `python -m booking_app.train` **loads** the saved per-task artifacts (`artifacts/regression/best_model.joblib`, `artifacts/classification/best_classifier.joblib`, `artifacts/clustering/booking_segments.joblib`) and packages them into `runtime/models.joblib` without retraining.
- Pass `--retrain` to rebuild locked classification and clustering artifacts from Python, or `--retune` to also re-run chronological CV hyperparameter tuning for classification.

### Regenerate each task

| Step | Command / entrypoint | Output |
| --- | --- | --- |
| 1 · Clean and explore H2 | [general_EDA.ipynb](src/Notebooks/general_EDA.ipynb) | Cleaned City Hotel CSV and EDA |
| 2 · Prepare classification data | [classification_feature.ipynb](src/Notebooks/classification_feature.ipynb) | Chronological splits and EDA figures |
| 3 · Regression (ADR) | `python -m src.regression.main all` · [src/regression/main.py](src/regression/main.py) | Comparison tables, figures, and `artifacts/regression/best_model.joblib` |
| 4 · Classification + PCA/LDA + export | `python -m src.classification.pipeline --retune` · walkthrough: [classification_models_and_tuning.ipynb](src/Notebooks/classification_models_and_tuning.ipynb) | Baseline vs. tuned comparisons, PCA/LDA tables, final test results, and `artifacts/classification/best_classifier.joblib` |
| 5 · Clustering | `python -m src.clustering.pipeline` · walkthrough: [clustering_model.ipynb](src/Notebooks/clustering_model.ipynb) | Comparison tables, figures, profiles, and `artifacts/clustering/booking_segments.joblib` |
| 6 · Launch web app | `.\.venv\Scripts\python -m uvicorn booking_app.api:app --host 127.0.0.1 --port 8000` | End-to-end FastAPI booking desk & model analysis dashboard |

If you are using the existing cleaned CSV and classification splits, you can open the corresponding model notebook directly. On Colab, uncomment the `git clone` cell at the top of the clustering notebook first.

---

## 📁 Repository structure

```text
Hotel_demand_ML/
├── CSE382_Project_Description_Milestones.pdf
├── ML_milestone1.pdf
├── README.md
├── requirements.txt
├── config.yaml                     # Regression pipeline configuration (root-relative paths)
├── booking_app/                    # Unified FastAPI backend + web UI (all 3 pipelines)
├── src/
│   ├── regression/                 # Task A: ADR regression CLI & modules (python -m src.regression.main)
│   ├── classification/             # Task B: classification + PCA/LDA CLI (python -m src.classification.pipeline)
│   ├── clustering/                 # Task C: clustering pipeline (python -m src.clustering.pipeline)
│   ├── preprocessing/              # Compatibility shim for target_winsorizer.joblib
│   ├── Notebooks/                  # Supplementary walkthroughs
│   │   ├── general_EDA.ipynb
│   │   ├── classification_feature.ipynb
│   │   ├── classification_models_and_tuning.ipynb
│   │   └── clustering_model.ipynb
│   └── data/                       # Single shared dataset folder (H2.csv, H2_cleaned.csv, splits)
├── outputs/
│   ├── regression/                 # Baseline vs tuned, tuning curves, leakage audit, and figures
│   ├── classification/             # Baseline vs tuned, PCA/LDA, and final test tables
│   └── clustering/                 # Report, comparison, grid search, profiles, and figures
├── artifacts/
│   ├── regression/                 # Local best_model.joblib + metadata.json (binaries excluded from ZIP)
│   ├── classification/             # Local best_classifier.joblib (excluded from ZIP)
│   └── clustering/                 # Local booking_segments.joblib (excluded from ZIP)
├── runtime/                        # Local models.joblib + SQLite DB (excluded from ZIP)
└── tests/
    ├── test_booking_flow.py        # End-to-end FastAPI HTTP integration tests
    └── test_regression_smoke.py    # Regression pipeline smoke tests
```

---

## 🔬 Evaluation and reproducibility

| Workflow | Evaluation design |
| --- | --- |
| Classification | Chronological split with train-only preprocessing, 3-fold expanding chronological CV tuning, PCA/LDA comparison, validation-only selection, and final test scoring. |
| Clustering | Seeded 70/15/15 split, train-only preprocessing, 45 settings scored on the same validation rows, a selection rule fixed in advance, and one final test scoring. Complete linkage uses a fixed sample of 3,500 training bookings. |
| Regression | Temporal grouped split (`config.yaml`), 36 booking-time features, train-only target winsorization, CV hyperparameter tuning, and held-out test metrics. |

> [!NOTE]
> The shared EDA removes zero-guest bookings only when they were *not* canceled, which uses the outcome. The clustering cohort then removes the remaining zero-guest bookings by guest count, so no zero-guest booking enters clustering, whatever its outcome. The deduplication of 25,902 exact duplicate rows (before any split) should be discussed in the Leakage Audit section of the final report.

---

## ✅ Project checklist

- [x] Shared H2 exploration and cleaning
- [x] Chronological classification splits, 5-family baseline & tuned comparisons, and held-out test evaluation
- [x] Supervised PCA and LDA dimensionality reduction experiments
- [x] Regression 4-family baseline & tuned comparisons, leakage audit, and saved pipeline
- [x] Clustering module with 3-algorithm baseline & tuned comparisons, PCA plots, dendrogram, profiles, and saved predictor
- [x] Unified FastAPI booking desk & Model Analysis application tested end-to-end

---

## 👥 Team

| Member | Project task |
| --- | --- |
| Abraam | Regression |
| Samer | Regression |
| Sahhar | Classification |
| Kero | Classification |
| Khateeb | Clustering |
| Hisham | Clustering |

## 📚 References

- [CSE382 project description and milestones](CSE382_Project_Description_Milestones.pdf)
- [Hotel Booking Demand datasets — António, Almeida, and Nunes](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
