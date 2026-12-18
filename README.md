# 🏨 City Hotel Booking Demand

**CSE382 · Introduction to Machine Learning**

A machine learning project using City Hotel bookings to predict room rates, estimate cancellation risk, and discover booking segments.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-supplementary-F37626?style=flat-square&logo=jupyter&logoColor=white)

[📘 Team 50 final report](CSE382_Team50_Final_Report.pdf) · [📄 Project brief](CSE382_Project_Description_Milestones.pdf) · [📊 Clustering report](outputs/clustering/results_summary.md) · [GitHub repository](https://github.com/Sahhar-eng/Hotel_demand_ML)

[Overview](#overview) · [Quick start](#quick-start) · [Regression](#regression) · [Classification](#classification) · [Clustering](#clustering) · [Structure](#repository-structure) · [Submission](#submission) · [Team](#team)

## Overview

The booking desk takes one reservation and returns an estimated daily rate, cancellation risk and booking segment. The **Model Analysis** dashboard shows how the team compared models and selected the three used for inference.

| Task | Python implementation | Selected model | Held-out result |
| --- | --- | --- | --- |
| A · Daily rate | [Regression CLI](src/regression/main.py) | HistGradientBoosting | RMSE **22.31** on capped ADR |
| B · Cancellation | [Classification pipeline](src/classification/pipeline.py) | XGBoost | ROC-AUC **0.8309** |
| C · Booking segments | [Clustering pipeline](src/clustering/pipeline.py) | K-Means, k = 2 | Silhouette **0.289** |

```mermaid
flowchart LR
    H2["City Hotel · 79,330 rows"] --> R["ADR cleaning and regression"]
    H2 --> E["Shared cleaning · 53,275 rows"]
    E --> C["Cancellation classification"]
    E --> S["Booking segmentation · 53,264 rows"]
    R --> B["Saved models and preprocessing"]
    C --> B
    S --> B
    B --> A["FastAPI booking desk and Model Analysis"]
```

## Quick start

Run these commands in PowerShell from the repository root. The project uses Python 3.11 and one environment for training and inference. The [raw H2 data](src/data/raw/H2.csv), [cleaned CSV](src/data/processed_EDA/H2_cleaned.csv) and [classification splits](src/data/classification_features/basic/) are included.

### First run or rebuild from source

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m src.regression.main all
& $py -m src.classification.pipeline --retune
& $py -m src.clustering.pipeline
& $py -m booking_app.train
```

The three task commands run the experiments and generate fitted artifacts. [App training](booking_app/train.py) assembles them into `runtime/models.joblib`. Run it again after changing a task artifact. The app's `--retrain` option refits fixed classification and clustering settings. Use the individual task commands above for full searches.

### Start the application

```powershell
.\.venv\Scripts\python.exe -m uvicorn booking_app.api:app --host 127.0.0.1 --port 8000
```

Open the [booking desk](http://127.0.0.1:8000/) to enter a booking and inspect its three predictions. Open **Model Analysis** to compare results, or use the [API documentation](http://127.0.0.1:8000/docs). Subsequent launches use the saved bundle.

<details>
<summary>Run the regression and booking flow tests</summary>

After building the bundle, install the test dependency and run the suite.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q tests
```

</details>

---

## Regression

The [ADR pipeline](src/regression/pipeline.py) estimates Average Daily Rate at booking creation. It starts from raw H2, excludes nonpositive rates and uses a grouped time split of **54,658 training**, **11,718 validation** and **11,746 test** bookings. The [leakage audit](outputs/regression/leakage_audit.csv) explains which fields were available at prediction time.

Each cell shows **baseline / tuned**. Among tuned candidates, HistGradientBoosting had the lowest validation RMSE. Its baseline had a lower validation error than its tuned version.

| Model | Validation RMSE ↓ | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 18.5419 / 18.5288 | 25.3512 / 25.3440 | 19.2470 / 19.2377 | 0.6123 / 0.6125 |
| KNN | 28.5366 / 26.3552 | 38.5649 / 37.6597 | 29.4863 / 28.6618 | 0.1027 / 0.1443 |
| Random Forest | 17.4478 / 18.2109 | 25.0452 / 25.5577 | 18.2283 / 18.8701 | 0.6216 / 0.6059 |
| **HistGradientBoosting** | 16.9537 / 17.2785 | 24.3103 / 22.3064 | 18.2136 / 16.0715 | 0.6434 / 0.6998 |

The main evaluation caps ADR at the training set's 99.5th percentile (224.67). On [original test prices](outputs/regression/test_metrics_raw_target.csv), the same selected model scored **RMSE 24.60**, **MAE 17.22** and **R² 0.6908**.

![Regression model comparison](outputs/regression/figures/04_model_comparison.png)

<details>
<summary>Predictions, residuals and tuning evidence</summary>

![Predicted versus observed ADR](outputs/regression/figures/05_pred_vs_actual.png)
![ADR prediction residuals](outputs/regression/figures/06_residuals.png)

[Configuration](config.yaml) · [Search spaces](outputs/regression/search_spaces.csv) · [Tuning summary](outputs/regression/tuning_summary.csv) · [Full comparison](outputs/regression/model_comparison.csv)

</details>

---

## Classification

The [classification workflow](booking_app/pipelines.py) estimates cancellation risk at booking creation. The split uses estimated booking date (arrival date minus lead time). Training data supplies the medians, category frequencies, scaling and encoding.

| Split | Bookings | Booking date range | Cancellation rate |
| --- | ---: | --- | ---: |
| Training | 31,959 | 2014-10-17 → 2016-10-02 | 29.41% |
| Validation | 10,576 | 2016-10-03 → 2017-01-30 | 33.00% |
| Test | 10,740 | 2017-01-31 → 2017-08-30 | 29.35% |

The search uses three expanding chronological folds. XGBoost achieved the highest validation average precision (AP) among tuned candidates (0.7094). Baseline XGBoost reached 0.7109. Each cell below shows **baseline / tuned** on the test split.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.7419 / 0.7456 | 0.5525 / 0.5611 | 0.6342 / 0.6117 | 0.5905 / 0.5853 | 0.7884 / 0.7877 | 0.5857 / 0.5821 |
| KNN | 0.7388 / 0.7459 | 0.5687 / 0.5861 | 0.4556 / 0.4569 | 0.5059 / 0.5135 | 0.7341 / 0.7461 | 0.5200 / 0.5458 |
| Random Forest | 0.7507 / 0.7507 | 0.5635 / 0.5635 | 0.6669 / 0.6669 | 0.6109 / 0.6109 | 0.8160 / 0.8160 | 0.6164 / 0.6164 |
| **XGBoost** | 0.7575 / 0.7626 | 0.5676 / 0.5798 | 0.7300 / 0.6935 | 0.6386 / 0.6316 | 0.8314 / 0.8309 | 0.6422 / 0.6375 |
| Stacking ensemble | 0.7218 / 0.7244 | 0.5166 / 0.5197 | 0.8109 / 0.8036 | 0.6311 / 0.6312 | 0.8248 / 0.8263 | 0.6233 / 0.6268 |

At the evaluated threshold, XGBoost detected **2,186** of 3,152 cancellations. It missed 966 and flagged 1,584 bookings that stayed. The remaining 6,004 were true negatives.

![Cancellation class balance across the classification splits](src/data/classification_features/basic/plots/class_balance.png)

<details>
<summary>PCA, LDA and cancellation analysis</summary>

PCA retained **45 of 170 dimensions** to explain **95.1%** of training variance. Binary LDA gives one axis. The table compares validation AP under the same split.

| Model | Original | PCA | LDA |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.6608 | 0.6496 | **0.6634** |
| KNN | **0.6534** | 0.6517 | 0.5922 |
| Random Forest | **0.6961** | 0.6664 | 0.5760 |
| XGBoost | **0.7094** | 0.6748 | 0.6550 |

![Cancellation rates by arrival month](src/data/classification_features/basic/plots/arrival_month_rates.png)

[Split summary](src/data/classification_features/basic/split_summary.csv) · [CV summary](src/data/classification_features/model_evaluation_with_requests/basic/cv_summary.csv) · [Validation](outputs/classification/training_validation_comparison.csv) · [Test and confusion counts](outputs/classification/final_test_comparison.csv) · [PCA and LDA](outputs/classification/pca_lda_comparison.csv)

</details>

---

## Clustering

[`src/clustering/pipeline.py`](src/clustering/pipeline.py) groups bookings by **lead time, total nights, party size, meal plan, market segment, and customer type**. The analysis uses the recorded booking snapshot. Cancellation, final status, and fields that change after booking are excluded. [`clustering_model.ipynb`](src/Notebooks/clustering_model.ipynb) walks through the same functions step by step.

| Step | What happens |
| --- | --- |
| Cohort | 53,275 cleaned bookings → remove 11 zero-guest bookings (guest counts only, no outcome) → **53,264** |
| Split | Seeded 70 / 15 / 15 → **37,284** train · **7,990** validation · **7,990** test |
| Features | `log1p` + standard scaling (lead time, nights), standard scaling (party size), one-hot × 1/√2 (categories) → **18 features**, fitted on train only |
| Search | **45 settings** scored on validation with Silhouette, Davies–Bouldin, and a 2% minimum cluster size |
| Selection | Highest validation silhouette → lower Davies–Bouldin → fewer clusters → baseline on a tie |
| Test | The 6 frozen baseline and tuned settings are scored once on test |

| Algorithm | Baseline | Tuned | Baseline test silhouette | Tuned test silhouette | Tuned test Davies–Bouldin |
| --- | --- | --- | ---: | ---: | ---: |
| **K-Means** | k=4 | **k=2** | 0.211 | **0.289** | **1.399** |
| Complete-link Agglomerative (3,500-row sample) | k=4 | k=2 | 0.186 | 0.280 | 1.486 |
| MBSAS | cap 4, threshold 1.75 | no improvement (baseline kept) | 0.264 | 0.264 | 1.504 |

K-Means led on validation silhouette (0.281). Both the fitted and validation groups must meet the 2% minimum. Complete linkage uses a seeded sample to limit pairwise computation and assigns new bookings to the closest group centroid. MBSAS tied its baseline.

| App segment | Test bookings | Share | Median lead time | Median nights | Median guests |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Advance bookings, longer stays | 5,408 | 67.7% | 87 days | 3 | 2 |
| 2 · Short-notice, short stays | 2,582 | 32.3% | 6 days | 1 | 2 |

![K-Means segments projected onto two PCA axes](outputs/clustering/pca_clusters.png)

The two axes show 66.2% of training variance. Clustering uses all 18 transformed features.

<details>
<summary>Complete-link PCA, dendrogram, cluster-count search, and experiment files</summary>

![Validation silhouette by number of clusters](outputs/clustering/cluster_count_search.png)

![PCA visualization of the complete-link booking segments](outputs/clustering/hierarchical_pca_clusters.png)

![Complete-link dendrogram with the two-cluster cut](outputs/clustering/hierarchical_dendrogram.png)

[Full clustering report](outputs/clustering/results_summary.md) · [Model comparison](outputs/clustering/model_comparison.csv) · [All grid trials](outputs/clustering/grid_search.csv) · [K-Means profiles](outputs/clustering/cluster_profiles.csv) · [Hierarchical profiles](outputs/clustering/hierarchical_cluster_profiles.csv) · [Market segment mix](outputs/clustering/market_segment_mix.png)

</details>

---

## Repository structure

```text
Hotel_demand_ML/
├── README.md
├── CSE382_Team50_Final_Report.pdf
├── requirements.txt
├── config.yaml                 # Regression configuration
├── booking_app/                # API, training, shared pipelines and web UI
├── src/
│   ├── data/                   # H2, cleaned data and classification splits
│   ├── preprocessing/
│   ├── regression/
│   ├── classification/
│   ├── clustering/
│   └── Notebooks/              # Supplementary exploration and walkthroughs
├── outputs/                    # Tables and figures by task
├── artifacts/                  # Locally fitted models by task
├── runtime/                    # Unified bundle and booking history
└── tests/                      # Regression smoke tests and HTTP booking flow
```

[Shared EDA](src/Notebooks/general_EDA.ipynb) · [Classification features](src/Notebooks/classification_feature.ipynb) · [Classification experiments](src/Notebooks/classification_models_and_tuning.ipynb) · [Clustering walkthrough](src/Notebooks/clustering_model.ipynb)

### Leakage and reproducibility

The shared cleaning step removes duplicates and uses cancellation status when filtering zero-guest bookings. This changes the classification population. Clustering excludes all remaining zero-guest records regardless of outcome. Its profiles describe the cleaned cohort. Regression uses its own cleaning rules on raw H2.

Rebuild all tasks in the same environment. Package versions can affect scores and serialized model compatibility. The saved classification and clustering metadata record scikit-learn 1.9.1.

## Submission

- [GitHub repository and commit history](https://github.com/Sahhar-eng/Hotel_demand_ML)
- Submitted commit SHA — **pending final submission**. Copy the full output of `git rev-parse HEAD` into the ZIP copy of this README after the final commit.
- Include source, configuration, dependencies, the [final report](CSE382_Team50_Final_Report.pdf), result tables and figures.
- Keep fitted artifacts locally for the live demo. Exclude all fitted models and pipelines, including `runtime/models.joblib`, from the ZIP. Omit local environments and booking history.

## Team

**Team 50**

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
