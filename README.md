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
| **Regression** | Predict the Average Daily Rate (`ADR`) | ⏳ Results pending |
| **Classification** | Predict whether a booking will be canceled (`IsCanceled`) | ✅ Logistic regression baseline evaluated · ⏳ Tuned model comparisons pending |
| **Clustering** | Identify booking segments from booking attributes | ✅ Baseline and tuned experiments, PCA plots, dendrogram, and saved predictor |
| **Application** | Present predictions and clustering analysis through a shared interface | ⏳ Integrated demo pending |

```mermaid
flowchart LR
    H2["H2 City Hotel bookings"] --> EDA["Shared EDA and cleaning"]
    EDA --> REG["Regression: predict ADR"]
    EDA --> CLS["Classification: estimate cancellation risk"]
    EDA --> CLU["Clustering: discover booking segments"]
    REG --> RV["Regression comparison pending"]
    CLS --> CV["Logistic regression baseline"]
    CLU --> CM["Model comparison and saved K-Means predictor"]
    RV --> APP["Team application"]
    CV --> APP
    CM --> APP
```

## Classification results

The [classification workflow](src/Notebooks/classification_model.ipynb) predicts cancellation at booking creation. The current baseline is **logistic regression** with 20 source features. Its pipeline fits numeric imputation, standard scaling, categorical imputation, and one-hot encoding on the training partition. The input includes fields such as lead time, booking channel, and previous booking history. `source_row_id` is used to check split integrity.

### Chronological splits

| Split | Bookings | Cancellation rate |
| --- | ---: | ---: |
| Training | 26,375 | 26.40% |
| Validation | 4,157 | 25.43% |
| Historical test | 10,740 | 29.35% |

[Split summary](src/data/classification_features/basic/split_summary.csv) · [Feature preparation notebook](src/Notebooks/classification_feature.ipynb)

### Logistic regression baseline

Precision, recall, and F1 use a **0.50** cancellation threshold. ROC-AUC and average precision use the predicted probabilities.

| Split | Accuracy | ROC-AUC | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 76.37% | 0.7934 | 0.5666 | 0.6098 | 0.2911 | 0.3941 |
| **Validation** | **75.46%** | **0.7465** | **0.4944** | **0.5580** | **0.1684** | **0.2587** |
| Historical test | 71.37% | 0.7400 | 0.5041 | 0.5254 | 0.2525 | 0.3411 |

**Main finding.** The baseline correctly flagged **178 of 1,057** actual cancellations on validation. The low recall at the current threshold makes recall and precision important when comparing the next models.

> [!NOTE]
> The historical test cohort was inspected in an earlier experiment. Its scores are reported for context. The final comparison will use a fresh future holdout once inputs, hyperparameters, and the classification threshold are fixed.

<details>
<summary>Validation confusion matrix and EDA figures</summary>

| Actual class | Predicted not canceled | Predicted canceled |
| --- | ---: | ---: |
| Not canceled | 2,959 | 141 |
| Canceled | 879 | 178 |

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

The regression task predicts the **Average Daily Rate (`ADR`)** for a City Hotel booking. The baseline and tuned comparison will be added after the regression results are reviewed.

| Results to publish | Status |
| --- | --- |
| Features and prediction point | Pending |
| Baseline and tuned model comparison | Pending |
| Held-out MAE, RMSE, and $R^2$ | Pending |
| Selected model and fitted artifact | Pending |

## Quick start

From a Python environment opened at the repository root, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Open the notebooks in Jupyter or VS Code and run the cells in order.

| Step | Notebook | Output |
| --- | --- | --- |
| 1 · Clean and explore H2 | [general_EDA.ipynb](src/Notebooks/general_EDA.ipynb) | Cleaned City Hotel CSV and EDA |
| 2 · Prepare classification data | [classification_feature.ipynb](src/Notebooks/classification_feature.ipynb) | Chronological splits and EDA figures |
| 3 · Run the classification baseline | [classification_model.ipynb](src/Notebooks/classification_model.ipynb) | Training loss, validation metrics, and confusion matrix |
| 4 · Run the clustering experiment | [clustering_model.ipynb](src/Notebooks/clustering_model.ipynb) | Comparison tables, figures, profiles, and fitted model bundle |

If you are using the existing cleaned CSV and classification splits, you can open the corresponding model notebook directly. For a Colab-backed clustering run, use `PROJECT_ROOT` or `CLEANED_CSV` if the data is in a different location on the remote kernel.

## Repository structure

```text
Hotel_demand_ML/
├── CSE382_Project_Description_Milestones.pdf
├── README.md
├── requirements.txt
├── src/
│   ├── Notebooks/
│   │   ├── general_EDA.ipynb
│   │   ├── classification_feature.ipynb
│   │   ├── classification_model.ipynb
│   │   └── clustering_model.ipynb
│   └── data/
│       ├── raw/H2.csv
│       ├── processed_EDA/H2_cleaned.csv
│       └── classification_features/basic/
├── outputs/
│   └── clustering/                 # Reports, metrics, profiles, and figures
└── artifacts/
    └── clustering/                 # Fitted bundle generated locally
```

## Evaluation and reproducibility

| Workflow | Evaluation design |
| --- | --- |
| Classification | Chronological split with train-only preprocessing. Use validation for later model and threshold selection. |
| Clustering | Seeded train, validation, and test split. All candidates use the same transformed features and validation rows. Complete linkage uses a fixed sample of 3,500 training bookings. |
| Regression | Document the prediction point, feature eligibility, tuning procedure, and held-out results when the experiments are published. |

> [!NOTE]
> The shared EDA’s target-dependent zero-guest filtering and deduplication assumptions still need review. The clustering report documents how the clustering cohort handles the remaining zero-guest bookings and which fields were excluded to limit leakage.

## Project checklist

- [x] Shared H2 exploration and cleaning
- [x] Chronological classification splits and initial logistic regression evaluation
- [x] Clustering baseline and tuned comparisons, PCA plots, and dendrogram
- [x] Saved clustering predictor and reload verification
- [ ] Final classification comparisons and fresh holdout evaluation
- [ ] Regression model comparisons and final results
- [ ] Supervised PCA and LDA comparisons
- [ ] Integrated application and final demo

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
