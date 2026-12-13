# City Hotel booking segmentation

**CSE382 Task C clustering report**

## Executive summary

The experiment segments cleaned City Hotel (H2) bookings using planning lead time, stay length, party size, and selected booking categories. K-Means, complete-link Agglomerative Clustering, and MBSAS are the three primary models. Gaussian Mixture is an optional fourth model. A 73-configuration unsupervised grid produced one baseline and one tuned result per family.

**Complete linkage is the better hierarchical method for this demonstration.** Its selected cut produces six groups with practical sizes. In the earlier single-link experiment, the best-scoring cut put only two of 7,990 validation bookings in its smaller group. **Two-cluster K-Means remains the selected model for application inference.** It had the highest validation silhouette among eligible primary models and produced two interpretable groups with median lead times of 87 and 6 days.

## 1. Data, cohort, and leakage audit

The team’s `H2_cleaned.csv` contains 53,275 rows and 30 source columns. It is the preprocessed City Hotel file. The experiment removes 11 zero-guest records using only `Adults`, `Children`, and `Babies`, leaving 53,264 records. Zero-night records stay in the cohort because the recorded value alone does not distinguish a valid zero-night booking from an error. The cleaned input has no exact duplicate rows. The source preprocessing excluded some records, including duplicates and a zero-guest subset filtered by cancellation status. This experiment applies one guest-count rule to the remaining records and uses the cleaned cohort as its population. Its cluster proportions describe that cohort.

| Feature used by clustering | Source fields | Reason |
| --- | --- | --- |
| Lead time | `LeadTime` | Days of advance planning |
| Total booked nights | `StaysInWeekendNights` + `StaysInWeekNights` | Trip length in a single coordinate |
| Party size | `Adults` + `Children` + `Babies` | Group size without giving rare child and infant counts separate scaled coordinates |
| Meal | `Meal` | Booking meal package |
| Market segment | `MarketSegment` | Booking business channel |
| Customer type | `CustomerType` | Commercial booking category |

The analysis point is the recorded booking snapshot. The study excludes `IsCanceled`, `ReservationStatus`, and `ReservationStatusDate` because they encode outcomes. It also excludes potentially later fields such as assigned room, booking changes, and waiting-list days. ADR, IDs, geography, and calendar fields are outside the chosen behavioral representation. The available snapshot cannot reconstruct how every field looked at the instant of initial reservation. The search, size eligibility, cluster descriptions, and model choice use no cancellation or final-status labels.

## 2. Reproducible experimental protocol

The seeded 70/15/15 split produced **37,284 training**, **7,990 validation**, and **7,990 test** bookings. All four families use the same partitions and input representation. The training set fits median numeric imputation, mode categorical imputation, one-hot encoding, and standard scaling. `log1p` compresses the training distributions of lead time and stay length before scaling. Party size is standardized on its original scale. The categorical block has a weight of `1/√2`, so two different known categories within one source field contribute a squared distance of one. The final design has **18 features**.

K-Means, MBSAS, and Gaussian Mixture fit all 37,284 training rows. Agglomerative Clustering builds one tree from a fixed random sample of **3,500 training rows** without replacement. Pairwise hierarchical computation grows quadratically. Reusing a single tree for the seven cuts keeps the search practical. For a held-out booking, the complete-link assignment measures the distance to the farthest fixed training member of each cluster and chooses the cluster with the smallest such distance.

Each candidate assigns every booking in the validation partition. Silhouette and Davies–Bouldin use an identical seeded sample of 2,500 bookings per partition for every family. Higher silhouette indicates that bookings tend to be closer to their own group than to their nearest alternative group. Lower Davies–Bouldin indicates lower within-cluster scatter relative to between-cluster separation. Minimum cluster share uses all validation assignments.

Deployment requires convergence where applicable, defined metrics, and at least **2% of validation bookings in every fitted cluster**. Eligible candidates are ranked by highest validation silhouette, then lowest Davies–Bouldin, then fewer clusters. The threshold discourages outlier-only segments for this business use. It can exclude genuine small niches. The frozen eight configurations are scored on the test set after validation selection. The earlier experiment already reported scores on the same historical holdout, so the revised results give a consistent held-out comparison. A fresh later cohort would be needed to measure drift or independently confirm the revision.

## 3. Search spaces and results

| Algorithm | Baseline | Grid | Trials |
| --- | --- | --- | ---: |
| K-Means | 4 clusters, 10 initializations | 2–8 clusters × 10 or 20 initializations | 14 |
| Complete-link Agglomerative | 4 clusters | 2–8 clusters on the complete-link tree | 7 |
| MBSAS | Cap 4, threshold 1.75 | Caps 3, 4, 6, 8 × thresholds 0.75, 1.25, 1.75, 2.25, 2.75, 3.25 | 24 |
| Gaussian Mixture (backup) | 4 components, diagonal covariance, regularization 0.001 | 2–8 components × diagonal or tied covariance × regularization 0.001 or 0.01 | 28 |

K-Means iterates centroid assignment and updates. MBSAS uses a two-pass sequential method. The first pass opens centers using the threshold and cluster cap. The second pass assigns deferred points and updates their centers. It uses a fixed training order because results depend on presentation order. Gaussian Mixture uses expectation–maximization and assigns each booking to its highest-probability component. These methods have no learning-rate setting or scheduler.

| Family | Configuration | Parameters | Val. silhouette ↑ | Val. DB ↓ | Test silhouette ↑ | Test DB ↓ | Fit (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| K-Means | Baseline | 4 clusters, 10 initializations | 0.212 | 1.450 | 0.211 | 1.464 | 0.311 |
| K-Means | **Tuned (selected)** | 2 clusters, 10 initializations | 0.281 | 1.444 | 0.289 | 1.399 | 0.302 |
| Agglomerative | Baseline | 4 clusters, complete linkage | 0.140 | 1.577 | 0.142 | 1.552 | 1.108 |
| Agglomerative | Tuned | 6 clusters, complete linkage | 0.201 | 1.539 | 0.200 | 1.565 | 1.051 |
| MBSAS | Baseline | Cap 4, threshold 1.75 | 0.258 | 1.547 | 0.264 | 1.504 | 1.347 |
| MBSAS | Tuned | Cap 4, threshold 1.25 | 0.258 | 1.547 | 0.264 | 1.504 | 0.784 |
| Gaussian Mixture | Baseline | 4 components, diag, 0.001 regularization | 0.047 | 3.236 | 0.044 | 3.351 | 1.236 |
| Gaussian Mixture | Tuned | 2 components, tied, 0.01 regularization | 0.301 | 1.354 | 0.300 | 1.343 | 1.011 |

K-Means improved from **0.211 to 0.289** on test silhouette while lowering test Davies–Bouldin from **1.464 to 1.399**. Complete linkage improved test silhouette from **0.142 to 0.200**. Its test Davies–Bouldin rose from **1.552 to 1.565**, so the two metrics capture different aspects of the four- and six-group partitions. MBSAS found a different threshold with the same resulting scores. Gaussian Mixture improved substantially with two tied components and remains an optional backup under the designated model roles.

This measured run took **126.4 seconds for the grid search** in the local Python environment. The per-fit durations in the table measure the fit itself, including the tree construction cost for each reported hierarchical configuration. During the search the tree was built once, so adding the hierarchical fit times across all cuts would overcount actual work. Grid search also includes validation assignments and metric calculations. Timing depends on the kernel and its CPU resources. [All trials](grid_search.csv) · [Full comparison](model_comparison.csv) · [Environment and feature metadata](selected_model.json)

## 4. Why the demo uses complete linkage

Single linkage measures the closest pair across two groups. A chain of nearby bookings can connect a large range of booking profiles, leaving a few isolated records at the tree cut. Complete linkage uses the farthest pair across groups, which favors merges with smaller overall diameter. The earlier linkage check held the training representatives, feature representation, validation rows, and search range fixed.

| Historical linkage check on the same validation split | Best cut reported | Validation silhouette | Validation Davies–Bouldin | Smallest validation group | Cuts meeting the size floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single linkage, highest measurable silhouette | 2 | 0.341 | 0.488 | 2 / 7,990 (0.025%) | 0 / 7 |
| Complete linkage, best eligible silhouette | 6 | 0.201 | 1.539 | 317 / 7,990 (3.97%) | 6 / 7 |

Single linkage leads on both raw internal scores in that comparison. Its two-cluster cut effectively isolates rare observations. Complete linkage is the better fit for demonstrating several usable booking segments. The six-cluster tree makes that outcome visible. The test cluster sizes below support the description. The linkage decision itself uses validation evidence.

![Complete-link dendrogram showing the six-cluster cut](hierarchical_dendrogram.png)

## 5. Interpret the booking segments

The two PCA axes explain **41.5% and 24.6%** of training variation, or **66.2%** jointly. PCA was fitted on the training representation for visualizing the same test sample in both views. The models and score calculations use all 18 transformed features, so plot overlap can coexist with meaningful differences in the full space.

### Complete-link demo groups

| Cluster | Test bookings | Share | Median lead time | Median nights | Median guests | Descriptive label |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 3,254 | 40.7% | 96 days | 3 | 2 | Advance, standard-length stays |
| 1 | 389 | 4.9% | 12 days | 1 | 3 | Short-notice, one-night larger parties |
| 2 | 1,231 | 15.4% | 7 days | 3 | 2 | Short-notice, multi-night stays |
| 3 | 1,004 | 12.6% | 92 days | 3 | 3 | Advance, larger parties |
| 4 | 488 | 6.1% | 99 days | 7 | 2 | Advance, week-long stays |
| 5 | 1,624 | 20.3% | 14 days | 1 | 2 | Near-term, one-night stays |

Lead time separates advance and near-term groups. Stay length separates one-night bookings from the seven-night group, and party size helps distinguish two-guest and larger-party groups. Breakfast, Online TA, and Transient are the most common categories in each of these six groups. Their shares differ, so the labels emphasize the numeric contrasts. For example, Online TA accounts for about 80% of advance larger-party bookings and 55% of short-notice multi-night bookings. [Complete-link PCA](hierarchical_pca_clusters.png) · [Complete-link profiles](hierarchical_cluster_profiles.csv)

### Selected K-Means application groups

| Cluster | Test bookings | Share | Median lead time | Median nights | Median guests | Online TA share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 · Advance bookings, longer stays | 5,408 | 67.7% | 87 days | 3 | 2 | 72.0% |
| 1 · Short-notice, short stays | 2,582 | 32.3% | 6 days | 1 | 2 | 53.6% |

The application groups express a broad planning-horizon split. The complete-link groups add detail for discussion about trip length and party size. These profiles describe historical booking behavior. Establishing customer intent or the effect of a pricing or marketing action would require additional evidence. Cluster IDs identify groups within the fitted model that generated them. [K-Means PCA](pca_clusters.png) · [K-Means profiles](cluster_profiles.csv) · [Full category composition](category_composition.csv) · [Cluster-count search](cluster_count_search.png)

## 6. Reproduction, deployment, and demo sequence

1. Open `src/Notebooks/clustering_model.ipynb` and run all cells. The notebook finds the cleaned CSV relative to the project root and prints the resolved paths. On Colab, `PROJECT_ROOT` and `CLEANED_CSV` can point to remote storage.
2. Show `model_comparison.csv` and explain the validation size floor. Open the complete-link dendrogram, point out the six-cluster cut, and show the PCA view and profile table for those groups.
3. Show the two-cluster K-Means profiles and the prediction from reloading `artifacts/clustering/booking_segments.joblib`. The bundle contains the fitted model, preprocessor, PCA, and metadata. Keep it locally for the demo and omit the fitted binary from the submission ZIP.
4. To demonstrate the backup separately, set `USE_GAUSSIAN_BACKUP = True` in the notebook. Backup outputs and the fitted backup use separate paths. Use the recorded scikit-learn version in the GUI environment when loading an artifact.

[Self-contained notebook](../../src/Notebooks/clustering_model.ipynb) · [CSE382 project brief](../../CSE382_Project_Description_Milestones.pdf)


## 7. Clustering requirements checklist

| CSE382 requirement | Evidence in the clustering deliverable |
| --- | --- |
| City Hotel data and justified, outcome-free input selection | Cleaned H2 cohort plus the source-field and leakage audit in Section 1 |
| EDA, categorical encoding, numeric transformation, datasets and leakage | Schema/range summaries and training-only histograms in the notebook. Reproducible train/validation/test split and fitted transformations in Section 2 |
| Three or more clustering families, baseline and tuned for each | Three primary families plus one backup. Eight rows in Section 3 and `model_comparison.csv` |
| Systematic unsupervised tuning and a justified number of groups | 73 deterministic grid configurations. Shared silhouette and Davies–Bouldin metrics plus the minimum-size check. 73 trials have the recorded convergence status set to true |
| PCA visualization, hierarchy dendrogram, and meaningful cluster profiles | Two separately labeled PCA views, one dendrogram, and booking profiles in Section 5 |
| Reusable local model and preprocessing artifacts | `booking_segments.joblib` with the fitted feature transformations, PCA, model, and directly callable app predictor |
| Application presents clustering analysis and selected model information | The report files and predictor are available for integration. The checkout contains no team application to verify this UI end to end |

The assignment asks for a PCA-based or otherwise justified two-dimensional clustering visualization. Both scatter plots are ordinary PCA views of the same bookings, with different cluster assignments as colors. The separate PCA/LDA comparisons for supervised learning belong to the team's regression and classification work.

## 8. Load the fitted model from the application

The bundle is **16,244 bytes**. A local smoke check loaded it once in about **1291.8 ms** after library imports and measured a median of **11.7 ms** for 25 warm single-booking predictions. The numbers describe one local run. The notebook also compared the saved predictor with the original model on 100 held-out bookings and verified identical cluster IDs.

```python
from pathlib import Path

import joblib
import pandas as pd

bundle = joblib.load(Path("artifacts/clustering/booking_segments.joblib"))
predictor = bundle["predictor"]

def assign_booking(form_values):
    row = pd.DataFrame([form_values], columns=bundle["metadata"]["raw_columns"])
    return int(predictor.predict(row)[0])
```

Load the joblib file once at application startup and reuse `predictor` for requests. The app form supplies finite, nonnegative numeric booking values and a positive party size. Known choices for the three category fields are recorded in `metadata["category_options"]`. Match the scikit-learn version recorded in `selected_model.json` for deserialization. The `predictor` keyword above is available for the verified K-Means artifact and the optional scikit-learn mixture. The standalone notebook also contains the assignment helper for the sequential and hierarchical alternatives.

For the application’s clustering view, display the selected family and settings from `selected_model.json`, the comparison rows from `model_comparison.csv`, and the resulting booking segments from `cluster_profiles.csv`. The complete-link PCA and dendrogram are available as separate demo plots. Generate another local bundle by running the notebook when needed for the live demo. The course submission ZIP includes the code and results and excludes fitted binary artifacts.
