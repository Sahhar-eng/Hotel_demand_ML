# City Hotel booking segmentation

**CSE382 Task C clustering report**

## Summary

We grouped cleaned City Hotel (H2) bookings using lead time, stay length, party size, meal, market segment and customer type. No outcome (such as `IsCanceled`) is used anywhere. Three algorithms were compared, each in a baseline and a tuned setting: **K-Means**, **complete-link Agglomerative Clustering** and **MBSAS**. A 45-setting grid was scored on a validation set, and the six frozen settings were scored once on a test set.

**The selected model is K-Means with 2 clusters** (test silhouette 0.289, Davies–Bouldin 1.399). It splits bookings into *plan-ahead, longer stays* (median 87 days' notice, 3 nights) and *last-minute, short stays* (median 6 days, 1 night). Complete-link clustering, tuned separately, also chose 2 groups and agrees with K-Means on 87% of test bookings.

## 1. Data, cohort and leakage audit

`src/data/processed_EDA/H2_cleaned.csv` (53,275 rows, 30 columns) is produced from the raw `H2.csv` (79,330 rows) by `src/Notebooks/general_EDA.ipynb`. That cleaning removed 25,902 exact duplicate rows, rows with a missing `Children` or `Country`, one ADR outlier, and zero-guest bookings that were not canceled. This experiment then removes the remaining 11 zero-guest bookings using guest counts only. Together the two steps remove every zero-guest booking, whatever its outcome, so the final cohort does not depend on `IsCanceled`. The cohort has **53,264 bookings**. Duplicates were removed before splitting, so the same booking cannot appear in both training and test. The segments therefore describe unique booking records. Duplicates were mostly group or canceled bookings (the cancel rate falls from 41.7% to 30.1%), so group-style bookings are less represented than in the raw file.

| Feature used | Source fields | Reason |
| --- | --- | --- |
| Lead time | `LeadTime` | Days of advance planning |
| Total nights | `StaysInWeekendNights` + `StaysInWeekNights` | Trip length as one number |
| Party size | `Adults` + `Children` + `Babies` | Group size as one number (children and babies are rare) |
| Meal | `Meal` | Package booked |
| Market segment | `MarketSegment` | Sales channel |
| Customer type | `CustomerType` | Commercial booking type |

**Leakage risks and how they are handled**

- **Outcome fields are excluded.** `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` record what happened in the end.
- **Fields that can change after booking are excluded.** `AssignedRoomType`, `BookingChanges` and `DaysInWaitingList` may be updated later.
- **Other fields are outside the representation.** IDs, country, ADR and arrival dates do not describe booking behaviour, which is what we want to segment.
- **Everything that learns from data uses training rows only.** That covers the imputers, the log-and-scale steps, the one-hot categories and PCA.
- **Each set has one job.** Settings are chosen on validation only. The test set is used once, after the choice is fixed.

## 2. Experimental protocol

- **Split.** A seeded (`random_state=42`) 70/15/15 split gives **37,284 training**, **7,990 validation** and **7,990 test** bookings.
- **Transforms.** `log1p` and then standard scaling for lead time and nights (both are strongly right-skewed). Standard scaling for party size.
- **Categories.** One-hot encoding with weight `1/√2`, so a different category adds 1 to the squared distance, the same as one standard deviation in a numeric feature. The result is **18 features**.
- **Sample sizes.** K-Means and MBSAS fit all 37,284 training rows. Agglomerative clustering compares every pair of rows, so it fits a seeded sample of **3,500 training rows**. New bookings go to the nearest cluster centroid (the mean of the cluster's members).
- **Metrics.** Silhouette (higher is better) and Davies–Bouldin (lower is better) are computed on the same seeded 2,500 bookings for every setting.
- **Size rule.** Each cluster must hold at least **2%** of the validation bookings *and* of the rows the model was fitted on.
- **Selection rule.** Among settings that converge and pass the size rule, take the highest validation silhouette. Ties go to lower Davies–Bouldin, then fewer clusters, then the baseline.

## 3. Search spaces and results

| Algorithm | Baseline | Grid | Trials |
| --- | --- | --- | ---: |
| K-Means | 4 clusters, 10 initialisations | 2–8 clusters × 10 or 20 initialisations | 14 |
| Complete-link Agglomerative | 4 clusters | 2–8 clusters | 7 |
| MBSAS | cap 4, threshold 1.75 | caps 3, 4, 6, 8 × thresholds 0.75–3.25 (step 0.5) | 24 |

| Family | Configuration | Parameters | Val. silhouette ↑ | Val. DB ↓ | Test silhouette ↑ | Test DB ↓ | Fit (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| K-Means | Baseline | 4 clusters, 10 inits | 0.212 | 1.450 | 0.211 | 1.464 | 0.21 |
| K-Means | **Tuned (selected)** | 2 clusters, 10 inits | 0.281 | 1.444 | 0.289 | 1.399 | 0.26 |
| Agglomerative | Baseline | 4 clusters | 0.180 | 1.439 | 0.186 | 1.438 | 0.21 |
| Agglomerative | Tuned | 2 clusters | 0.274 | 1.564 | 0.280 | 1.486 | 0.37 |
| MBSAS | Baseline | cap 4, threshold 1.75 | 0.258 | 1.547 | 0.264 | 1.504 | 0.64 |
| MBSAS | Tuned | cap 4, threshold 1.75 | 0.258 | 1.547 | 0.264 | 1.504 | 0.64 |

**What the results show**

- **K-Means:** tuning raised test silhouette from 0.211 to 0.289 and lowered Davies–Bouldin from 1.464 to 1.399.
- **Agglomerative:** tuning raised silhouette from 0.186 to 0.280, while Davies–Bouldin rose slightly. The two metrics measure different things.
- **MBSAS:** no grid setting beat the baseline. Thresholds 1.25–2.75 all give the same partition, because the cap of 4 clusters is reached early in the first pass. The tie rule therefore keeps the baseline.
- **Choice of k for K-Means:** k=3 has a better Davies–Bouldin (1.32) but a lower silhouette (0.269). The pre-stated rule ranks silhouette first.
- **Fit times** come from one local run. The whole grid takes under a minute (exact time in `selected_model.json`). [All trials](grid_search.csv) · [Full comparison](model_comparison.csv) · [Settings and metadata](selected_model.json)

![Validation silhouette by number of clusters](cluster_count_search.png)

## 4. Hierarchical clustering and the dendrogram

Complete linkage measures the distance between two groups as their *farthest* pair of bookings, which favours compact groups.

**Why the hierarchical cut became k=2.** An earlier version of this experiment chose a 6-cluster cut. At that cut, one tree cluster held only **8 of the 3,500** sampled bookings. It still passed the size rule, because the rule was checked only on validation assignments, and the old assignment rule (nearest farthest-member) pulled 20% of test bookings into that tiny cluster. The revised notebook applies the size rule to the tree itself and assigns new bookings to the nearest centroid. Cuts with 5–8 clusters now fail the rule (their smallest tree cluster is 0.2%), and the best valid cut is **2 clusters**. Its validation silhouette is 0.274, compared with 0.201 for the old 6-cluster cut.

![Complete-link dendrogram with the 2-cluster cut](hierarchical_dendrogram.png)

## 5. Interpreting the segments

The two PCA axes explain **41.5% and 24.6%** of the training variation (66.2% together).

- **PC1** grows with lead time, nights and party size together.
- **PC2** is mostly party size. The parallel diagonal stripes in the plots are the whole-number party sizes (1, 2, 3, 4 guests).
- PCA is used for pictures only. The models use all 18 features, so some overlap in the plot is expected.

### Selected K-Means segments (app model)

| Cluster | Test bookings | Share | Median lead time | Median nights | Median guests | Online TA share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 · Plan-ahead, longer stays | 5,408 | 67.7% | 87 days | 3 | 2 | 72.0% |
| 1 · Last-minute, short stays | 2,582 | 32.3% | 6 days | 1 | 2 | 53.6% |

Cluster 1 also has more Corporate and Direct bookings than cluster 0. [K-Means PCA](pca_clusters.png) · [Profiles](cluster_profiles.csv) · [Category mix](category_composition.csv) · [Market segment chart](market_segment_mix.png)

### Complete-link segments

| Cluster | Test bookings | Share | Median lead time | Median nights | Median guests | Online TA share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5,735 | 71.8% | 83 days | 3 | 2 | 69.1% |
| 1 | 2,255 | 28.2% | 5 days | 1 | 2 | 58.3% |

A different algorithm, fitted on a smaller sample, found the same planning-horizon split. It agrees with K-Means on 87% of test bookings, which suggests the split is a real structure in the data and not an artefact of one method. Cluster numbers are names within one model only. These profiles describe past booking behaviour; they do not show customer intent or the effect of any marketing action. [Complete-link PCA](hierarchical_pca_clusters.png) · [Profiles](hierarchical_cluster_profiles.csv)

## 6. Reproduction and demo

1. From the project root run `python -m src.clustering.pipeline` (about 25 s). It writes every table and figure here and the model file. `src/Notebooks/clustering_model.ipynb` walks through the same functions step by step (on Colab, first uncomment its `git clone` cell).
2. Show `model_comparison.csv` and the cluster-count figure, and explain the selection and size rules.
3. Show the dendrogram, both PCA plots and the profile tables.
4. Load `artifacts/clustering/booking_segments.joblib` and predict a booking. Keep this file locally for the demo; it is excluded from the submission ZIP.

## 7. Clustering requirements checklist

| CSE382 requirement | Evidence |
| --- | --- |
| City Hotel data; outcome-free, justified inputs | Section 1; notebook Section 3 |
| Encoding, transformation, splits, leakage | Sections 1–2; notebook Sections 4–5 |
| Three algorithms, baseline and tuned for each | Section 3 and `model_comparison.csv` (6 rows) |
| Systematic tuning; justified number of clusters | 45-setting grid, silhouette, Davies–Bouldin, size rule, `cluster_count_search.png` |
| PCA visualisation, dendrogram, interpretation | Sections 4–5 |
| Saved preprocessing and model artifacts | `booking_segments.joblib` (preprocessing + model + PCA + predictor) |
| Application shows the clustering | The files above are ready for the app. The app is not part of this checkout, so this was not verified end to end |

## 8. Loading the model in the application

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

- **Load once.** Load the bundle when the app starts and reuse `predictor` for every request.
- **What the predictor does.** It adds `TotalNights` and `PartySize`, applies the training-fitted preprocessing, and returns the K-Means cluster.
- **Category choices.** Valid choices for each category field are in `metadata["category_options"]`.
- **Version.** Use the scikit-learn version recorded in `selected_model.json` (1.9.1).
- **App view.** For the clustering screen, show `selected_model.json`, `model_comparison.csv` and `cluster_profiles.csv`.
