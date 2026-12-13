### Clustering results

[Status](#project-status) · [Results and figures](#results-and-figures) · [Application handoff](#application-handoff)

#### Project status

- [x] Cleaned the City Hotel (H2) booking data and prepared the classification baseline.
- [x] Compared baseline and tuned configurations for K-Means, complete-link Agglomerative Clustering, and MBSAS. Evaluated Gaussian Mixture as a backup.
- [x] Produced the clustering evaluation tables, PCA plots, dendrogram, and booking-segment profiles.
- [x] Saved and verified the fitted K-Means predictor for application use.
- [ ] Integrate clustering into the team application and verify the full demo.
- [ ] Add final supervised results once the team has reviewed them.

#### Results and figures

The clustering notebook evaluated **73 configurations** using booking attributes such as lead time, stay length, and party size. Model selection used validation silhouette, Davies–Bouldin, and a minimum cluster size. The silhouette for a booking is

$$
s = \frac{b-a}{\max(a,b)}
$$

where $a$ is its mean distance to its own group and $b$ is its lowest mean distance to another group.

**Two-cluster K-Means** was the best eligible primary model. Its held-out groups had median booking lead times of **87 days** and **6 days**. The **six-cluster complete-link hierarchy** gives a more detailed view for the demo.

![PCA plot of the two K-Means booking segments](outputs/clustering/pca_clusters.png)

<details>
<summary>Held-out results and complete-link figures</summary>

| Algorithm | Baseline silhouette | Tuned silhouette | Tuned Davies–Bouldin |
| --- | ---: | ---: | ---: |
| K-Means | 0.211 | **0.289** | 1.399 |
| Complete-link Agglomerative | 0.142 | 0.200 | 1.565 |
| MBSAS | 0.264 | 0.264 | 1.504 |
| Gaussian Mixture (backup) | 0.044 | 0.300 | 1.343 |

![PCA plot of the six complete-link booking segments](outputs/clustering/hierarchical_pca_clusters.png)

![Complete-link dendrogram showing the six-cluster cut](outputs/clustering/hierarchical_dendrogram.png)

[Full clustering report](outputs/clustering/results_summary.md) · [Model comparison CSV](outputs/clustering/model_comparison.csv) · [Grid-search CSV](outputs/clustering/grid_search.csv) · [Cluster-count chart](outputs/clustering/cluster_count_search.png)

</details>

#### Application handoff

```mermaid
sequenceDiagram
    participant App as Team application
    participant Model as Saved clustering predictor
    App->>Model: Load fitted bundle once at startup
    App->>Model: Pass the booking fields
    Model-->>App: Return the cluster ID
```

> [!NOTE]
> Running the notebook creates `artifacts/clustering/booking_segments.joblib` locally. The bundle contains the fitted preprocessing and predictor. See the [loading example](outputs/clustering/results_summary.md#8-load-the-fitted-model-from-the-application) for the app handoff.
