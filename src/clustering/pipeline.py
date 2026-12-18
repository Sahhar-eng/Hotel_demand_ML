"""CSE382 Task C: segment City Hotel (H2) bookings with clustering.

Run the whole experiment from the project root:

    python -m src.clustering.pipeline

It reads  src/data/processed_EDA/H2_cleaned.csv  and writes
  outputs/clustering/                          tables, figures, selected_model.json
  artifacts/clustering/booking_segments.joblib preprocessing + model used by the app

Steps (each is one function below, in run order):
  1. load_data        read the cleaned bookings
  2. make_cohort      keep booking-time fields, add TotalNights / PartySize, drop zero-guest rows
  3. split            70 / 15 / 15 train / validation / test (seeded)
  4. make_preprocessor + fit on TRAIN only -> 18 numbers per booking
  5. tune             3 algorithms x 45 settings, scored on VALIDATION
  6. evaluate_on_test baseline + tuned settings, scored once on TEST
  7. plots, profiles, save_results

The notebook src/Notebooks/clustering_model.ipynb calls these same functions step by step.
"""
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------------------------
# Settings (change a value here and rerun to experiment)
# ----------------------------------------------------------------------------------------------
SEED = 42            # one seed for every random step, so every run gives identical results
TREE_ROWS = 3_500    # hierarchical clustering compares every pair of rows, so it runs on a sample
METRIC_ROWS = 2_500  # silhouette also compares every pair, so scores use a fixed sample of bookings
MIN_SHARE = 0.02     # a usable segment must hold at least 2% of bookings (no outlier-only clusters)

ROOT = Path(__file__).resolve().parents[2]  # project folder (this file is src/clustering/pipeline.py)
DATA_FILE = ROOT / 'src' / 'data' / 'processed_EDA' / 'H2_cleaned.csv'
OUTPUT = ROOT / 'outputs' / 'clustering'
ARTIFACT = ROOT / 'artifacts' / 'clustering' / 'booking_segments.joblib'

# Raw booking fields the model reads. Nothing here describes what happened AFTER the booking.
NUMERIC_INPUTS = ['LeadTime', 'StaysInWeekendNights', 'StaysInWeekNights', 'Adults', 'Children', 'Babies']
CATEGORICAL = ['Meal', 'MarketSegment', 'CustomerType']
RAW_COLUMNS = NUMERIC_INPUTS + CATEGORICAL
PROFILE_NUMERIC = ['LeadTime', 'TotalNights', 'PartySize']  # the 3 numbers the model actually clusters on

# Baseline = a reasonable first guess. Grid = the values tried during tuning.
BASELINES = {
    'K-Means': {'n_clusters': 4, 'n_init': 10},
    'Agglomerative': {'n_clusters': 4},
    'MBSAS': {'max_clusters': 4, 'threshold': 1.75},
}
GRIDS = {
    'K-Means': {'n_clusters': list(range(2, 9)), 'n_init': [10, 20]},     # 7 x 2 = 14 settings
    'Agglomerative': {'n_clusters': list(range(2, 9))},                   # 7 settings
    'MBSAS': {'max_clusters': [3, 4, 6, 8],
              'threshold': [0.75, 1.25, 1.75, 2.25, 2.75, 3.25]},         # 4 x 6 = 24 settings
}

# Derived features. pandas' DataFrame.eval does the arithmetic from a text formula. Using this built-in
# method (instead of our own Python function) lets the app load the saved model without this file.
FORMULAS = 'TotalNights = StaysInWeekendNights + StaysInWeekNights\nPartySize = Adults + Children + Babies'
add_totals = FunctionTransformer(pd.DataFrame.eval, kw_args={'expr': FORMULAS, 'engine': 'python'})


# ----------------------------------------------------------------------------------------------
# 1-4. Data, features, split, preprocessing
# ----------------------------------------------------------------------------------------------
def load_data(path=DATA_FILE):
    """Read the team's cleaned City Hotel file (one row per booking)."""
    return pd.read_csv(path)


def make_cohort(data):
    """Keep the booking-time fields, add TotalNights and PartySize, and drop zero-guest bookings.

    The zero-guest rule uses guest counts only (no outcome), so the population does not depend on IsCanceled.
    """
    bookings = add_totals.transform(data[RAW_COLUMNS])
    return bookings[bookings['PartySize'] > 0]


def split(cohort):
    """Seeded 70 / 15 / 15 split: train learns, validation chooses, test is used once at the end."""
    train, rest = train_test_split(cohort, test_size=0.30, random_state=SEED)
    validation, test = train_test_split(rest, test_size=0.50, random_state=SEED)
    return train, validation, test


def make_preprocessor():
    """Turn a booking into 18 numbers on comparable scales (fit it on training rows only).

    * LeadTime, TotalNights: right-skewed -> log1p, then standardise (mean 0, std 1).
    * PartySize: standardise only.
    * Categories: one-hot, each column x 1/sqrt(2), so two different categories differ by exactly 1 in squared
      distance (same size as a one-standard-deviation change in a number).
    * Imputers fill missing values (training median / most common category) for app input.
    """
    log_then_scale = make_pipeline(SimpleImputer(strategy='median'),
                                   FunctionTransformer(np.log1p, feature_names_out='one-to-one'),
                                   StandardScaler())
    scale_only = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    one_hot = make_pipeline(SimpleImputer(strategy='most_frequent'),
                            OneHotEncoder(handle_unknown='ignore', sparse_output=False))  # unseen -> all zeros
    return ColumnTransformer(
        [('log_scaled', log_then_scale, ['LeadTime', 'TotalNights']),
         ('party_scaled', scale_only, ['PartySize']),
         ('category', one_hot, CATEGORICAL)],
        transformer_weights={'category': 1 / np.sqrt(2)},
    )


# ----------------------------------------------------------------------------------------------
# 5. The three clustering algorithms
# ----------------------------------------------------------------------------------------------
class MBSAS:
    """Modified Basic Sequential Algorithmic Scheme with fit / predict, used like a scikit-learn model.

    Pass 1 reads the bookings in order; a booking farther than `threshold` from every centre opens a new
    cluster, up to `max_clusters`. Pass 2 puts every other booking in its nearest cluster and moves that
    cluster's centre to the running mean.
    """

    def __init__(self, max_clusters, threshold):
        self.max_clusters = max_clusters
        self.threshold = threshold

    def fit(self, X):
        # Pass 1: open clusters (the order is the seeded shuffle from the train/test split).
        centers = [X[0]]
        is_seed = np.zeros(len(X), dtype=bool)
        is_seed[0] = True
        for i in range(1, len(X)):
            if len(centers) == self.max_clusters:
                break  # cap reached; everything left is handled in pass 2
            if np.linalg.norm(np.array(centers) - X[i], axis=1).min() > self.threshold:
                centers.append(X[i])
                is_seed[i] = True

        # Pass 2: every other booking joins its nearest centre, and that centre moves to the running mean.
        centers = np.array(centers, dtype=float)
        counts = np.ones(len(centers))
        for point in X[~is_seed]:
            nearest = np.linalg.norm(centers - point, axis=1).argmin()
            counts[nearest] += 1
            centers[nearest] += (point - centers[nearest]) / counts[nearest]

        self.cluster_centers_ = centers
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        distances = ((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)  # nearest centre


def tree_sample_of(x_train):
    """The same seeded 3,500 training bookings for every hierarchical model and for the dendrogram."""
    rows = np.sort(np.random.default_rng(SEED).choice(len(x_train), size=TREE_ROWS, replace=False))
    return x_train[rows]


def fit_model(family, params, x_train, tree_sample):
    """Fit one setting. Returns the model, the label of every row it was fitted on, and how many rows."""
    if family == 'K-Means':
        model = KMeans(**params, random_state=SEED).fit(x_train)
        return model, model.labels_, len(x_train)
    if family == 'MBSAS':
        model = MBSAS(**params).fit(x_train)
        return model, model.labels_, len(x_train)
    # Agglomerative has no .predict, so new bookings go to the nearest cluster mean (centroid).
    tree_labels = AgglomerativeClustering(linkage='complete', **params).fit_predict(tree_sample)
    model = NearestCentroid().fit(tree_sample, tree_labels)
    return model, tree_labels, len(tree_sample)


# ----------------------------------------------------------------------------------------------
# 6. Tuning on validation, final scores on test
# ----------------------------------------------------------------------------------------------
def metric_rows_of(x_validation):
    """Fixed 2,500 positions used to score every setting (validation and test have the same size)."""
    return np.random.default_rng(SEED).choice(len(x_validation), size=METRIC_ROWS, replace=False)


def score(X, labels, fit_labels, k, metric_rows):
    """Silhouette (higher better), Davies-Bouldin (lower better) and the 2% size rule."""
    sample, sample_labels = X[metric_rows], labels[metric_rows]
    smallest = np.bincount(labels, minlength=k).min() / len(labels)              # on all assigned bookings
    smallest_fit = np.bincount(fit_labels, minlength=k).min() / len(fit_labels)  # on the rows used to fit
    return {
        'silhouette': silhouette_score(sample, sample_labels),
        'davies_bouldin': davies_bouldin_score(sample, sample_labels),
        'smallest_share': smallest,
        'smallest_fit_share': smallest_fit,
        'eligible': bool(smallest >= MIN_SHARE and smallest_fit >= MIN_SHARE),
    }


def tune(x_train, x_validation, tree_sample, metric_rows):
    """Try every grid setting on validation and apply the selection rule (fixed before seeing results).

    Rule: pass the size rule -> highest silhouette -> lower Davies-Bouldin -> fewer clusters -> the baseline.
    Returns all trials, the fitted models, their fit labels, the best row per algorithm, the winner and the time.
    """
    rows, models, fit_labels_of = [], {}, {}
    search_start = perf_counter()
    for family, grid in GRIDS.items():
        for params in ParameterGrid(grid):
            start = perf_counter()
            model, fit_labels, fit_rows = fit_model(family, params, x_train, tree_sample)
            fit_seconds = perf_counter() - start

            key = (family, json.dumps(params, sort_keys=True))
            models[key], fit_labels_of[key] = model, fit_labels
            k = len(np.unique(fit_labels))
            rows.append({
                'family': family, 'parameters': key[1], 'fitted_clusters': k,
                'baseline': params == BASELINES[family], 'fit_rows': fit_rows, 'fit_seconds': fit_seconds,
                # K-Means stops early when its centres stop moving; reaching max_iter means it did not settle.
                'converged': bool(model.n_iter_ < model.max_iter) if family == 'K-Means' else True,
                **score(x_validation, model.predict(x_validation), fit_labels, k, metric_rows),
            })
    search_seconds = perf_counter() - search_start
    trials = pd.DataFrame(rows)

    ranked = trials[trials['converged']].sort_values(
        ['eligible', 'silhouette', 'davies_bouldin', 'fitted_clusters', 'baseline', 'parameters'],
        ascending=[False, False, True, True, False, True])
    tuned = ranked.drop_duplicates('family')     # best row of each algorithm
    winner = tuned[tuned['eligible']].iloc[0]    # best row overall -> the model for the app
    winner_key = (winner['family'], winner['parameters'])
    return trials, models, fit_labels_of, tuned, winner_key, search_seconds


def evaluate_on_test(trials, tuned, models, fit_labels_of, winner_key, x_test, metric_rows):
    """Score the 6 frozen settings (baseline + tuned per algorithm) once on test. Nothing is chosen here."""
    tuned_keys = set(zip(tuned['family'], tuned['parameters']))
    comparison_rows = []
    for _, row in trials.iterrows():
        key = (row['family'], row['parameters'])
        for configuration, wanted in [('Baseline', row['baseline']), ('Tuned', key in tuned_keys)]:
            if not wanted:
                continue
            test_scores = score(x_test, models[key].predict(x_test), fit_labels_of[key], row['fitted_clusters'],
                                metric_rows)
            comparison_rows.append({
                'family': row['family'], 'role': 'Primary', 'configuration': configuration,
                'parameters': row['parameters'], 'fitted_clusters': row['fitted_clusters'],
                'fit_rows': row['fit_rows'], 'fit_seconds': row['fit_seconds'], 'converged': row['converged'],
                **{f'validation_{name}': row[name] for name in
                   ['silhouette', 'davies_bouldin', 'smallest_share', 'smallest_fit_share', 'eligible']},
                **{f'test_{name}': value for name, value in test_scores.items()},
                'deployed': configuration == 'Tuned' and key == winner_key,
            })
    return pd.DataFrame(comparison_rows).sort_values(['family', 'configuration']).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# 7. Figures (each returns the figure and saves it to outputs/clustering)
# ----------------------------------------------------------------------------------------------
def plot_training_eda(train):
    """Histograms of the 3 numbers and bar charts of the 3 categories, TRAINING rows only."""
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
    for axis, column in zip(axes[0], PROFILE_NUMERIC):
        axis.hist(train[column], bins=30, color='#216870')
        axis.set(title=column, ylabel='Training bookings')
    for axis, column in zip(axes[1], CATEGORICAL):
        counts = train[column].value_counts().sort_values()
        axis.barh(counts.index, counts.values, color='#41789d')
        axis.set(title=column, xlabel='Training bookings')
    figure.savefig(OUTPUT / 'training_distributions.png', dpi=160)
    return figure


def plot_cluster_counts(trials):
    """Validation silhouette for each number of clusters, one panel per algorithm."""
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True, layout='constrained')
    for axis, family in zip(axes, GRIDS):
        results = trials[trials['family'] == family]
        best = results[results['eligible']].groupby('fitted_clusters')['silhouette'].max()
        too_small = results[~results['eligible']].groupby('fitted_clusters')['silhouette'].max()
        base = results[results['baseline']]
        axis.plot(best.index, best.values, 'o-', color='#216870', label='Best eligible setting')
        axis.scatter(too_small.index, too_small.values, facecolors='none', edgecolors='#465466',
                     label='Fails 2% size rule')
        axis.scatter(base['fitted_clusters'], base['silhouette'], marker='x', s=80, color='#a84936',
                     label='Baseline')
        axis.set(title=family, xlabel='Number of clusters', xticks=range(2, 9))
        axis.legend(fontsize=8)
    axes[0].set_ylabel('Validation silhouette')
    figure.savefig(OUTPUT / 'cluster_count_search.png', dpi=160)
    return figure


def plot_pca(points, labels, pca, title, file_name):
    """Scatter of test bookings on the 2 PCA axes, coloured by cluster."""
    figure, axis = plt.subplots(figsize=(7.8, 5), layout='constrained')
    for cluster in np.unique(labels):
        axis.scatter(*points[labels == cluster].T, s=12, alpha=0.55, label=f'Cluster {cluster}')
    axis.set(title=title, xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
             ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    axis.legend()
    figure.savefig(OUTPUT / file_name, dpi=160)
    return figure


def plot_dendrogram(tree_sample, k):
    """Complete-link merge tree of the 3,500-booking sample with a dashed line at the k-cluster cut."""
    tree = linkage(tree_sample, method='complete')
    cut = (tree[-k, 2] + tree[-k + 1, 2]) / 2  # a height between the merges that leave k and k-1 groups
    figure, axis = plt.subplots(figsize=(9.5, 4.5), layout='constrained')
    dendrogram(tree, truncate_mode='lastp', p=24, color_threshold=cut, ax=axis)  # top 24 branches only
    axis.axhline(cut, linestyle='--', color='#a84936', label=f'{k}-cluster cut')
    axis.set(title=f'Complete-link tree of {TREE_ROWS:,} training bookings', ylabel='Merge distance',
             xlabel='Branch (number of bookings in parentheses)')
    axis.legend()
    figure.savefig(OUTPUT / 'hierarchical_dendrogram.png', dpi=160)
    return figure


def plot_market_mix(composition):
    """Stacked bars: market segment mix inside each cluster of the app model."""
    market = composition[composition['feature'] == 'MarketSegment'].pivot(
        index='cluster', columns='category', values='share').fillna(0)
    axis = market.plot.bar(stacked=True, figsize=(9, 4), colormap='tab20', ylabel='Share within cluster',
                           title='Market segment mix of the app model clusters (test bookings)')
    axis.legend(title='MarketSegment', bbox_to_anchor=(1.02, 1), loc='upper left')
    axis.figure.savefig(OUTPUT / 'market_segment_mix.png', dpi=160, bbox_inches='tight')
    return axis.figure


# ----------------------------------------------------------------------------------------------
# 8. Profiles
# ----------------------------------------------------------------------------------------------
def profile(frame, labels):
    """Per cluster: size, share, medians of the 3 numbers, most common category and its share."""
    frame = frame.assign(cluster=labels)
    groups = frame.groupby('cluster')
    table = groups[PROFILE_NUMERIC].median().add_suffix('_median')
    table.insert(0, 'share', groups.size() / len(frame))
    table.insert(0, 'bookings', groups.size())
    for column in CATEGORICAL:
        shares = pd.crosstab(frame['cluster'], frame[column], normalize='index')  # category mix per cluster
        table[column + '_mode'] = shares.idxmax(axis=1)
        table[column + '_mode_share'] = shares.max(axis=1)
    return table.reset_index()


def category_mix(frame, labels):
    """Long table: share of every category inside every cluster."""
    parts = []
    for column in CATEGORICAL:
        counts = frame.assign(cluster=labels).groupby(['cluster', column]).size().rename('bookings').reset_index()
        counts['share'] = counts['bookings'] / counts.groupby('cluster')['bookings'].transform('sum')
        parts.append(counts.rename(columns={column: 'category'}).assign(feature=column))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------------------------
# 9. Save the model for the app
# ----------------------------------------------------------------------------------------------
def build_predictor(preprocessor, model):
    """One object: raw booking row -> cluster. Same (already fitted) steps as training."""
    if isinstance(model, MBSAS):
        raise RuntimeError('The app model must be a scikit-learn estimator (K-Means or Agglomerative).')
    return make_pipeline(
        FunctionTransformer(pd.DataFrame.replace, kw_args={'to_replace': {None: np.nan}}),  # empty fields -> NaN
        add_totals,     # raw fields -> TotalNights, PartySize
        preprocessor,   # fitted on training rows only
        model,
    )


def save_results(*, data, cohort, train, validation, test, preprocessor, pca, best_model, winner_key,
                 search_seconds, tables):
    """Write the joblib bundle, the CSV tables and selected_model.json. Returns the metadata."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        'family': winner_key[0],
        'parameters': json.loads(winner_key[1]),
        'source_rows': len(data),
        'cohort_rows': len(cohort),
        'split_sizes': {'train': len(train), 'validation': len(validation), 'test': len(test)},
        'raw_columns': RAW_COLUMNS,
        'example': data.loc[train.index[0], RAW_COLUMNS].to_dict(),
        'category_options': {column: sorted(train[column].dropna().unique()) for column in CATEGORICAL},
        'pca_explained_variance': pca.explained_variance_ratio_.tolist(),
        'scikit_learn_version': sklearn.__version__,
        'grid_search_seconds': search_seconds,
        'preprocessing': {
            'numeric_imputation': 'Training medians',
            'log1p': ['LeadTime', 'TotalNights'],
            'standard_scaling': PROFILE_NUMERIC,
            'categorical': 'Training modes, weighted one-hot (1/sqrt(2)), unknown categories ignored',
            'transformed_features': preprocessor.get_feature_names_out().tolist(),
            'pca': 'Visualization only',
        },
        'selection': f'Highest validation silhouette among converged settings where every cluster holds at least '
                     f'{MIN_SHARE:.0%} of validation bookings and of the rows used to fit. Ties: lower '
                     f'Davies-Bouldin, then fewer clusters, then the baseline.',
        'predictor_input': 'Raw booking DataFrame',
    }
    # 'model' keeps the layout the app reads (bundle['model']['estimator']); 'predictor' takes raw rows.
    bundle = {'model': {'estimator': best_model}, 'preprocessor': preprocessor, 'pca': pca,
              'predictor': build_predictor(preprocessor, best_model), 'metadata': metadata}
    joblib.dump(bundle, ARTIFACT, compress=3)
    for name, table in tables.items():
        table.to_csv(OUTPUT / f'{name}.csv', index=False)
    (OUTPUT / 'selected_model.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


# ----------------------------------------------------------------------------------------------
# Run everything
# ----------------------------------------------------------------------------------------------
def main():
    plt.switch_backend('Agg')  # save figures to files without opening windows
    OUTPUT.mkdir(parents=True, exist_ok=True)

    data = load_data()
    cohort = make_cohort(data)
    train, validation, test = split(cohort)
    print(f'Bookings {len(data):,} -> cohort {len(cohort):,} | '
          f'train {len(train):,} | validation {len(validation):,} | test {len(test):,}')

    preprocessor = make_preprocessor()
    x_train = preprocessor.fit_transform(train)   # learn scaling / categories from TRAIN only
    x_validation = preprocessor.transform(validation)
    x_test = preprocessor.transform(test)
    tree_sample = tree_sample_of(x_train)
    metric_rows = metric_rows_of(x_validation)

    trials, models, fit_labels_of, tuned, winner_key, search_seconds = tune(
        x_train, x_validation, tree_sample, metric_rows)
    print(f'{len(trials)} settings tried in {search_seconds:.1f} s. Chosen on validation: {winner_key}')
    comparison = evaluate_on_test(trials, tuned, models, fit_labels_of, winner_key, x_test, metric_rows)
    print(comparison[['family', 'configuration', 'parameters', 'validation_silhouette', 'test_silhouette',
                      'test_davies_bouldin', 'deployed']].round(3).to_string(index=False))

    pca = PCA(n_components=2).fit(x_train)
    points = pca.transform(x_test[metric_rows])
    tree_key = ('Agglomerative', tuned.loc[tuned['family'] == 'Agglomerative', 'parameters'].iloc[0])
    test_labels = models[winner_key].predict(x_test)
    profiles, composition = profile(test, test_labels), category_mix(test, test_labels)
    hierarchy_profiles = profile(test, models[tree_key].predict(x_test))

    plot_training_eda(train)
    plot_cluster_counts(trials)
    plot_pca(points, models[winner_key].predict(x_test[metric_rows]), pca,
             f'Test bookings | {winner_key[0]} (app model)', 'pca_clusters.png')
    plot_pca(points, models[tree_key].predict(x_test[metric_rows]), pca,
             'Test bookings | Complete-link Agglomerative', 'hierarchical_pca_clusters.png')
    plot_dendrogram(tree_sample, int(tuned.loc[tuned['family'] == 'Agglomerative', 'fitted_clusters'].iloc[0]))
    plot_market_mix(composition)
    plt.close('all')

    save_results(data=data, cohort=cohort, train=train, validation=validation, test=test,
                 preprocessor=preprocessor, pca=pca, best_model=models[winner_key], winner_key=winner_key,
                 search_seconds=search_seconds,
                 tables={'grid_search': trials, 'model_comparison': comparison, 'cluster_profiles': profiles,
                         'category_composition': composition, 'hierarchical_cluster_profiles': hierarchy_profiles})

    # Reload from disk (like the app does) and check every test booking gets the same cluster.
    reloaded = joblib.load(ARTIFACT)['predictor'].predict(data.loc[test.index, RAW_COLUMNS])
    assert (reloaded == test_labels).all(), 'Saved model does not match the evaluated model'
    print(f'Saved {ARTIFACT.relative_to(ROOT)} and {len(list(OUTPUT.glob("*")))} files in '
          f'{OUTPUT.relative_to(ROOT)}; reloaded model agrees on all {len(test):,} test bookings.')


if __name__ == '__main__':
    main()
