# ADR regression: baseline vs tuned

CV = K-fold on TRAIN only. val/test are the held-out splits. Selection criterion: lowest validation RMSE among the tuned models.

| model | config | cv_rmse_mean | val_mae | val_rmse | val_r2 | mae | mse | rmse | r2 | mape_pct | train_time_s | n_train_used | best_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_ridge | baseline | nan | 13.4321 | 18.5414 | 0.6888 | 19.2468 | 642.6649 | 25.3508 | 0.6123 | 18.8990 | 5.3400 | 66376 | default |
| linear_ridge | tuned | 18.9599 | 13.4195 | 18.5274 | 0.6893 | 19.2446 | 642.6758 | 25.3511 | 0.6123 | 18.8950 | 2.9700 | 66376 | {"model__alpha": 1.0} |
| knn | baseline | nan | 20.9687 | 28.5386 | 0.2627 | 29.4835 | 1486.9373 | 38.5608 | 0.1029 | 24.8190 | 0.3800 | 20000 | default |
| knn | tuned | 20.2683 | 18.6764 | 26.3551 | 0.3712 | 28.6614 | 1418.2262 | 37.6593 | 0.1444 | 23.8980 | 0.5400 | 20000 | {"model__n_neighbors": 79, "model__p": 1, "model__weights": "distance"} |
| random_forest | baseline | nan | 11.3477 | 17.4478 | 0.7244 | 18.2283 | 627.2608 | 25.0452 | 0.6216 | 17.3840 | 57.1200 | 66376 | default |
| random_forest | tuned | 11.0980 | 11.5634 | 18.2109 | 0.6998 | 18.8701 | 653.1981 | 25.5577 | 0.6059 | 17.4500 | 20.3400 | 66376 | {"model__n_estimators": 100, "model__min_samples_leaf": 1, "model__max_samples": 0.9, "model__max_features": 0.3, "model__max_depth": null} |
| hist_gradient_boosting | baseline | nan | 11.2006 | 16.9537 | 0.7398 | 18.2136 | 590.9902 | 24.3103 | 0.6434 | 17.3440 | 2.2300 | 66376 | default |
| hist_gradient_boosting | tuned | 11.5849 | 11.1371 | 17.2785 | 0.7298 | 16.0715 | 497.5757 | 22.3064 | 0.6998 | 16.1230 | 3.7400 | 66376 | {"model__l2_regularization": 0.03148911647956861, "model__learning_rate": 0.1785436060870726, "model__max_iter": 350, "model__max_leaf_nodes": 15, "model__min_samples_leaf": 10} |