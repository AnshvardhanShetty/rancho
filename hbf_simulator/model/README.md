# Reuse predictor

The model estimates future reads per offered block from four request inputs. These are the user ID, the turn number, the time since the session began, and the time since its previous request.

1. `RequestData.training_examples()` finds earlier offers and adds the reads seen before the current cutoff. It divides each offer's reads by its block count.
2. `fit_reuse_model()` gives recent requests more weight and fits a fixed number of trees. With too few rows or zero observed reuse, it returns the weighted average.
3. `predict_reuse()` turns each new request's features into one reuse estimate.
4. `fit_and_predict_hour()` fits at the start of an hour, scores that hour's requests, and saves the model and estimates.

[model_training.py](model_training.py) holds the fit. [model_settings.json](model_settings.json) lists the features and tree settings. [tree_encoding.py](tree_encoding.py) gives each user a category code that the model can use during training and prediction.

The CPU examples build their own reuse counts from synthetic requests and pass their tree count to the same fitter.

## Recorded HBF results

Each row pools eligible hits and reads across seeds 17, 29 and 43. The exchange ratio gives the HBF capacity added per unit of KV-cache HBM removed. Each setting uses its recorded controller parameters.

| Capacity exchange | Drive writes per day | KV-cache HBM reduction | Eligible hit rate |
| --- | ---: | ---: | ---: |
| 8:1 | 0.3 | 25% | 94.364% |
| 8:1 | 1 | 66⅔% | 94.062% |
| 8:1 | 3 | 95% | 94.618% |
| 16:1 | 0.3 | 50% | 94.243% |
| 16:1 | 1 | 85% | **96.034%** |
| 16:1 | 3 | 100% | 97.784% |

The [public HBF models](../../models/README.md) cover the 85% setting for seed 17. The A100 serving benchmark uses its first evaluation model.
