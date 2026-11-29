# Reuse predictor

The model estimates future reads per offered block from four request inputs. These are the user ID, the turn number, the time since the session began, and the time since its previous request.

1. `RequestData.training_examples()` finds earlier offers and adds the reads seen before the current cutoff. It divides each offer's reads by its block count.
2. `fit_reuse_model()` gives recent requests more weight and fits a fixed number of trees. With too few rows or zero observed reuse, it returns the weighted average.
3. `predict_reuse()` turns each new request's features into one reuse estimate.
4. `fit_and_predict_hour()` fits at the start of an hour, scores that hour's requests, and saves the model and estimates.

[model_training.py](model_training.py) holds the fit. [model_settings.json](model_settings.json) lists the features and tree settings. [tree_encoding.py](tree_encoding.py) gives each user a category code that the model can use during training and prediction.

The CPU examples build their own reuse counts from synthetic requests and pass their tree count to the same fitter.
