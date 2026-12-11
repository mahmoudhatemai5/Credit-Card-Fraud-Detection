# Credit Card Fraud Detection

This repo holds two notebooks: a credit-card fraud classifier comparison and a customer-segmentation study. Each one runs on its own data.

## Notebooks

- **`credit_card_fraud_curated.ipynb`** benchmarks four gradient-boosted classifiers on a preprocessed credit-card fraud dataset, with SMOTE applied to the training split only and every score measured on an untouched test set. XGBoost comes out best with a PR-AUC of 0.91, and PR-AUC, not accuracy, is what separates the four models: it ranges from 0.59 to 0.91 while accuracy stays within 0.1 points.
- **`mall_customers_kmeans.ipynb`** segments 200 mall customers on annual income and spending score with K-Means: an elbow sweep from 1 to 10 clusters, k=5, and a silhouette score of 0.55 on the scaled two-feature data. It reads `Mall_Customers.csv`, which is in this repo, so it runs as-is.

## Credit card fraud detection

### Dataset

The notebook reads the HuggingFace dataset [`gusdelact/credit-card-fraud-curated`](https://huggingface.co/datasets/gusdelact/credit-card-fraud-curated) at runtime, so no data files are stored in this repository.

The opening cells look at the raw `train` split: 240,000 transactions across 75 columns, of which 1,390 are fraudulent.

Modelling then uses the dataset's preprocessed splits:

- `X_train.parquet` / `y_train.parquet`: 1,037,340 rows by 30 features
- `X_test.parquet` / `y_test.parquet`: 259,335 rows by 30 features, 1,501 of them fraudulent

The 30 features are numeric (amount, latitude, longitude, city population, hour, day of week, month, age, distance and log amount), frequency encodings for merchant, city, job and state, and one-hot columns for the transaction categories. All of them are `float32` with no missing values.

### Handling the class imbalance

SMOTE (`imbalanced-learn`, `random_state=42`) is fitted on the training data only:

| Training set | Legitimate | Fraud |
|---|---|---|
| Before SMOTE | 1,033,335 | 6,005 |
| After SMOTE | 1,033,335 | 1,033,335 |

The test set is never resampled, so every score below is measured on untouched data.

### Models

| Model | Settings used in the notebook |
|---|---|
| AdaBoost | decision-tree base estimator, 100 estimators, learning rate 0.1 |
| XGBoost | 400 estimators, learning rate 0.05, tree depth 6, `colsample_bytree=0.7`, `subsample=0.8` |
| LightGBM | 100 estimators, learning rate 0.1, `max_depth=-1` |
| HistGradientBoosting | learning rate 0.1, unlimited depth |

Each model is fitted on the SMOTE-balanced training set and evaluated once on the test set, reporting accuracy, a confusion matrix, per-class precision/recall/F1, ROC-AUC and PR-AUC.

### Results

Test set: 259,335 transactions, 1,501 fraudulent (0.58%).

| Model | Accuracy | Precision (fraud) | Recall (fraud) | F1 (fraud) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.9971 | 0.72 | 0.82 | 0.77 | 0.9078 | 0.5935 |
| XGBoost | 0.9981 | 0.83 | 0.85 | 0.84 | 0.9983 | 0.9140 |
| LightGBM | 0.9974 | 0.73 | 0.87 | 0.80 | 0.9981 | 0.9046 |
| HistGradientBoosting | 0.9971 | 0.69 | 0.90 | 0.78 | 0.9983 | 0.9104 |

Confusion matrices from the same runs, in the order (true negative, false positive, false negative, true positive):

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| AdaBoost | 257,368 | 466 | 274 | 1,227 |
| XGBoost | 257,574 | 260 | 231 | 1,270 |
| LightGBM | 257,360 | 474 | 193 | 1,308 |
| HistGradientBoosting | 257,242 | 592 | 154 | 1,347 |

### Why PR-AUC is the number to watch

Fraud is 0.58% of the test set, so a model that never predicts fraud already scores 99.42% accuracy. Accuracy barely separates these four models: they sit within 0.1 percentage points of each other, while their PR-AUC ranges from 0.59 to 0.91. Precision-recall AUC summarises the precision/recall trade-off on the rare positive class, so it shows how much of the gap between the models is real.

AdaBoost trails the other three by a wide margin on it. XGBoost, LightGBM and HistGradientBoosting land within about a point of each other and differ mainly in where they sit on the trade-off: HistGradientBoosting has the highest recall and the lowest precision of the three, XGBoost the highest precision, and LightGBM falls between them. Which one is preferable depends on whether a missed fraud or a false alarm costs more in the setting the model would run in.

### How to run

1. Open `credit_card_fraud_curated.ipynb` in Jupyter, JupyterLab or Colab.
2. Install the dependencies:

   ```
   pip install pandas pyarrow scikit-learn xgboost lightgbm imbalanced-learn huggingface_hub
   ```

3. Run the cells from top to bottom. The first cells download the parquet files from the HuggingFace Hub, so that run needs an internet connection. SMOTE brings the training set to about 2.07 million rows before the four models are fitted one after another.

The outputs committed in the notebook are the ones the numbers above are taken from.
