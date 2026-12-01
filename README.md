# Car Evaluation – Machine Learning Classification

This project uses the original [UCI Car Evaluation dataset](https://archive.ics.uci.edu/dataset/19/car+evaluation) to classify a car as `unacc`, `acc`, `good`, or `vgood`. The dataset is included at `dataset/car.data` (1,728 rows, six categorical input features, and one target).

## Run the experiment

From the project root, install the dependencies and run the complete workflow:

```powershell
pip install -r requirements.txt
python main.py
```

The script loads and validates the data, prints an organized experiment summary, creates one stratified 80/20 split (`random_state=42`), and keeps that held-out test evaluation intact. It also runs five-fold stratified cross-validation on the training partition only; preprocessing is refitted inside each fold. Weighted test metrics, per-class reports, cross-validation means and standard deviations, and charts are written to `results/`.

## Project layout

```text
dataset/car.data
results/
src/
  preprocessing.py
  exploration.py
  knn.py
  oner.py
  naive_bayes.py
  decision_tree.py
  evaluation.py
main.py
requirements.txt
```

All encoders and scalers are fitted inside model pipelines using training data only. The test set is not used to fit preprocessing. kNN uses one-hot encoding and standard scaling; the three requested values of `k` are evaluated separately. OneR is implemented manually: for each feature value it learns the training-set majority class, counts the errors for each candidate feature, and keeps the feature with the fewest errors. Categorical Naive Bayes uses an ordinal encoder fitted on training data. The decision tree uses one-hot feature names, entropy, and a maximum depth of five so its saved diagram remains readable.

## Outputs

- `results/class_distribution.png` and `results/feature_distributions.png` — exploratory distributions.
- `results/oner_feature_errors.png` — training error comparison for OneR candidate features.
- `results/decision_tree.png` — readable decision tree visualization.
- `results/decision_tree_feature_importance.png` and `results/decision_tree_feature_importance.csv` — tree split importances aggregated back to the original six features.
- `results/accuracy_comparison.png` — held-out accuracy comparison.
- `results/model_metrics_comparison.png` — grouped comparison of accuracy, weighted precision, recall, and F1-score.
- `results/cross_validation_stability.png` — five-fold mean accuracy with standard-deviation bars.
- `results/confusion_matrix_*.png` — one confusion matrix heatmap per evaluated configuration.
- `results/model_comparison.csv` — accuracy, weighted precision, weighted recall, and weighted F1-score for each configuration.
- `results/cross_validation_summary.csv` — mean and standard deviation of each metric across training-only folds.
- `results/report.txt` — data, OneR, tree-depth, feature-importance, cross-validation, and test-result analysis.

The original depth-five decision tree and its held-out result remain in the main comparison. A depth-eight diagnostic is added as a separate configuration on the same split to show whether more depth recovers the rare `good` and `vgood` classes; it does not overwrite the baseline. The report explains the OneR tie using the actual per-feature training rules and class counts. It also verifies that each generated visualization exists and is non-empty.

The script reports the best-performing configuration from the measured test results; it does not hard-code a winner. Because configurations are compared on the same test split, treat the winning score as an exploratory comparison rather than an independent estimate after model selection.

## How to explain the algorithms

- **kNN** predicts from nearby training examples. It is straightforward and can model irregular class boundaries, but its predictions can be slow and sensitive to feature representation and scaling.
- **OneR** builds a simple rule from just one feature. It is easy to explain and inspect, but it discards potentially useful information in the other five features.
- **Categorical Naive Bayes** combines per-feature class probabilities and is efficient for categorical inputs. Its conditional-independence assumption is often unrealistic, so related car attributes can reduce its accuracy.
- **Decision tree** learns human-readable feature rules and can model interactions. It can overfit and may change substantially with different training data; the depth limit here keeps the visualization manageable.

The accuracy, precision, recall, F1-score, confusion matrices, and classification reports are calculated from the actual stratified test split at run time. Weighted precision, recall, and F1-score account for the dataset's imbalanced class frequencies.
