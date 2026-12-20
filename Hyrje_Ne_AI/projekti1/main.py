"""Run the complete Car Evaluation classification experiment."""

import re
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from Hyrje_Ne_AI.projekti1.src.cross_validation import (
    create_stratified_folds,
    cross_validate_estimators,
    cross_validate_one_r,
)
from Hyrje_Ne_AI.projekti1.src.decision_tree import (
    create_decision_tree,
    save_tree_feature_importance,
    save_tree_visualization,
)
from Hyrje_Ne_AI.projekti1.src.evaluation import (
    METRIC_COLUMNS,
    evaluate_predictions,
    plot_accuracy_comparison,
    plot_confusion_matrices,
    plot_cross_validation_stability,
    plot_model_metrics_comparison,
    plot_one_r_errors,
)
from Hyrje_Ne_AI.projekti1.src.exploration import run_exploration
from Hyrje_Ne_AI.projekti1.src.knn import K_VALUES, train_knn_models
from Hyrje_Ne_AI.projekti1.src.naive_bayes import create_naive_bayes_model
from Hyrje_Ne_AI.projekti1.src.oner import fit_one_r
from Hyrje_Ne_AI.projekti1.src.preprocessing import (
    CLASS_NAMES,
    DATA_PATH,
    PROJECT_ROOT,
    load_dataset,
    split_dataset,
)


def _print_section(number: str, title: str) -> None:
    print("\n" + "=" * 78)
    print(f"{number} | {title.upper()}")
    print("=" * 78)


def _build_report(
    data: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
    one_r_model: Any,
    one_r_errors: pd.DataFrame,
    tree_diagnostics: pd.DataFrame,
    decision_tree: Any,
    feature_importance: pd.DataFrame,
    output_files: list[str],
) -> str:
    """Create a text report from the measured data and evaluation results."""
    majority_counts = y_train.value_counts().sort_values(ascending=False)
    majority_class = str(majority_counts.index[0])
    majority_errors = len(y_train) - int(majority_counts.iloc[0])
    error_values = one_r_errors["Training Errors"].unique()
    all_rules_predict_majority = one_r_errors["Predicted Classes"].eq(
        majority_class
    ).all()
    baseline_tree = tree_diagnostics.loc[
        tree_diagnostics["Configuration"] == "max_depth=5"
    ].iloc[0]
    deeper_tree = tree_diagnostics.loc[
        tree_diagnostics["Configuration"] == "max_depth=8"
    ].iloc[0]
    classifier = decision_tree.named_steps["classifier"]
    best = comparison.sort_values(
        ["Accuracy", "F1-score"], ascending=False, kind="stable"
    ).iloc[0]

    class_distribution = pd.concat(
        [
            y_train.value_counts().rename("Train"),
            y_test.value_counts().rename("Test"),
        ],
        axis=1,
    ).fillna(0).astype(int)
    report_sections = [
        "CAR EVALUATION - CLASSIFICATION EXPERIMENT REPORT",
        "=" * 58,
        "",
        "DATA AND SPLIT",
        f"Rows: {len(data)} | Features: {len(X_train.columns)}",
        f"Missing values: {int(data.isna().sum().sum())}",
        f"Duplicate rows: {int(data.duplicated().sum())}",
        f"Training rows: {len(X_train)} | Test rows: {len(X_test)}",
        "Split: stratified 80/20, random_state=42",
        "Class counts (stratification):",
        class_distribution.to_string(),
        "",
        "HELD-OUT TEST RESULTS",
        "The original six test rows are preserved; max_depth=8 is an additional tree configuration.",
        comparison.loc[:, METRIC_COLUMNS].to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        ),
        (
            f"Best configuration by test accuracy: {best['Algorithm']} "
            f"({best['Configuration']}), accuracy={best['Accuracy']:.4f}, "
            f"weighted F1={best['F1-score']:.4f}."
        ),
        "",
        "CROSS-VALIDATION STABILITY",
        "Five shuffled stratified folds run only on the 80% training split.",
        "Each mean and standard deviation is calculated across the five fold scores.",
        cv_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
        "ONER: MANUAL RULES AND ERROR EXPLANATION",
        (
            f"Training majority class: {majority_class} "
            f"({int(majority_counts.iloc[0])}/{len(y_train)} rows). "
            f"Always predicting this class would make {majority_errors} training "
            "errors."
        ),
        (
            f"Errors by feature: {', '.join(str(value) for value in error_values)}. "
            "All feature-value groups choose the same majority class."
            if len(error_values) == 1 and all_rules_predict_majority
            else "Feature-value groups do not all choose the same majority class."
        ),
        (
            "Therefore every OneR feature predicts only the training majority "
            "class, and each has the same error count as the majority-class "
            "baseline. The first feature in the dataset column order wins the "
            "tie; this is a deterministic tie-break, not evidence that it is "
            "more informative."
            if len(error_values) == 1 and all_rules_predict_majority
            else "The selected feature is the one with the fewest training errors."
        ),
        f"Selected feature: {one_r_model.feature}",
        "Per-feature majority rules:",
        one_r_errors.loc[:, ["Feature", "Training Errors", "Rules"]].to_string(
            index=False
        ),
        (
            f"Observed split: {majority_class} has {int(majority_counts.iloc[0])} "
            f"training rows; the other three classes total {majority_errors}. "
            "This class imbalance explains why the majority rule is so dominant."
        ),
        "",
        "DECISION TREE: WHY THE DEPTH-FIVE TREE MISSES GOOD AND VGOOD",
        (
            f"Training support: good={int(y_train.eq('good').sum())}, "
            f"vgood={int(y_train.eq('vgood').sum())}; "
            f"unacc={int(y_train.eq('unacc').sum())}."
        ),
        (
            f"The original tree is capped at depth 5 and grew to "
            f"{classifier.get_depth()} levels with {classifier.get_n_leaves()} "
            f"leaves. On the held-out test set its good recall is "
            f"{baseline_tree['Good recall']:.3f} and vgood recall is "
            f"{baseline_tree['Vgood recall']:.3f}."
        ),
        (
            f"A depth-8 diagnostic, on the same split, grew to "
            f"{int(deeper_tree['Leaves'])} leaves and achieved good recall "
            f"{deeper_tree['Good recall']:.3f}, vgood recall "
            f"{deeper_tree['Vgood recall']:.3f}, and accuracy "
            f"{deeper_tree['Accuracy']:.3f}."
        ),
        (
            "The depth-five cap is the direct limitation: the shallower tree "
            "runs out of splits before making leaves that distinguish the rarer "
            "classes. Entropy reduction also favors splits that improve the "
            "majority classes, so the small good/vgood groups need more "
            "specific feature combinations. The depth-eight result is an "
            "additional diagnostic configuration; the depth-five baseline "
            "remains in the comparison."
        ),
        "",
        "DECISION TREE FEATURE IMPORTANCE",
        "Importances from one-hot category columns are summed by original feature.",
        feature_importance.to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        ),
        "",
        "HOW TO READ THE RESULTS",
        "- kNN uses one-hot encoding and scaling; it works well when similar car profiles share labels.",
        "- OneR is easy to explain but only learns one feature and is strongly affected by class imbalance here.",
        "- CategoricalNB is efficient, but assumes conditional independence between attributes.",
        "- Decision trees can model feature interactions; a small depth improves readability but can miss rare classes.",
        "- Cross-validation uses training data only; the fixed test set remains reserved for the reported held-out results.",
        "",
        "GENERATED OUTPUTS",
        *[f"- {filename}" for filename in output_files],
        "",
    ]
    return "\n".join(report_sections)


def main() -> None:
    """Execute preprocessing, EDA, all classifiers, and result exports."""
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("CAR EVALUATION | MACHINE LEARNING CLASSIFICATION")
    print("UCI dataset | stratified holdout + five-fold cross-validation")
    print("=" * 78)
    data = load_dataset(DATA_PATH)
    run_exploration(data, results_dir)
    X_train, X_test, y_train, y_test = split_dataset(data)
    _print_section("02", "Shared stratified split")
    print(f"Training rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print("Random state: 42 | Test size: 20% | Stratify: target class")
    print("\nTraining class counts:")
    print(y_train.value_counts().reindex(CLASS_NAMES, fill_value=0).to_string())

    knn_models = train_knn_models(X_train, y_train)
    one_r_model, one_r_errors = fit_one_r(X_train, y_train)
    plot_one_r_errors(one_r_errors, results_dir / "oner_feature_errors.png")
    naive_bayes = create_naive_bayes_model()
    naive_bayes.fit(X_train, y_train)
    decision_tree = create_decision_tree()
    decision_tree.fit(X_train, y_train)
    save_tree_visualization(decision_tree, results_dir / "decision_tree.png")
    feature_importance = save_tree_feature_importance(
        decision_tree,
        results_dir / "decision_tree_feature_importance.csv",
        results_dir / "decision_tree_feature_importance.png",
    )

    deeper_tree = create_decision_tree(max_depth=8)
    deeper_tree.fit(X_train, y_train)
    deeper_tree_predictions = deeper_tree.predict(X_test)
    deeper_tree_report = classification_report(
        y_test,
        deeper_tree_predictions,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    baseline_tree_report = classification_report(
        y_test,
        decision_tree.predict(X_test),
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    tree_diagnostics = pd.DataFrame(
        [
            {
                "Configuration": "max_depth=5",
                "Leaves": decision_tree.named_steps["classifier"].get_n_leaves(),
                "Accuracy": accuracy_score(y_test, decision_tree.predict(X_test)),
                "Good recall": baseline_tree_report["good"]["recall"],
                "Vgood recall": baseline_tree_report["vgood"]["recall"],
            },
            {
                "Configuration": "max_depth=8",
                "Leaves": deeper_tree.named_steps["classifier"].get_n_leaves(),
                "Accuracy": accuracy_score(y_test, deeper_tree_predictions),
                "Good recall": deeper_tree_report["good"]["recall"],
                "Vgood recall": deeper_tree_report["vgood"]["recall"],
            },
        ]
    )

    _print_section("03", "Cross-validation on training data")
    cv_estimators = {
        **{
            f"k-Nearest Neighbors (k={k})": knn_models[k]
            for k in K_VALUES
        },
        "Categorical Naive Bayes": naive_bayes,
        "Decision Tree (depth=5)": decision_tree,
        "Decision Tree (depth=8 diagnostic)": deeper_tree,
    }
    folds = create_stratified_folds()
    cv_summary = pd.concat(
        [
            cross_validate_estimators(cv_estimators, X_train, y_train, folds),
            cross_validate_one_r(X_train, y_train, folds),
        ],
        ignore_index=True,
    )
    cv_summary.to_csv(
        results_dir / "cross_validation_summary.csv",
        index=False,
        float_format="%.4f",
    )
    plot_cross_validation_stability(
        cv_summary, results_dir / "cross_validation_stability.png"
    )
    print(
        cv_summary.to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )
    print(
        "\nFold means and standard deviations are training-only; "
        "the held-out test split is unchanged."
    )

    _print_section("04", "OneR training rules and class-balance explanation")
    print(
        f"Training majority: {y_train.value_counts().idxmax()} "
        f"({y_train.value_counts().max()}/{len(y_train)} rows); "
        f"majority-only errors: {len(y_train) - y_train.value_counts().max()}."
    )
    print(
        one_r_errors.loc[
            :,
            [
                "Feature",
                "Training Errors",
                "Training Error Rate",
                "Predicted Classes",
                "Rules",
            ],
        ].to_string(index=False)
    )
    print(
        f"\nSelected feature: {one_r_model.feature}. All feature values have "
        f"the same majority class on this training split, so their errors tie; "
        "the first feature in column order wins deterministically."
    )
    print(
        f"Selected-feature rules: {one_r_model.rules}; "
        f"unseen values default to {one_r_model.default_class}."
    )

    _print_section("05", "Decision-tree depth and feature-importance analysis")
    print(
        tree_diagnostics.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    print(
        "\nThe original depth-five model is preserved in the main test comparison. "
        "The depth-eight run is a controlled diagnostic for minority-class recall."
    )
    print("\nAggregated feature importance (one-hot columns grouped by source feature):")
    print(
        feature_importance.to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )

    _print_section("06", "Held-out test evaluation")
    evaluations: list[dict[str, Any]] = []
    for k in K_VALUES:
        evaluations.append(
            evaluate_predictions(
                model_id=f"knn_k{k}",
                algorithm="k-Nearest Neighbors",
                configuration=f"k={k}",
                y_true=y_test,
                y_pred=knn_models[k].predict(X_test),
                class_names=CLASS_NAMES,
            )
        )
    evaluations.append(
        evaluate_predictions(
            model_id="one_r",
            algorithm="OneR",
            configuration=f"feature={one_r_model.feature}",
            y_true=y_test,
            y_pred=one_r_model.predict(X_test),
            class_names=CLASS_NAMES,
        )
    )
    evaluations.append(
        evaluate_predictions(
            model_id="categorical_naive_bayes",
            algorithm="Categorical Naive Bayes",
            configuration="OrdinalEncoder + CategoricalNB",
            y_true=y_test,
            y_pred=naive_bayes.predict(X_test),
            class_names=CLASS_NAMES,
        )
    )
    evaluations.append(
        evaluate_predictions(
            model_id="decision_tree",
            algorithm="Decision Tree",
            configuration="entropy, max_depth=5, one-hot encoding",
            y_true=y_test,
            y_pred=decision_tree.predict(X_test),
            class_names=CLASS_NAMES,
        )
    )
    evaluations.append(
        evaluate_predictions(
            model_id="decision_tree_depth8",
            algorithm="Decision Tree",
            configuration="entropy, max_depth=8, one-hot encoding",
            y_true=y_test,
            y_pred=deeper_tree_predictions,
            class_names=CLASS_NAMES,
        )
    )

    comparison = pd.DataFrame(evaluations)
    comparison["Configuration Label"] = (
        comparison["Algorithm"] + " (" + comparison["Configuration"] + ")"
    )
    comparison.loc[:, METRIC_COLUMNS].to_csv(
        results_dir / "model_comparison.csv", index=False, float_format="%.4f"
    )
    plot_accuracy_comparison(comparison, results_dir / "accuracy_comparison.png")
    plot_model_metrics_comparison(
        comparison, results_dir / "model_metrics_comparison.png"
    )
    plot_confusion_matrices(evaluations, CLASS_NAMES, results_dir)

    _print_section("07", "Final held-out comparison")
    print(
        comparison.loc[:, METRIC_COLUMNS]
        .sort_values(["Accuracy", "F1-score"], ascending=False)
        .to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    best = comparison.sort_values(
        ["Accuracy", "F1-score"], ascending=False, kind="stable"
    ).iloc[0]
    print(
        f"\nBest test-set configuration: {best['Algorithm']} "
        f"({best['Configuration']}) with accuracy {best['Accuracy']:.4f}."
    )
    confusion_images = [
        results_dir
        / (
            "confusion_matrix_"
            + re.sub(r"[^a-z0-9]+", "_", result["model_id"].lower()).strip("_")
            + ".png"
        )
        for result in evaluations
    ]
    visualization_files = [
        "class_distribution.png",
        "feature_distributions.png",
        "oner_feature_errors.png",
        "decision_tree.png",
        "decision_tree_feature_importance.png",
        "accuracy_comparison.png",
        "model_metrics_comparison.png",
        "cross_validation_stability.png",
        *[path.name for path in confusion_images],
    ]
    missing_visualizations = [
        filename
        for filename in visualization_files
        if not (results_dir / filename).is_file()
        or (results_dir / filename).stat().st_size == 0
    ]
    if missing_visualizations:
        raise OSError(
            "Visualization files were not created correctly: "
            + ", ".join(missing_visualizations)
        )

    report_path = results_dir / "report.txt"
    report_path.write_text(
        _build_report(
            data=data,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            comparison=comparison,
            cv_summary=cv_summary,
            one_r_model=one_r_model,
            one_r_errors=one_r_errors,
            tree_diagnostics=tree_diagnostics,
            decision_tree=decision_tree,
            feature_importance=feature_importance,
            output_files=[
                *visualization_files,
                "model_comparison.csv",
                "cross_validation_summary.csv",
                "decision_tree_feature_importance.csv",
                "report.txt",
            ],
        ),
        encoding="utf-8",
    )
    if report_path.stat().st_size == 0:
        raise OSError(f"Results report was not written correctly: {report_path}")
    print(f"\nReport: {report_path}")
    print(f"All verified visualizations and result tables: {results_dir}")


if __name__ == "__main__":
    main()
