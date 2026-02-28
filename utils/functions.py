import matplotlib.pyplot as plt
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.data
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report
from copy import deepcopy

def _draw_hand(points_2d, label, ax):
    """
    Draws 21 hand landmarks and their connections on a given axes.
    
    :param points_2d: NumPy array of shape (21, 2) — x, y only
    :param label: Label for the hand gesture
    :param ax: Matplotlib axes object to plot on
    """
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),           # Index
        (5, 9), (9, 10), (10, 11), (11, 12),      # Middle
        (9, 13), (13, 14), (14, 15), (15, 16),    # Ring
        (13, 17), (17, 18), (18, 19), (19, 20),   # Pinky
        (0, 17)                                     # Palm base
    ]

    for connection in HAND_CONNECTIONS:
        x = [points_2d[connection[0], 0], points_2d[connection[1], 0]]
        y = [points_2d[connection[0], 1], points_2d[connection[1], 1]]
        ax.plot(x, y, color='#2ecc71', linewidth=2, zorder=1)

    ax.scatter(points_2d[:, 0], points_2d[:, 1], c='#e74c3c', s=50,
               edgecolors='white', zorder=2)

    for i, (px, py) in enumerate(points_2d):
        ax.annotate(str(i), (px, py), textcoords="offset points",
                    xytext=(0, 5), ha='center', fontsize=6)

    ax.invert_yaxis()
    ax.set_title(f"Label: {label}", fontsize=10)
    ax.grid(True)
    ax.set_aspect('equal')


def _preprocess_row(row_features):
    """
    Takes a 1D array of 63 features (21 landmarks × 3 coords: x, y, z),
    reshapes to (21, 3), and drops the z-axis to return shape (21, 2).
    
    :param row_features: NumPy array of shape (63,)
    :return: NumPy array of shape (21, 2) — x, y only
    """
    points_3d = row_features.reshape(21, 3)   # (21, 3) -> [x, y, z]
    points_2d = points_3d[:, :2]              # drop z -> [x, y]
    return points_2d


def visualize_hand_landmarks1(df):
    """
    Takes a full DataFrame (63 features + 1 label column as last column),
    picks one sample per label, preprocesses each row (drops z-axis),
    draws the hand landmarks, and returns the figure.
    
    :param df: pandas DataFrame with 63 feature columns and 1 label column (last)
    :return: matplotlib Figure object
    """
    # Pick one sample per label
    samples_df = df.groupby(df.columns[-1]).head(1).reset_index(drop=True)

    num_samples = len(samples_df)
    num_cols = 5
    num_rows = (num_samples + num_cols - 1) // num_cols

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 3 * num_rows))

    # Flatten axes safely
    if num_samples == 1:
        axes_flat = [axes]
    elif num_rows == 1:
        axes_flat = list(axes)
    else:
        axes_flat = axes.flatten()

    for i in range(num_samples):
        row_features = samples_df.iloc[i, :-1].values   # 63 features
        label = samples_df.iloc[i, -1]                   # label

        points_2d = _preprocess_row(row_features)        # drop z
        _draw_hand(points_2d, label, axes_flat[i])       # draw

    # Hide unused subplots
    for j in range(num_samples, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    fig.suptitle("Hand Landmarks Visualization", fontsize=16, y=1.02)

    return fig




def run_experiment(
    exp_id,
    pipeline,
    param_distributions,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    n_iter=50,
    cv=5,
    scoring="accuracy",
    parent_run_name="Parent Experiment",
    child_run_name="Model Experiment",
    random_seed=42):
    """
    Runs a full MLflow experiment with parent/child runs.

    Parameters
    ----------
    exp_id : str
        MLflow experiment ID.
    pipeline : sklearn.pipeline.Pipeline
        Preprocessing + model pipeline.
    param_distributions : dict
        Hyperparameter search space for RandomizedSearchCV.
    X_train, y_train : array-like
        Training data and labels.
    X_val, y_val : array-like
        Validation data and labels.
    X_test, y_test : array-like
        Test data and labels.
    n_iter : int
        Number of iterations for RandomizedSearchCV.
    cv : int
        Number of cross-validation folds.
    scoring : str
        Scoring metric for RandomizedSearchCV.
    parent_run_name : str
        Name for the parent MLflow run.
    child_run_name : str
        Name for the child (nested) MLflow run.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    best_model : estimator
        The best model found by RandomizedSearchCV.
    result : mlflow.models.EvaluationResult
        MLflow evaluation result object.
    """


    with mlflow.start_run(
        experiment_id=exp_id,
        run_name=parent_run_name
    ) as parent_run:

        if isinstance(X_train, pd.DataFrame):
            train_dataset = mlflow.data.from_pandas(X_train, name="Training Data")
        else:
            train_dataset = mlflow.data.from_pandas(
                pd.DataFrame(X_train), name="Training Data"
            )
        mlflow.log_input(train_dataset, context="training")

        # ---------------------------------------------------------
        # 1b. Log general experiment info as tags
        #     Tags are searchable metadata in the MLflow UI
        # ---------------------------------------------------------
        mlflow.set_tags({
            "pipeline_steps": str([step[0] for step in pipeline.steps]),
            "task": "classification",
            "search_type": "RandomizedSearchCV"
        })

        # ========================================================
        # 2. CHILD (NESTED) RUN
        #    - Contains the actual training, tuning, and evaluation
        #    - nested=True links it under the parent run
        # ========================================================
        with mlflow.start_run(
            run_name=child_run_name,
            nested=True
        ):

            # -----------------------------------------------------
            # 2a. RandomizedSearchCV Setup
            #     - pipeline: your full preprocessing + model pipeline
            #     - param_distributions: search space for hyperparams
            #     - n_iter: how many random combinations to try
            #     - cv: k-fold cross validation
            #     - scoring: metric to optimize
            #     - n_jobs=-1: use all CPU cores
            # -----------------------------------------------------
            search = RandomizedSearchCV(
                estimator=deepcopy(pipeline),
                param_distributions=param_distributions,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                random_state=random_seed,
                verbose=1
            )

            # -----------------------------------------------------
            # 2b. Fit the search on training data
            #     This trains n_iter * cv models internally
            #     and picks the best combination
            # -----------------------------------------------------
            print("The model is Training.........")
            search.fit(X_train, y_train)
            print("Model Finished Training successfully!")
            best_model = search.best_estimator_

            # -----------------------------------------------------
            # 2c. Log best hyperparameters
            #     These are the params that gave the best CV score
            # -----------------------------------------------------
            mlflow.log_params(search.best_params_)
            print("Best Model params logs sucessfully!")

            # -----------------------------------------------------
            # 2d. Log search configuration
            #     Useful to reproduce the experiment later
            # -----------------------------------------------------
            mlflow.log_params({
                "n_iter": n_iter,
                "cv_folds": cv,
                "scoring": scoring,
                "random_seed": random_seed
            })
            print("Randomized Search params logged sucessfully!")

            # -----------------------------------------------------
            # 2e. Compute and log metrics on all splits
            #     - best_cv_score: best cross-validation score
            #     - val_accuracy/f1: performance on validation set
            #     - test_accuracy/f1: performance on held-out test set
            # -----------------------------------------------------
            val_pred = best_model.predict(X_val)
            test_pred = best_model.predict(X_test)

            mlflow.log_metrics({
                "best_cv_score": search.best_score_,
                "val_accuracy": accuracy_score(y_val, val_pred),
                "val_f1_weighted": f1_score(y_val, val_pred, average="weighted"),
                "test_accuracy": accuracy_score(y_test, test_pred),
                "test_f1_weighted": f1_score(y_test, test_pred, average="weighted")
            })
            print("Metrics for validation logged sucessfully!")

            # -----------------------------------------------------
            # 2f. Log the full pipeline (preprocessing + model) as artifact
            #     mlflow.sklearn.log_model() serializes the entire pipeline
            #     so you can load it later with mlflow.sklearn.load_model()
            # -----------------------------------------------------
            mlflow.sklearn.log_model(best_model, "model")
            print("Best Model logged successfully!")

            # -----------------------------------------------------
            # 2g. Log classification report as a text artifact
            #     Saves detailed per-class precision, recall, f1
            # -----------------------------------------------------
            report = classification_report(y_test, test_pred)
            with open("classification_report.txt", "w") as f:
                f.write(report)
            mlflow.log_artifact("classification_report.txt")
            print("Classification Report saved!!")

            # -----------------------------------------------------
            # 2h. MLflow Evaluate
            #     - Creates an evaluation dataset with predictions & targets
            #     - model_type="classifier" generates:
            #       - confusion matrix
            #       - per-class metrics
            #       - ROC curves (if applicable)
            #     - All logged automatically as artifacts
            # -----------------------------------------------------
            eval_data = pd.DataFrame(X_test) if not isinstance(X_test, pd.DataFrame) else X_test.copy()
            eval_data["label"] = y_test
            eval_data["predictions"] = test_pred

            pd_dataset = mlflow.data.from_pandas(
                eval_data,
                predictions="predictions",
                targets="label",
                name="Evaluation Data"
            )

            result = mlflow.evaluate(
                data=pd_dataset,
                predictions=None,
                model_type="classifier"
            )
            print("The run Completed Sucessfully!")

    return best_model, result