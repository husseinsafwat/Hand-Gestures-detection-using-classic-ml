# Hand Gesture Landmark Detection

This project implements a robust pipeline for classifying hand gestures using 21 3D landmarks. It leverages custom feature engineering and MLflow for experiment tracking and model selection.

---

## 🏗️ Technical Architecture

The system utilizes two primary preprocessing strategies to extract spatial relationships from hand coordinates:

### 1. Spatial Normalization (`LandmarkProcessor`)

* **Z-Axis Removal:** Strips depth information to focus on 2D planar movement.
* **Wrist Centering:** Subtracts the wrist landmark (index 0) from all points to ensure translation invariance.
* **Dimensionality:** Reduces the raw input to a centered 40-feature vector.

### 2. Geometric Feature Engineering (`HandDistanceDirectionTransformer`)

* **Pairwise Distances:** Calculates all 210 Euclidean distances between landmarks to capture hand "shape."
* **Directional Signs:** Extracts the relative direction (positive/negative) of landmarks from the wrist (**$x, y$** planes).
* **Refinement:** Uses **PCA** to condense the high-dimensional geometric features while preserving variance.

---

## 📊 Model Performance Comparison

Based on the MLflow experiment results, here is the performance breakdown of the tuned pipelines:

| **Model Name** | **Best CV Score** | **Validation Accuracy** |
| -------------------- | ----------------------- | ----------------------------- |
| **LinearSVM**  | 0.9870                  | **0.9922**              |
| **XGBoost**    | 0.9831                  | 0.9875                        |
| **QDA**        | 0.9735                  | 0.9758                        |

---

## 🚀 Final Model Selection & Deployment

The **LinearSVM** model was selected for deployment for the following reasons:

1. **Superior Accuracy:** It achieved the highest validation accuracy of  **99.22%** , outperforming the more complex XGBoost ensemble.
2. **Generalization:** It maintained the highest `best_cv_score`, suggesting the model is stable and not overfitted to a specific split.
3. **Efficiency:** Combined with the `HandDistanceDirectionTransformer` and `StandardScaler`, the linear kernel provides high-speed inference suitable for real-time gesture recognition.
