# PSCSPS512 – Machine Learning Practical

A beginner-friendly practical guide and reference repository for **PSCSPS512 (Machine Learning Practical)** using **Python 3.12**, **TensorFlow 2.22 (Keras 3)**, and **Scikit-learn**.

---

## 1. Understanding the Machine Learning Practical Flow

Every Machine Learning practical follows a structured pipeline from raw data to final evaluation:

```text
[1. Problem] ──► [2. Load Data] ──► [3. Preprocess & Select X, y] ──► [4. Train/Test Split]
                                                                               │
                                                                               ▼
[8. Interpret] ◄── [7. Evaluate] ◄── [6. Predict] ◄──────────────────── [5. Train Model]
```

Below is one continuous example—**predicting diabetes progression using Linear Regression**—showing how data flows through every step.

---

### Step 1: Understanding the Problem

Before writing any model code, identify the type of prediction required:

* **Regression:** Predicting a continuous numeric value (e.g., disease progression score, house price, fuel efficiency).
* **Classification:** Predicting a discrete category (e.g., flower species, handwritten digit `0–9`, clothing item).

In the **Diabetes Dataset**, we predict a **numeric disease progression score** one year after baseline medical measurements. Because the target is a continuous number, this is a **Regression** problem.

```python
from sklearn.datasets import load_diabetes

# Load dataset metadata to inspect the problem type
data = load_diabetes()
print("Problem Type: Regression (continuous target values)")
print("Sample target values (first 5 patients):", data.target[:5])
```

---

### Step 2: Loading and Exploring the Dataset

Load the dataset and inspect its dimensions, feature names, and sample values. The Diabetes dataset contains **442 patients** and **10 medical measurements** per patient.

| Patient | Age | BMI | Blood Pressure (`bp`) | ... (7 more columns) | Disease Progression (Target) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Patient 1 | 0.038 | 0.062 | 0.022 | ... | **151.0** |
| Patient 2 | -0.002 | -0.051 | -0.026 | ... | **75.0** |
| Patient 3 | 0.085 | 0.044 | -0.006 | ... | **141.0** |

```python
print("Dataset shape (rows, features):", data.data.shape)  # (442, 10)
print("Feature names:", data.feature_names)
```

---

### Step 3: Data Preprocessing & Selecting Features and Target

Separate the dataset into:
* **Features (`X`):** The input columns used to make predictions (10 medical measurements).
* **Target / Label (`y`):** The output column we want to predict (disease progression score).

Data preprocessing handles missing values, encodes categories, and scales numeric ranges. Converting arrays to `float32` ensures clean compatibility with TensorFlow 2.22.

```python
import numpy as np

X = data.data.astype(np.float32)    # 10 input features per patient
y = data.target.astype(np.float32)  # 1 target score per patient
```

---

### Step 4: Splitting Training and Testing Data

To verify that a model learns general patterns instead of memorizing the dataset, split the data into two separate sets:
* **Training Set (80%):** Used to train the model (`X_train`, `y_train`).
* **Testing Set (20%):** Held back as unseen data (`X_test`, `y_test`) to evaluate real-world performance.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

### Step 5: Selecting and Training a Model

**Training** feeds `X_train` and `y_train` into a model so it learns the mathematical weights linking inputs to outputs. In TensorFlow 2.22 / Keras 3, Linear Regression is built using an explicit `Input` layer, a `Normalization` layer (adapted only on training data), and a single `Dense(1)` output layer:

```python
import tensorflow as tf

tf.random.set_seed(42)

normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(X_train)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(10,)),
    normalizer,
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.5),
    loss=tf.keras.losses.MeanSquaredError(),
    metrics=[tf.keras.metrics.MeanAbsoluteError()]
)

model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)
```

---

### Step 6: Making Predictions

**Prediction** passes unseen test data (`X_test`) through the trained model to generate estimated scores. Calling `.flatten()` converts TensorFlow's `(89, 1)` output into a 1D array matching `y_test`:

```python
y_pred = model.predict(X_test, verbose=0).flatten()
```

---

### Step 7: Evaluating the Model

**Evaluation** compares predicted scores (`y_pred`) against actual scores (`y_test`).

| Test Patient | Actual Score (`y_test`) | Predicted Score (`y_pred`) | Error (`Actual - Predicted`) |
| :--- | :---: | :---: | :---: |
| Patient 1 | 219.0 | 141.2 | +77.8 |
| Patient 2 | 70.0 | 178.4 | -108.4 |
| Patient 3 | 202.0 | 136.5 | +65.5 |

Common regression metrics include **Mean Squared Error (MSE)** (lower is better) and **$R^2$ Score** (closer to `1.0` is better):

```python
from sklearn.metrics import mean_squared_error, r2_score

results = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
print("TF Evaluation:", results)
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

---

### Step 8: Understanding the Results

Interpret the evaluation metrics alongside visual plots (such as **Actual vs. Predicted** scatter plots):
* **Low MSE / High $R^2$:** The model captured a strong linear relationship between features and target.
* **High Error:** Indicates the need for better feature scaling, hyperparameter tuning (learning rate/epochs), or a more suitable algorithm.

---

## 2. Understanding Python for Machine Learning

**Python 3.12** serves as the readable control language for Machine Learning, while specialized C/C++-backed libraries handle the heavy numerical computation:

| Library | Core Role | Usage in This Syllabus |
| :--- | :--- | :--- |
| **NumPy** | Numerical operations | Fast arrays, casting to `float32`, matrix math, and array reshaping. |
| **Pandas** | Dataset handling | Loading CSV/external datasets (e.g., Auto MPG), inspecting tables (`DataFrame`), handling missing values. |
| **Matplotlib** | Data visualization | Plotting regression lines, decision boundaries, sample images, and training loss curves. |
| **Scikit-learn** | Classic ML & utilities | Built-in datasets (Diabetes, Iris, Moons, California Housing), `train_test_split`, scaling, SVM, Decision Trees, and evaluation metrics. |
| **TensorFlow** | ML & Deep Learning | Building and training neural networks, gradient-based models, and custom training loops via `tf.keras`. |

### How They Work Together in a Practical

1. **Pandas** or **Scikit-learn** loads the raw dataset.
2. **NumPy** converts and shapes arrays cleanly (`float32` for TensorFlow).
3. **Scikit-learn** splits train/test sets and provides classic ML models (SVM, Decision Trees) and evaluation metrics.
4. **TensorFlow** builds, compiles, and trains neural networks and gradient-based models.
5. **Matplotlib** visualizes predictions, accuracy, and loss curves.

---

## Environment Setup (Quick Reference)

```powershell
python -m venv ml_env
.\ml_env\Scripts\Activate.ps1
pip install tensorflow numpy pandas matplotlib scikit-learn
```