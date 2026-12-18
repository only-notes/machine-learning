# Step 1: Identify the problem type, either Regression or Clasification.

# To hide the TensorFlow INFO and WARNING logs, set the TF_CPP_MIN_LOG_LEVEL environment variable to '2' before importing tensorflow.
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Step 2: Loading and exploring the dataset
from sklearn.datasets import load_diabetes
data = load_diabetes()
print("Rows and Cols:", data.data.shape)
print("Features Names:", data.feature_names)

# Step 3 & 4: Data preprocessing and Selecting Features and target.
import numpy as np
X = data.data.astype(np.float32)
y = data.target.astype(np.float32)

# Step 5: Spliting traning (80%) and testing data (20%).
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Selecting and Traning a model.
import tensorflow as tf

tf.random.set_seed(42)

# Optional preprocessing layer only for training features.
normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(X_train)

# Buind linear regression model.
model = tf.keras.Sequential([
    tf.keras.Input(shape=(10,)),
    normalizer,
    tf.keras.layers.Dense(1)
]) 

# Configure optimizer & loss function.
model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.5),
    loss = tf.keras.losses.MeanSquaredError(),
    metrics = [tf.keras.metrics.MeanAbsoluteError()]
)

# train model.
model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)

# Step 7: Making prediction.
y_pred = model.predict(X_test, verbose=0).flatten()

# Step 8: Evaluating the model (comparing y_pred with y_test to check accuracy).
from sklearn.metrics import mean_squared_error, r2_score
result = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
print("TF Evaluation: ", result)
print("MSE: ", mean_squared_error(y_test, y_pred))
print("R2Score: ", r2_score(y_test, y_pred))