import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Data
# -------------------------------
X = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
y = np.array([0, 0, 0, 1, 1, 1])

# -------------------------------
# Linear Model (for comparison)
# -------------------------------
linear_pred = 0.3 * X + 0.2

# -------------------------------
# Sigmoid Function
# -------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-10, 10, 100)
sig = sigmoid(z)

# -------------------------------
# Logistic Model
# -------------------------------
def logistic_model(X, w, b):
    return sigmoid(w * X + b)

# Initial values
w = 0
b = 0
lr = 0.1

# -------------------------------
# Training
# -------------------------------
for i in range(1000):
    z_train = w * X + b
    pred = sigmoid(z_train)

    dw = np.mean((pred - y) * X)
    db = np.mean(pred - y)

    w -= lr * dw
    b -= lr * db

# Predictions
prob = sigmoid(w * X + b)
predicted_class = (prob >= 0.5).astype(int)

# Sklearn model
model = LogisticRegression()
model.fit(X, y)
lib_pred = model.predict(X)

# -------------------------------
# Plot ALL in ONE FIGURE
# -------------------------------
plt.figure(figsize=(12,10))

# 1. Data Points
plt.subplot(3,2,1)
plt.scatter(X, y)
plt.title("Data Points")
plt.xlabel("X")
plt.ylabel("Class")

# 2. Linear Model
plt.subplot(3,2,2)
plt.scatter(X, y)
plt.plot(X, linear_pred, linestyle='--')
plt.title("Linear Model")

# 3. Sigmoid Curve
plt.subplot(3,2,3)
plt.plot(z, sig)
plt.title("Sigmoid Function")

# 4. Logistic Model
plt.subplot(3,2,4)
plt.scatter(X, y)
plt.plot(X, prob)
plt.title("Logistic Model")

# 5. Decision Boundary
plt.subplot(3,2,5)
plt.scatter(X, y)
plt.plot(X, prob)
plt.axhline(0.5, linestyle='--')
plt.title("Decision Boundary")

# 6. Predictions vs Actual
plt.subplot(3,2,6)
plt.scatter(X, y, label="Actual")
plt.scatter(X, predicted_class, marker='x', label="Predicted")
plt.title("Predictions vs Actual")
plt.legend()

plt.tight_layout()
plt.show()

# -------------------------------
# Terminal Output
# -------------------------------
print("Trained w:", w)
print("Trained b:", b)
print("Predictions:", predicted_class.flatten())
print("Actual:", y)
print("Accuracy:", np.mean(predicted_class.flatten() == y))
print("Sklearn Predictions:", lib_pred)