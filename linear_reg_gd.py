import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'Hours' : [1, 2, 3, 4, 5, 6, 7, 8],
    'Marks' : [15, 25, 35, 45, 55, 65, 75, 85]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
x = X_train['Hours'].values
y_train = y_train.values

m = 0
b = 0
learning_rate = 0.01
epochs = 1000
n = len(x)

# gradient descent
for i in range(epochs):
    y_pred = m*x + b

    dm = (-2/n) * np.sum(x * (y_train - y_pred))
    db = (-2/n) * np.sum(y_train - y_pred)

    m = m - learning_rate*dm
    b = b - learning_rate*db

print("Slope : ", m)
print("Intercept", b)

y_pred = m*X_test['Hours'].values + b

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Predicted values :", y_pred)
print("MSE : ", mse)
print("R2 Score : ", r2)

new_value = m*11 + b
print("Prediction for 11 hours : ", new_value)

plt.scatter(X_train, y_train, label="Training Data")
plt.scatter(X_test, y_test, label="Testing Data")

plt.plot(
    X['Hours'],
    m * X['Hours'] + b,
    label="Regression Line"
)

plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Linear Regression From Scratch")
plt.legend()

plt.show()
