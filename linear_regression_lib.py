import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'Hours' : [1, 2, 3, 4, 5, 6, 7, 8],
    'Marks' : [15, 25, 35, 45, 55, 65, 75, 85]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size = 0.3, random_state = 42
)

model = LinearRegression()

# train model
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Predicted values : ", y_pred)
print("MSE : ", mse)
print("R2 Score : ", r2)

# predict new values
new_value = model.predict([[11]])
print("Prediction for 11 hours : ", new_value[0])

plt.scatter(X_train, y_train, label="Training Data")
plt.scatter(X_test, y_test, label="Testing Data")

plt.plot(X, model.predict(X), label='Regression Line')

plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Linear Regression")
plt.legend()

plt.show()
