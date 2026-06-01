import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'Hours':[1,2,3,4,5,6,7,8],
    'Pass':[0,0,0,0,1,1,1,1]
}

df = pd.DataFrame(data)
#
X = df[['Hours']]
y = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

X_train = X_train.values
X_test = X_test.values
y_train = y_train.values

k = 3
y_pred = []

for test_point in X_test:
    distances = []
    for i in range(len(X_train)):
        distance = np.sqrt(np.sum((test_point-X_train[i])**2))
        distances.append((distance, y_train[i]))
    distances.sort(key=lambda x:x[0])
    neighbours = distances[:k]
    labels = [neighbour[1] for neighbour in neighbours]
    prediction = max(set(labels), key=labels.count)
    y_pred.append(prediction)

accuracy = accuracy_score(y_test, y_pred)

print("Predicted Values :", y_pred)
print("Accuracy :", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix")
print(cm)

# predict new value
new_point = np.array([5])
distances = []

for i in range(len(X_train)):
    distance = np.sqrt(np.sum((new_point-X_train[i])**2))
    distances.append((distance, y_train[i]))
distances.sort(key=lambda x: x[0])
neighbours = distances[:k]
labels = [neighbour[1] for neighbour in neighbours]
prediction = max(set(labels), key=labels.count)

print("\nPrediction for 5 Hours :", prediction)

plt.scatter(df['Hours'], df['Pass'])

plt.xlabel("Hours Studied")
plt.ylabel("Pass/Fail")
plt.title("KNN From Scratch")

plt.show()
