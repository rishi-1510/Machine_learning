import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'Hours':[1,2,3,4,5,6,7,8],
    'Pass':[0,0,0,0,1,1,1,1]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Predicted Values : ", y_pred)
print("Accuracy : ", accuracy)

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix")
print(cm)

new_value = pd.DataFrame({'Hours' : [5]})
prediction = model.predict(new_value)

print("Prediction for 5 Hours:", prediction[0])

plt.scatter(X['Hours'], y)

plt.xlabel("Hours Studied")
plt.ylabel("Pass/Fail")

plt.title("Logistic Regression")

plt.show()
