import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'Hours':[1,2,3,4,5,6,7,8],
    'Attendance':[50,55,60,65,75,80,85,90],
    'Pass':[0,0,0,0,1,1,1,1]
}

df = pd.DataFrame(data)

X = df[['Hours', 'Attendance']].values
y = df['Pass'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

def entropy(labels):
    classes = np.unique(labels)
    ent = 0
    for c in classes:
        p = np.sum(labels == c)/len(labels)
        ent -= p*np.log2(p)
    return ent

def information_gain(feature, y, threshold):
    parent_entropy = entropy(y)

    left = y[feature <= threshold]
    right = y[feature > threshold]

    if len(left)==0 or len(right)==0:
        return 0

    left_entropy = entropy(left)
    right_entropy = entropy(right)

    weighted_entropy = (
        len(left)/len(y) * left_entropy
        +
        len(right)/len(y) * right_entropy
    )
    return parent_entropy - weighted_entropy

best_gain = -1
best_feature = None
best_threshold = None

for col in range(X_train.shape[1]):
    feature = X_train[:, col]
    for threshold in feature:
        gain = information_gain(feature, y_train, threshold)
        if gain > best_gain:
            best_gain = gain
            best_feature = col
            best_threshold = threshold

print("Best Feature =", best_feature)
print("Best Threshold =", best_threshold)

y_pred = []

for row in X_test:
    if row[best_feature] <= best_threshold:
        y_pred.append(0)
    else:
        y_pred.append(1)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Predictions :", y_pred)
print("Accuracy :", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

# New Prediction
new_student = np.array([[5,70]])

if new_student[0][best_feature] <= best_threshold:
    prediction = 0
else:
    prediction = 1

print("\nPrediction for New Student :", prediction)
