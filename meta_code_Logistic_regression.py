import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "pass":  [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]  # 0 = Fail, 1 = Pass
}

df = pd.DataFrame(data)

X = df[["hours"]]
y = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Actual:", list(y_test))
print("Predicted:", list(predictions))
print("Accuracy:", accuracy_score(y_test, predictions))

# Pudhu student
new_student = pd.DataFrame({"hours": [3.5]})
print("3.5 hours, pass-a?", model.predict(new_student))
print("Probability:", model.predict_proba(new_student))