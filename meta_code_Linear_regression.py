import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Step 1: Data create pandrom
data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "marks": [35, 42, 50, 55, 65, 70, 78, 85, 90, 95]
}

df = pd.DataFrame(data)
print(df)
print(df.describe())

# Step 2: X = input, y = output
X = df[["hours"]]
y = df["marks"]

# Step 3: Data va train and test nu pirikrom
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train data:")
print(X_train)
print("Test data:")
print(X_test)

# Step 4: Model create panni train pandrom
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Test data vechu predict panni check pandrom
predictions = model.predict(X_test)
print("Actual marks:", list(y_test))
print("Predicted marks:", predictions)

error = mean_absolute_error(y_test, predictions)
print("Average error:", error)

# Step 6: Namma own-a question kekalam
new_student = pd.DataFrame({"hours": [6.5]})
result = model.predict(new_student)
print("6.5 hours padicha predicted marks:", result[0])