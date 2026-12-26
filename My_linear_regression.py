import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "marks": [35, 42, 50, 55, 65, 70, 78, 85, 90, 95]
}
df=pd.DataFrame(data)
X=df[["hours"]]
y=df["marks"]
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)
model=LinearRegression()
model.fit(X_train,y_train)
predict=model.predict(X_test)
print(df.describe())
print(predict)