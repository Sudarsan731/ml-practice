import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split
le=LabelEncoder()
df=pd.read_csv("students.csv")
df=df.drop_duplicates()
df["age"]=df["age"].fillna(df["age"].median())
df["gender"]=["M", "F", "M", "F", "M", "F", "M", "F"]
df["gender"]=le.fit_transform(df["gender"])
X=df[["hours","age","gender","sleep"]]
y=df["pass"]
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
    )
model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,y_train)
pred=model.predict(X_test)
print("actual",list(y_test))
print("precit",list(pred))
print("score for each feature",model.feature_importances_)
