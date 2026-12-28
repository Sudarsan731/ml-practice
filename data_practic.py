import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
df=pd.read_csv("students.csv")
df["age"]=df["age"].fillna(df["age"].median())
total=df.duplicated().sum()
df["gender"]=["M", "F", "M", "F", "M", "F", "M", "F"]
df["gender"]=le.fit_transform(df["gender"])
X=df[["hours","sleep","age","gender"]]
y=df["pass"]
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)
model=DecisionTreeClassifier(random_state=42)
model.fit(X_train,y_train)
predict=model.predict(X_test)
print("actual",list(y_test))
print("predicted",list(predict))
print("accuracy",accuracy_score(y_test,predict))
print(export_text(model, feature_names=list(X.columns)))