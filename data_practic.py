import pandas as pd

df = pd.read_csv("students.csv")
df["age"]=df["age"].fillna(df["age"].median())
print(df)
print(df.duplicated().sum())
