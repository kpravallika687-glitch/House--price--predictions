import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = pd.read_csv("boston.csv")

X = data.drop("MEDV", axis=1)
y = data["MEDV"]

model = LinearRegression()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("Model saved successfully!")