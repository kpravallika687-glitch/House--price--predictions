import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("boston.csv")

X = data.drop("MEDV", axis=1)
y = data["MEDV"]

model = LinearRegression()
model.fit(X, y)

sample = [0.00632,18.0,2.31,0,0.538,6.575,65.2,4.0900,1,296.0,15.3,396.90,4.98]

prediction = model.predict([sample])

print("Predicted House Price:", prediction[0])