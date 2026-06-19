from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    rooms = float(request.form["rooms"])

    # Example values for other features
    sample = [[0.00632,18.0,2.31,0,0.538,rooms,65.2,4.09,1,296.0,15.3,396.9,4.98]]

    result = model.predict(sample)

    return render_template(
        "index.html",
        prediction_text=f"Predicted House Price: {result[0]:.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)