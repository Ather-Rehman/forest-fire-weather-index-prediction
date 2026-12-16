from flask import Flask, render_template, request
import pickle
import pandas as pd
from pathlib import Path

application = Flask(__name__)
app = application

# Get project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model and standard scaler
with open(BASE_DIR / "models" / "scaler.pkl", "rb") as f:
    standard_scaler = pickle.load(f)

with open(BASE_DIR / "models" / "model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/prediction", methods=["GET", "POST"])
def predict_datapoint():

    if request.method == "POST":

        Temperature = float(request.form.get("Temperature"))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))

        # Create DataFrame
        data = pd.DataFrame(
            [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]],
            columns=[
                "Temperature", "RH", "Ws", "Rain",
                "FFMC", "DMC", "ISI", "Classes", "Region"
            ]
        )

        # Scale input data
        input_scaled_data = standard_scaler.transform(data)

        # Predict FWI
        result = model.predict(input_scaled_data)

        return render_template("home.html", result=result[0])

    return render_template("home.html")


if __name__ == "__main__":
    app.run(debug=False)
