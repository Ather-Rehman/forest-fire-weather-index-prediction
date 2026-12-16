from flask import Flask, render_template, request
import pickle
import pandas as pd

application = Flask(__name__)
app = application

## import ridge regresor model and standard scaler pickle
standard_scaler = pickle.load(open("models/scaler.pkl", 'rb'))
model = pickle.load(open("models/model.pkl", 'rb'))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/prediction", methods=["POST", 'GET'])
def predict_datapoint():
    if request.method == "POST":
        Temperature=float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))
        
        data = pd.DataFrame(
            data=[[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]], 
            columns=['Temperature','RH','Ws','Rain','FFMC','DMC','ISI','Classes', 'Region']
        )
        
        input_scaled_data = standard_scaler.transform(data)
        result = model.predict(input_scaled_data)
    
        return render_template("home.html", result = result[0])
        
    else:
        return render_template("home.html")
if __name__ == "__main__":
    app.run(debug=True)