import os
import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the saved best model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    # Default values matching the 13 expected model columns
    inputs = {
        "age": 50,
        "sex": 1,
        "cp": 0,
        "trestbps": 130,
        "chol": 200,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 1,
        "oldpeak": 1.0,
        "slope": 1,
        "ca": 0,
        "thal": 2,
    }

    result = None
    error = None

    if request.method == "POST":
        try:
            inputs["age"] = int(request.form["age"])
            inputs["sex"] = int(request.form["sex"])
            inputs["cp"] = int(request.form["cp"])
            inputs["trestbps"] = int(request.form["trestbps"])
            inputs["chol"] = int(request.form["chol"])
            inputs["fbs"] = int(request.form["fbs"])
            inputs["restecg"] = int(request.form["restecg"])
            inputs["thalach"] = int(request.form["thalach"])
            inputs["exang"] = int(request.form["exang"])
            inputs["oldpeak"] = float(request.form["oldpeak"])
            inputs["slope"] = int(request.form["slope"])
            inputs["ca"] = int(request.form["ca"])
            inputs["thal"] = int(request.form["thal"])

            input_df = pd.DataFrame([inputs])

            prediction = int(model.predict(input_df)[0])
            if hasattr(model, "predict_proba"):
                risk_prob = float(model.predict_proba(input_df)[0][1]) * 100
            else:
                risk_prob = 100.0 if prediction == 1 else 0.0

            is_high_risk = prediction == 1
            result = {
                "probability": f"{risk_prob:.2f}%",
                "is_high_risk": is_high_risk,
                "status": (
                    "The patient is at high risk of heart disease."
                    if is_high_risk
                    else "The patient is at low risk of heart disease."
                ),
            }
        except Exception as e:
            error = f"Error during prediction: {str(e)}"

    return render_template(
        "index.html", inputs=inputs, result=result, error=error
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)