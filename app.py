# app.py
from flask import Flask, render_template, request, redirect, url_for
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
MODEL_PATH = 'models/best_model.joblib'
model = joblib.load(MODEL_PATH)

@app.route('/')
def index():
    return render_template('index.html')

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/dataset")
def dataset():
    return render_template("dataset.html")

@app.route("/models")
def model_page():
    return render_template("model.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route('/visualize')
def visualize():
    # images are in static/imgs/
    return render_template('visualize.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Read form values (strings). Convert to appropriate types
    age = int(request.form.get('age'))
    gender = request.form.get('gender')
    bmi = float(request.form.get('bmi'))
    glucose = float(request.form.get('glucose'))
    blood_pressure = float(request.form.get('blood_pressure'))
    insulin = float(request.form.get('insulin'))
    diabetes_pedigree = float(request.form.get('diabetes_pedigree'))
    family_history = int(request.form.get('family_history'))
    physical_activity = request.form.get('physical_activity')

    # Build a one-row DataFrame (the pipeline expects a DataFrame)
    X_new = pd.DataFrame([{
        'age': age,
        'gender': gender,
        'bmi': bmi,
        'glucose': glucose,
        'blood_pressure': blood_pressure,
        'insulin': insulin,
        'diabetes_pedigree': diabetes_pedigree,
        'family_history': family_history,
        'physical_activity': physical_activity
    }])

    pred = model.predict(X_new)[0]
    pred_proba = None
    try:
        pred_proba = model.predict_proba(X_new)[0][1]
    except:
       
        pass

    return render_template('result.html', prediction=int(pred), proba=pred_proba)

if __name__ == '__main__':
    app.run(debug=True)
