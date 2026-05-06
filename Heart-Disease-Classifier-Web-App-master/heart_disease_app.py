# -*- coding: utf-8 -*-

import numpy as np
import pickle
from flask import Flask, request, render_template

# Load ML models
heart_model = pickle.load(open('model.pkl', 'rb'))
lung_model = pickle.load(open('lung_cancer_model.pkl', 'rb'))

# Create application
app = Flask(__name__)

# Bind home function to URL
@app.route('/')
def home():
    return render_template('Medical_Diagnosis.html')

# Bind predict function to URL for Heart Disease
@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    
    # Put all form entries values in a list 
    features = [float(i) for i in request.form.values()]
    # Convert features to array
    array_features = [np.array(features)]
    # Predict features
    prediction = heart_model.predict(array_features)
    
    output = prediction[0]
    
    # Check the output values and retrieve the result with html tag based on the value
    if output == 2:
        result_text = '⚠️ The patient is likely to have Heart Disease!'
        result_class = 'danger'
        result_icon = '❌'
    else:
        result_text = '✅ The patient does NOT have Heart Disease!'
        result_class = 'success'
        result_icon = '✅'
    
    return render_template('Medical_Diagnosis.html', 
                           result=result_text,
                           result_class=result_class,
                           result_icon=result_icon,
                           disease_type='heart')

# Bind predict function to URL for Lung Cancer
@app.route('/predict_lung', methods=['POST'])
def predict_lung():
    
    # Put all form entries values in a list 
    features = [float(i) for i in request.form.values()]
    # Convert features to array
    array_features = [np.array(features)]
    # Predict features
    prediction = lung_model.predict(array_features)
    
    output = prediction[0]
    
    # Check the output values and retrieve the result with html tag based on the value
    if output == 1:
        result_text = '⚠️ The patient is likely to have Lung Cancer!'
        result_class = 'danger'
        result_icon = '❌'
    else:
        result_text = '✅ The patient does NOT have Lung Cancer!'
        result_class = 'success'
        result_icon = '✅'
    
    return render_template('Medical_Diagnosis.html', 
                           result=result_text,
                           result_class=result_class,
                           result_icon=result_icon,
                           disease_type='lung')

if __name__ == '__main__':
    # Run the application
    app.run(debug=True)
    
    