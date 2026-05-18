
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load model and columns
model = joblib.load("house_price_model.pkl")
model_columns = joblib.load("model_columns.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    # Get values from form
    OverallQual = float(request.form['OverallQual'])
    GrLivArea = float(request.form['GrLivArea'])
    GarageCars = float(request.form['GarageCars'])
    TotalBsmtSF = float(request.form['TotalBsmtSF'])

    # Create dataframe with all required columns
    input_data = pd.DataFrame(
        np.zeros((1, len(model_columns))),
        columns=model_columns
    )

    # Fill user input
    input_data.at[0, 'OverallQual'] = OverallQual
    input_data.at[0, 'GrLivArea'] = GrLivArea
    input_data.at[0, 'GarageCars'] = GarageCars
    input_data.at[0, 'TotalBsmtSF'] = TotalBsmtSF

    # Predict
    prediction = model.predict(input_data)[0]

    # Convert back from log value
    prediction = np.expm1(prediction)

    return render_template(
        'index.html',
        prediction_text=f'Estimated House Price: ${round(prediction, 2)}'
    )


if __name__ == "__main__":
    app.run(debug=True)
