from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = joblib.load('model.pkl')

# Smoking Mapping (Same as in train.py)
SMOKING_MAP = {
    'never': 0,
    'no_info': 1,
    'former': 2,
    'current': 3,
    'ever': 4,
    'not current': 5
}

# Gender Mapping
GENDER_MAP = {
    'Male': 1,
    'Female': 0
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get data from form
        gender = request.form.get('gender')
        age = float(request.form.get('age'))
        hypertension = int(request.form.get('hypertension'))
        heart_disease = int(request.form.get('heart_disease'))
        smoking_history = request.form.get('smoking_history')
        bmi = float(request.form.get('bmi'))
        HbA1c_level = float(request.form.get('HbA1c_level'))
        blood_glucose_level = float(request.form.get('blood_glucose_level'))

        # 2. Convert categorical data to numeric
        gender_num = GENDER_MAP.get(gender, 0)
        smoking_num = SMOKING_MAP.get(smoking_history, 1) # Default to no_info

        # 3. Create a DataFrame for prediction
        input_data = pd.DataFrame([{
            'gender': gender_num,
            'age': age,
            'hypertension': hypertension,
            'heart_disease': heart_disease,
            'smoking_history': smoking_num,
            'bmi': bmi,
            'HbA1c_level': HbA1c_level,
            'blood_glucose_level': blood_glucose_level
        }])

        # 4. Make prediction
        prediction = model.predict(input_data)[0]
        
        # Result mapping
        result = "Diabetic" if prediction == 1 else "Non-Diabetic"
        
        return render_template('index.html', 
                               prediction_text=f'Patient is likely {result}',
                               result_class='danger' if prediction == 1 else 'success')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error in prediction: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)
