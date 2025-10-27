from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = 'salary_model.pkl'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Run train_model.py first.")

model = pickle.load(open(MODEL_PATH, 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        # Ensure keys present
        required = ['age', 'education', 'occupation', 'hours-per-week', 'gender']
        for k in required:
            if k not in data:
                return jsonify({'error': f"Missing field '{k}'"}), 400

        df = pd.DataFrame([data])
        # Predict and return integer salary
        pred = model.predict(df)[0]
        predicted_salary = int(round(float(pred)))
        return jsonify({'predicted_salary': predicted_salary})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
