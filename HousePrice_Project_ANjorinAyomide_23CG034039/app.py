
from flask import Flask, render_template, request
import joblib
import numpy as np

def load_artifacts():
    artifacts = {}
    artifacts['model'] = joblib.load('model/house_price_model.pkl')
    artifacts['scaler'] = joblib.load('model/scaler.pkl')
    artifacts['encoder'] = joblib.load('model/label_encoder.pkl')
    return artifacts

app = Flask(__name__)
assets = load_artifacts()

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    if request.method == 'POST':
        raw_values = [float(request.form.get(k)) for k in request.form]
        arr = np.array(raw_values).reshape(1, -1)
        arr = assets['scaler'].transform(arr)
        pred_idx = assets['model'].predict(arr)[0]
        prediction = assets['encoder'].inverse_transform([pred_idx])[0]
    return render_template('index.html', result=prediction)

if __name__ == '__main__':
    app.run(debug=True)
