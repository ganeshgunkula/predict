from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import logging

import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

IMAGE_MODEL_PATH = 'image_model.h5'
CLINICAL_MODEL_PATH = 'clinical_model_v2.pkl'

image_model = None
clinical_model = None

try:
    if os.path.exists(IMAGE_MODEL_PATH):
        image_model = load_model(IMAGE_MODEL_PATH)
        logging.info(f'Loaded image model from {IMAGE_MODEL_PATH}')
    else:
        logging.warning(f'Image model not found at {IMAGE_MODEL_PATH}. Using dummy prob=0.5.')

    if os.path.exists(CLINICAL_MODEL_PATH):
        clinical_model = joblib.load(CLINICAL_MODEL_PATH)
        logging.info(f'Loaded clinical model from {CLINICAL_MODEL_PATH}')
    else:
        logging.warning(f'Clinical model not found at {CLINICAL_MODEL_PATH}. Using dummy prob=0.5.')

except Exception as ex:
    logging.exception('Error loading models')


def get_image_prob(img_path):
    if image_model is None:
        return 0.5

    img = image.load_img(img_path, target_size=(160, 160))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    prob = float(image_model.predict(x)[0][0])
    return prob


def get_clinical_prob(patient_data):
    if clinical_model is None:
        return 0.5

    df = pd.DataFrame([
        {
            'age': patient_data.get('age', 0),
            'sex': 1 if str(patient_data.get('sex', '')).lower().startswith('m') else 0,
            'TSH': patient_data.get('TSH', 0),
            'T3 measured': patient_data.get('T3 measured', 0),
            'TT4': patient_data.get('TT4', 0),
            'T4U': patient_data.get('T4U', 0),
            'FTI': patient_data.get('FTI', 0)
        }
    ])

    prob = float(clinical_model.predict_proba(df)[0][1])
    return prob


def fusion_prediction(img_path, patient_data):
    img_prob = get_image_prob(img_path)
    clinical_prob = get_clinical_prob(patient_data)

    final_score = 0.4 * img_prob + 0.6 * clinical_prob

    if final_score < 0.3:
        result = 'Low Risk'
        message = 'No immediate concern.'
    elif final_score < 0.6:
        result = 'Medium Risk'
        message = 'Further tests recommended.'
    else:
        result = 'High Risk'
        message = 'Consult a doctor immediately.'

    return {
        'result': result,
        'final_score': round(final_score, 4),
        'confidence': round(final_score * 100, 2),
        'img_prob': img_prob,
        'clinical_prob': clinical_prob,
        'message': message
    }


@app.route('/')
def index():
    return jsonify({'status': 'OK', 'message': 'Healthcare AI Prediction API running'}), 200


@app.route('/predict', methods=['POST'])
def predict():
    try:
        patient_name = request.form.get('name', 'unknown')
        age = float(request.form.get('age', 0))
        gender = request.form.get('gender', 'unknown')
        contact = request.form.get('contact', 'unknown')

        symptoms = request.form.get('symptoms', '')
        notes = request.form.get('notes', '')

        def _to_float(value):
            try:
                return float(value)
            except Exception:
                return 0.0

        patient_data = {
            'age': age,
            'sex': gender,
            'TSH': _to_float(request.form.get('TSH', 0.0)),
            'T3 measured': _to_float(request.form.get('T3 measured', 0.0)),
            'TT4': _to_float(request.form.get('TT4', 0.0)),
            'T4U': _to_float(request.form.get('T4U', 0.0)),
            'FTI': _to_float(request.form.get('FTI', 0.0))
        }

        file = request.files.get('image')
        if file is None:
            return jsonify({'error': 'No image file provided'}), 400

        filename = file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        fuse = fusion_prediction(filepath, patient_data)

        return jsonify({
            'patient': patient_name,
            'diagnosis': fuse['result'],
            'risk_score': fuse['final_score'],
            'confidence_pct': fuse['confidence'],
            'message': fuse['message'],
            'img_prob': fuse['img_prob'],
            'clinical_prob': fuse['clinical_prob'],
            'symptoms': symptoms,
            'notes': notes,
            'image_path': filepath,
            'age': age,
            'gender': gender,
            'contact': contact
        })

    except Exception as ex:
        logging.exception('Error in /predict')
        return jsonify({'error': str(ex)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
