import os
import sys
import numpy as np
import tensorflow as tf
import cv2
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# Get project root directory
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)

from src.extract_signal import extract_ecg_from_image
from src.phase2_preprocessing import zscore_normalize
from utils.generate_sample_ecg_images import generate_sample_images

app = Flask(__name__, template_folder='templates', static_folder='static')

# Configuration
UPLOAD_FOLDER = os.path.join(ROOT_DIR, 'test_images', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Label mappings
CLASS_NAMES = {
    0: {'code': 'N', 'name': 'Normal Beat', 'desc': 'Normal cardiac rhythm', 'risk': 'Low', 'color': '#10b981'},
    1: {'code': 'S', 'name': 'Supraventricular Ectopic Beat', 'desc': 'Atrial premature or ectopic contraction', 'risk': 'Moderate', 'color': '#f59e0b'},
    2: {'code': 'V', 'name': 'Ventricular Ectopic Beat', 'desc': 'Premature ventricular contraction (PVC)', 'risk': 'High', 'color': '#ef4444'},
    3: {'code': 'F', 'name': 'Fusion Beat', 'desc': 'Combination of normal and ventricular beat', 'risk': 'High', 'color': '#8b5cf6'},
    4: {'code': 'Q', 'name': 'Unknown / Unclassifiable', 'desc': 'Paced or unclassifiable heartbeat', 'risk': 'Moderate', 'color': '#6b7280'}
}

# Global variables for model and datasets
MODEL = None
X_TEST = None
Y_TEST = None

def load_resources():
    global MODEL, X_TEST, Y_TEST
    model_path = os.path.join(ROOT_DIR, 'models', 'heart_disease_cnn_lstm.h5')
    if os.path.exists(model_path):
        print(f"Loading Keras model from {model_path}...")
        MODEL = tf.keras.models.load_model(model_path)
    else:
        print(f"Warning: Model file not found at {model_path}")

    x_test_path = os.path.join(ROOT_DIR, 'data', 'X_test.npy')
    y_test_path = os.path.join(ROOT_DIR, 'data', 'y_test.npy')
    
    # Check fallback paths in root if data dir is missing
    if not os.path.exists(x_test_path):
        x_test_path = os.path.join(ROOT_DIR, 'X_test.npy')
    if not os.path.exists(y_test_path):
        y_test_path = os.path.join(ROOT_DIR, 'y_test.npy')
        
    if os.path.exists(x_test_path) and os.path.exists(y_test_path):
        X_TEST = np.load(x_test_path)
        Y_TEST = np.load(y_test_path)
        print(f"Loaded test dataset: {X_TEST.shape[0]} samples.")
        try:
            generate_sample_images()
        except Exception as e:
            print(f"Sample image generation note: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/sample-beats', methods=['GET'])
def get_sample_beats():
    """Returns 1 sample beat for each of the 5 AAMI classes from dataset or test_images."""
    samples = []
    
    if X_TEST is not None and Y_TEST is not None:
        for class_id in range(5):
            indices = np.where(Y_TEST == class_id)[0]
            if len(indices) > 0:
                idx = int(indices[0])
                signal_data = X_TEST[idx].flatten().tolist()
                info = CLASS_NAMES[class_id]
                samples.append({
                    'class_id': class_id,
                    'code': info['code'],
                    'name': info['name'],
                    'risk': info['risk'],
                    'color': info['color'],
                    'signal': signal_data
                })
        return jsonify({'samples': samples})
        
    # Fallback to test_images sample charts if .npy files are omitted for git push
    sample_files = {
        0: 'sample_N_Normal_Beat.png',
        1: 'sample_S_Supraventricular_Beat.png',
        2: 'sample_V_Ventricular_Ectopic_Beat.png',
        3: 'sample_F_Fusion_Beat.png',
        4: 'sample_Q_Unknown_Beat.png'
    }
    
    for class_id, fname in sample_files.items():
        img_path = os.path.join(ROOT_DIR, 'test_images', fname)
        info = CLASS_NAMES[class_id]
        if os.path.exists(img_path):
            try:
                _, sig, _ = extract_ecg_from_image(img_path, target_length=300)
                samples.append({
                    'class_id': class_id,
                    'code': info['code'],
                    'name': info['name'],
                    'risk': info['risk'],
                    'color': info['color'],
                    'signal': sig.tolist()
                })
            except Exception:
                pass
                
    return jsonify({'samples': samples})

@app.route('/api/predict-signal', methods=['POST'])
def predict_signal():
    """Predict arrhythmia class from a raw or normalized 1D signal array."""
    if MODEL is None:
        return jsonify({'error': 'Model not loaded.'}), 500
        
    data = request.get_json()
    if not data or 'signal' not in data:
        return jsonify({'error': 'No signal array provided.'}), 400
        
    signal_arr = np.array(data['signal'], dtype=np.float32)
    if len(signal_arr) != 300:
        # Resample to 300 points if needed
        x_orig = np.linspace(0, 1, len(signal_arr))
        x_target = np.linspace(0, 1, 300)
        signal_arr = np.interp(x_target, x_orig, signal_arr)
        
    signal_norm = zscore_normalize(signal_arr)
    input_tensor = signal_norm.reshape(1, 300, 1)
    
    probs = MODEL.predict(input_tensor, verbose=0)[0]
    pred_class_id = int(np.argmax(probs))
    
    breakdown = []
    for cid in range(5):
        info = CLASS_NAMES[cid]
        breakdown.append({
            'class_id': cid,
            'code': info['code'],
            'name': info['name'],
            'risk': info['risk'],
            'color': info['color'],
            'probability': round(float(probs[cid]) * 100, 2)
        })
        
    pred_info = CLASS_NAMES[pred_class_id]
    
    return jsonify({
        'predicted_class_id': pred_class_id,
        'predicted_code': pred_info['code'],
        'predicted_name': pred_info['name'],
        'description': pred_info['desc'],
        'risk': pred_info['risk'],
        'color': pred_info['color'],
        'confidence': round(float(probs[pred_class_id]) * 100, 2),
        'breakdown': breakdown,
        'signal': signal_norm.tolist()
    })

@app.route('/api/predict-image', methods=['POST'])
def predict_image():
    """Upload paper ECG chart image, digitize trace with OpenCV, and predict class."""
    if MODEL is None:
        return jsonify({'error': 'Model not loaded.'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No image file uploaded.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400
        
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    
    try:
        _, extracted_signal, _ = extract_ecg_from_image(file_path, target_length=300)
    except Exception as e:
        return jsonify({'error': f'CV Digitization Failed: {str(e)}'}), 400
        
    input_tensor = extracted_signal.reshape(1, 300, 1)
    probs = MODEL.predict(input_tensor, verbose=0)[0]
    pred_class_id = int(np.argmax(probs))
    
    breakdown = []
    for cid in range(5):
        info = CLASS_NAMES[cid]
        breakdown.append({
            'class_id': cid,
            'code': info['code'],
            'name': info['name'],
            'risk': info['risk'],
            'color': info['color'],
            'probability': round(float(probs[cid]) * 100, 2)
        })
        
    pred_info = CLASS_NAMES[pred_class_id]
    
    return jsonify({
        'predicted_class_id': pred_class_id,
        'predicted_code': pred_info['code'],
        'predicted_name': pred_info['name'],
        'description': pred_info['desc'],
        'risk': pred_info['risk'],
        'color': pred_info['color'],
        'confidence': round(float(probs[pred_class_id]) * 100, 2),
        'breakdown': breakdown,
        'signal': extracted_signal.tolist(),
        'digitized': True
    })

load_resources()

if __name__ == '__main__':
    print("Starting ECG Arrhythmia Web Application on http://127.0.0.1:5000 ...")
    app.run(host='127.0.0.1', port=5000, debug=True)
