import os
import sys
import numpy as np
import tensorflow as tf

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)

from src.extract_signal import extract_ecg_from_image

CLASS_NAMES = {0: 'N (Normal)', 1: 'S (Supraventricular)', 2: 'V (Ventricular)', 3: 'F (Fusion)', 4: 'Q (Unknown)'}

def test_images():
    model_path = os.path.join(ROOT_DIR, 'models', 'heart_disease_cnn_lstm.h5')
    if not os.path.exists(model_path):
        print("Model file not found!")
        return
        
    model = tf.keras.models.load_model(model_path)
    img_dir = os.path.join(ROOT_DIR, 'test_images')
    
    files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Testing {len(files)} image files in '{img_dir}':\n")
    
    for f in files:
        path = os.path.join(img_dir, f)
        try:
            _, signal, _ = extract_ecg_from_image(path, target_length=300)
            input_tensor = signal.reshape(1, 300, 1)
            probs = model.predict(input_tensor, verbose=0)[0]
            pred_id = int(np.argmax(probs))
            
            print(f"File: {f}")
            print(f"  Signal Range: min={signal.min():.2f}, max={signal.max():.2f}, mean={signal.mean():.2f}")
            print(f"  Predicted: {CLASS_NAMES[pred_id]} (Confidence: {probs[pred_id]*100:.2f}%)")
            print(f"  Probabilities: N={probs[0]*100:.1f}%, S={probs[1]*100:.1f}%, V={probs[2]*100:.1f}%, F={probs[3]*100:.1f}%, Q={probs[4]*100:.1f}%\n")
        except Exception as e:
            print(f"File: {f} -> ERROR: {e}\n")

if __name__ == '__main__':
    test_images()
