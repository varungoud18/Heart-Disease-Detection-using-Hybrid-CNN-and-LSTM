import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Get project root directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)

class_info = {
    0: {'code': 'N', 'name': 'Normal_Beat'},
    1: {'code': 'S', 'name': 'Supraventricular_Beat'},
    2: {'code': 'V', 'name': 'Ventricular_Ectopic_Beat'},
    3: {'code': 'F', 'name': 'Fusion_Beat'},
    4: {'code': 'Q', 'name': 'Unknown_Beat'}
}

def generate_sample_images():
    x_test_path = os.path.join(ROOT_DIR, 'data', 'X_test.npy')
    y_test_path = os.path.join(ROOT_DIR, 'data', 'y_test.npy')
    
    if not os.path.exists(x_test_path):
        x_test_path = os.path.join(ROOT_DIR, 'X_test.npy')
        y_test_path = os.path.join(ROOT_DIR, 'y_test.npy')
        
    if not os.path.exists(x_test_path):
        print("Test dataset not found.")
        return
        
    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)
    
    out_dir = os.path.join(ROOT_DIR, 'test_images')
    os.makedirs(out_dir, exist_ok=True)
    
    print("Generating sample ECG chart images in 'test_images/'...")
    
    for cid, info in class_info.items():
        indices = np.where(y_test == cid)[0]
        if len(indices) > 0:
            idx = indices[0]
            sig = X_test[idx].flatten()
            
            fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
            ax.plot(sig, color='black', linewidth=2)
            
            # Subtle grid styling
            ax.set_facecolor('white')
            ax.grid(True, which='both', color='#e0e0e0', linestyle='-', linewidth=0.5)
            ax.set_axis_off()
            
            out_file = os.path.join(out_dir, f"sample_{info['code']}_{info['name']}.png")
            plt.tight_layout()
            plt.savefig(out_file, bbox_inches='tight', pad_inches=0.1, facecolor='white')
            plt.close()
            
            print(f"  Saved: {os.path.basename(out_file)}")

if __name__ == '__main__':
    generate_sample_images()
