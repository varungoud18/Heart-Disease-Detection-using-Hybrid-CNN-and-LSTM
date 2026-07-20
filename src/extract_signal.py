import cv2
import numpy as np

def extract_ecg_from_image(image_path, target_length=300):
    """
    Reads an ECG chart image, validates that it is a 1D line chart (rejects selfies/photos),
    extracts the line trace using OpenCV, automatically corrects polarity,
    centers the primary R-peak at index 150, and returns a Z-score normalized 300-point signal.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}. Please check the file path.")
    
    # 1. Image Preprocessing & Adaptive Thresholding
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    height, width = blurred.shape

    # Check if image has dark trace on light background or light on dark
    mean_val = np.mean(blurred)
    if mean_val > 127:
        # Dark trace on light background
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        # Light trace on dark background
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # --- Out-Of-Distribution (OOD) Validation ---
    # ECG line charts have thin line traces (small thickness per column).
    # Photos/selfies/faces have dense regions spanning >20% of vertical height.
    col_thicknesses = [len(np.where(thresh[:, x] > 0)[0]) for x in range(width)]
    active_thicknesses = [t for t in col_thicknesses if t > 0]
    
    if active_thicknesses:
        avg_thickness_pct = (np.mean(active_thicknesses) / height) * 100
        if avg_thickness_pct > 20.0:
            raise ValueError("Invalid Image Format: The uploaded image appears to be a photo, selfie, or non-ECG graphic. Please upload a clear 1D ECG line chart.")

    # 2. Extract column-wise signal trace
    signal = []
    x_indices = []
    
    for x in range(width):
        col = thresh[:, x]
        y_indices = np.where(col > 0)[0]
        
        if len(y_indices) > 0:
            # OpenCV Y=0 is top of image, so flip Y to make top voltage positive
            y_val = height - np.mean(y_indices)
            signal.append(y_val)
            x_indices.append(x)
            
    if len(signal) < 20:
        # Fallback to simple threshold if Otsu produced too few points
        _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
        signal = []
        x_indices = []
        for x in range(width):
            col = thresh[:, x]
            y_indices = np.where(col > 0)[0]
            if len(y_indices) > 0:
                y_val = height - np.mean(y_indices)
                signal.append(y_val)
                x_indices.append(x)

    if not signal:
        raise ValueError("Could not find any clear trace lines in the image. Please ensure the image has a clear ECG line.")
        
    x_coords = np.array(x_indices)
    y_coords = np.array(signal)
    
    # Resample raw signal across width
    target_x = np.linspace(x_coords.min(), x_coords.max(), max(width, 300))
    raw_signal = np.interp(target_x, x_coords, y_coords)
    
    # 3. Polarity Correction (Ensure R-peak points UP)
    baseline = np.median(raw_signal)
    detrended = raw_signal - baseline
    
    max_pos = np.max(detrended)
    max_neg = abs(np.min(detrended))
    
    if max_neg > max_pos * 1.2:
        # Inverted waveform, flip it so R-peak is positive
        detrended = -detrended
        
    # 4. R-Peak Centering Alignment (Crucial for CNN-LSTM matching!)
    r_peak_idx = np.argmax(detrended)
    
    window_half = target_length // 2  # 150
    start_idx = r_peak_idx - window_half
    end_idx = r_peak_idx + window_half
    
    if start_idx >= 0 and end_idx <= len(detrended):
        centered_segment = detrended[start_idx:end_idx]
    else:
        # Pad with baseline median if R-peak is near image border
        pad_before = max(0, -start_idx)
        pad_after = max(0, end_idx - len(detrended))
        
        valid_start = max(0, start_idx)
        valid_end = min(len(detrended), end_idx)
        
        valid_chunk = detrended[valid_start:valid_end]
        centered_segment = np.pad(valid_chunk, (pad_before, pad_after), mode='edge')
        
    # Ensure final length is exactly 300
    if len(centered_segment) != target_length:
        x_orig = np.linspace(0, 1, len(centered_segment))
        x_tgt = np.linspace(0, 1, target_length)
        centered_segment = np.interp(x_tgt, x_orig, centered_segment)

    # 5. Z-Score Normalization
    std_val = np.std(centered_segment)
    if std_val == 0:
        normalized_signal = centered_segment
    else:
        normalized_signal = (centered_segment - np.mean(centered_segment)) / std_val
        
    return target_x[:target_length], normalized_signal, img
