import os
import sys
import argparse
import json
import xml.etree.ElementTree as ET
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Check required dependencies
try:
    import cv2
except ImportError:
    print("Error: OpenCV is required. Please install it using: pip install opencv-python")
    sys.exit(1)

# Check for PyTorch or TensorFlow for feature extraction
has_torch = False
has_tf = False

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    from PIL import Image
    has_torch = True
except ImportError:
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
        from tensorflow.keras.preprocessing import image
        has_tf = True
    except ImportError:
        print("Error: Feature extraction requires either PyTorch or TensorFlow.")
        print("Please install one of them:\n  pip install torch torchvision\n  or\n  pip install tensorflow")
        sys.exit(1)

# Behavior map definitions
category_map = {
    'Normal Behavior': 0,
    'Hand Flapping': 1,
    'Body Rocking': 2,
    'Spinning': 3,
    'Head Banging': 4,
    'Toe Walking': 5,
    'Repetitive Movements': 6
}
behavior_names = {v: k for k, v in category_map.items()}

def parse_time_to_seconds(time_str):
    time_str = time_str.strip()
    if len(time_str) == 4 and time_str.isdigit():
        minutes = int(time_str[:2])
        seconds = int(time_str[2:])
        return minutes * 60 + seconds
    elif len(time_str) == 2 and time_str.isdigit():
        return int(time_str)
    elif ':' in time_str:
        parts = time_str.split(':')
        return int(parts[0]) * 60 + int(parts[1])
    try:
        return int(time_str)
    except ValueError:
        return 0

def get_video_filename_prefix(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        url_elem = root.find('url')
        if url_elem is not None and url_elem.text:
            url_text = url_elem.text.strip()
            if 'v=' in url_text:
                return url_text.split('v=')[-1].split('&')[0]
            else:
                video_id = url_text.split('/')[-1]
                if video_id.endswith('.mp4'):
                    video_id = video_id[:-4]
                return video_id
    except Exception:
        pass
    base_name = os.path.splitext(os.path.basename(xml_path))[0]
    if base_name.startswith('v_'):
        base_name = base_name[2:]
    return base_name

def parse_xml_annotations(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    frames = int(root.find('frames').text)
    duration_str = root.find('duration').text
    duration = float(duration_str.replace('s', ''))
    fps = frames / duration
    
    behaviours = []
    behaviours_elem = root.find('behaviours')
    if behaviours_elem is not None:
        for behaviour in behaviours_elem.findall('behaviour'):
            category = behaviour.find('category').text.strip().lower()
            time_range = behaviour.find('time').text.strip()
            
            if ':' in time_range:
                start_str, end_str = time_range.split(':')
            elif '-' in time_range:
                start_str, end_str = time_range.split('-')
            else:
                start_str, end_str = time_range, time_range
                
            start_sec = parse_time_to_seconds(start_str)
            end_sec = parse_time_to_seconds(end_str)
            
            start_frame = min(int(start_sec * fps), frames - 1)
            end_frame = min(int(end_sec * fps), frames - 1)
            
            behaviours.append({
                'category': category,
                'start_frame': start_frame,
                'end_frame': end_frame
            })
    return frames, fps, behaviours

def map_category_to_id(cat_name):
    cat_name = cat_name.strip().lower()
    if 'armflapping' in cat_name or 'handflapping' in cat_name or 'hand flapping' in cat_name or 'flap' in cat_name:
        return 1
    elif 'bodyrocking' in cat_name or 'body rocking' in cat_name or 'rocking' in cat_name:
        return 2
    elif 'spinning' in cat_name or 'spin' in cat_name:
        return 3
    elif 'headbanging' in cat_name or 'head banging' in cat_name:
        return 4
    elif 'toewalking' in cat_name or 'toe walking' in cat_name:
        return 5
    elif 'repetitive' in cat_name or 'repetitive movements' in cat_name or 'repetitivemovements' in cat_name:
        return 6
    else:
        return 0

def normalize_id(video_id):
    video_id = video_id.lower().strip()
    replacements = {'l': 'i', '1': 'i', 'o': '0'}
    for old, new in replacements.items():
        video_id = video_id.replace(old, new)
    return video_id

def build_temporal_features(features, labels=None, window_size=5):
    X = []
    y = []
    half_w = window_size // 2
    
    if labels is not None:
        # Standard mode for evaluation: drop edge frames
        for i in range(half_w, len(features) - half_w):
            window = features[i - half_w : i + half_w + 1].flatten()
            X.append(window)
            y.append(labels[i])
        return np.array(X), np.array(y)
    else:
        # Prediction mode: pad bounds to keep frame count matching
        for i in range(len(features)):
            window = []
            for w_idx in range(i - half_w, i + half_w + 1):
                clamped_idx = max(0, min(len(features) - 1, w_idx))
                window.append(features[clamped_idx])
            X.append(np.array(window).flatten())
        return np.array(X)

def batch_predict(model, X, batch_size=1000):
    preds = []
    n_samples = X.shape[0]
    n_batches = (n_samples + batch_size - 1) // batch_size
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, n_samples)
        batch_preds = model.predict(X[start_idx:end_idx])
        preds.append(batch_preds)
    return np.concatenate(preds)

def main():
    parser = argparse.ArgumentParser(description="Unified Video Inference Pipeline")
    parser.add_argument("video_path", type=str, help="Path to the input MP4 video file")
    parser.add_argument("--save-frames", action="store_true", help="Extract and save frame JPGs to disk")
    parser.add_argument("--batch-size", type=int, default=1000, help="Inference batch size for predictions")
    args = parser.parse_args()

    video_path = args.video_path
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        sys.exit(1)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")

    if not os.path.exists(svm_path):
        print(f"Error: SVM Model file not found at: {svm_path}. Please train it first.")
        sys.exit(1)

    # 1. Resolve XML Annotation (Ground Truth)
    video_base = os.path.splitext(os.path.basename(video_path))[0]
    norm_base = normalize_id(video_base)
    selected_xml = None
    
    if os.path.exists(annotations_dir):
        xml_files = [f for f in os.listdir(annotations_dir) if f.endswith(".xml")]
        for f in xml_files:
            xml_path = os.path.join(annotations_dir, f)
            prefix = get_video_filename_prefix(xml_path)
            
            norm_file = normalize_id(os.path.splitext(f)[0])
            norm_prefix = normalize_id(prefix)
            
            if norm_base == norm_file or norm_base == norm_prefix or norm_base in norm_file:
                selected_xml = f
                break
                
        # Retry with alt name format "v_"
        if not selected_xml:
            for f in xml_files:
                xml_path = os.path.join(annotations_dir, f)
                prefix = get_video_filename_prefix(xml_path)
                norm_alt = normalize_id("v_" + video_base)
                norm_file = normalize_id(os.path.splitext(f)[0])
                if norm_alt == norm_file or norm_alt in norm_file:
                    selected_xml = f
                    break

    has_ground_truth = selected_xml is not None
    gt_labels = None
    gt_fps = 0
    
    if has_ground_truth:
        xml_path = os.path.join(annotations_dir, selected_xml)
        total_xml_frames, gt_fps, behaviours = parse_xml_annotations(xml_path)

    # 2. Extract features in-memory from the video
    print("Initializing MobileNetV2 feature extractor...")
    if has_torch:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch_model = models.mobilenet_v2(pretrained=True)
        torch_model.classifier = torch.nn.Identity()
        torch_model = torch_model.to(device)
        torch_model.eval()
        
        torch_preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    elif has_tf:
        tf_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = gt_fps if has_ground_truth else 30.0

    print(f"Processing video: {os.path.basename(video_path)}")
    print(f"Total Video Frames: {total_frames} | FPS: {fps:.2f} | Duration: {total_frames/fps:.2f}s")
    
    # Save frames option setup
    if args.save_frames:
        frames_out_dir = os.path.join(base_dir, "static", "frames", video_base)
        os.makedirs(frames_out_dir, exist_ok=True)
        print(f"Saving frame JPGs to: {frames_out_dir}...")

    video_features = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save frame JPG if enabled
        if args.save_frames:
            out_path = os.path.join(frames_out_dir, f"frame_{frame_idx}.jpg")
            cv2.imwrite(out_path, frame)

        # Feature extraction
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if has_torch:
            pil_img = Image.fromarray(frame_rgb)
            tensor_img = torch_preprocess(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                features = torch_model(tensor_img).squeeze().cpu().numpy()
        elif has_tf:
            resized_frame = cv2.resize(frame_rgb, (224, 224))
            x = image.img_to_array(resized_frame)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            features = tf_model.predict(x, verbose=0).squeeze()

        video_features.append(features)
        frame_idx += 1
        
        if frame_idx % 200 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames...")

    cap.release()
    print("Feature extraction completed successfully.")

    # Re-align total frames if OpenCV read fewer frames
    total_frames = frame_idx
    video_features = np.array(video_features)

    # 3. Predict & Calculate accuracy
    print("Loading SVM Classifier model...")
    svm_model = joblib.load(svm_path)

    # Reconstruct ground truth labels matching exact frames loaded
    if has_ground_truth:
        gt_labels = np.zeros(total_frames, dtype=int)
        for b in behaviours:
            cat_idx = map_category_to_id(b['category'])
            gt_labels[b['start_frame'] : min(b['end_frame'] + 1, total_frames)] = cat_idx
            
        X_vid, y_vid = build_temporal_features(video_features, gt_labels, window_size=5)
    else:
        X_vid = build_temporal_features(video_features, window_size=5)

    print("Running batch predictions...")
    preds = batch_predict(svm_model, X_vid, batch_size=args.batch_size)

    # Computations for report
    pred_percentages = {}
    total_preds = len(preds)
    for cat_idx, cat_name in behavior_names.items():
        count = np.sum(preds == cat_idx)
        pct = (count / total_preds) * 100 if total_preds > 0 else 0.0
        pred_percentages[cat_name] = round(pct, 2)

    accuracy_val = None
    precision_val = None
    recall_val = None
    f1_val = None
    gt_percentages = {}
    if has_ground_truth:
        accuracy_val = float(accuracy_score(y_vid, preds) * 100)
        precision_val = float(precision_score(y_vid, preds, average='macro', zero_division=0) * 100)
        recall_val = float(recall_score(y_vid, preds, average='macro', zero_division=0) * 100)
        f1_val = float(f1_score(y_vid, preds, average='macro', zero_division=0) * 100)
        for cat_idx, cat_name in behavior_names.items():
            count = np.sum(y_vid == cat_idx)
            pct = (count / len(y_vid)) * 100 if len(y_vid) > 0 else 0.0
            gt_percentages[cat_name] = round(pct, 2)

    # 4. Outputs
    # Human-Readable Printout
    print("\n" + "="*70)
    print("PIPELINE ANALYSIS REPORT")
    print("="*70)
    print(f"Video File:       {os.path.basename(video_path)}")
    print(f"Total Frames:     {total_frames}")
    print(f"Duration:         {total_frames / fps:.2f} seconds")
    print(f"Ground Truth XML: {selected_xml if has_ground_truth else 'NONE (New Video)'}")
    
    if has_ground_truth:
        print(f"Overall Accuracy: {accuracy_val:.2f}%")
        print(f"Macro Precision:  {precision_val:.2f}%")
        print(f"Macro Recall:     {recall_val:.2f}%")
        print(f"Macro F1 Score:   {f1_val:.2f}%")
        
    print("-"*70)
    print(f"{'Behavior Category':25} | {'Predicted (%)':15} | {'Ground Truth (%)' if has_ground_truth else ''}")
    print("-"*70)
    for cat_idx, cat_name in behavior_names.items():
        pred_pct = pred_percentages[cat_name]
        gt_pct_str = f"{gt_percentages[cat_name]:.2f}%" if has_ground_truth else ""
        print(f"{cat_name:25} | {pred_pct:12.2f}% | {gt_pct_str}")
    print("="*70)

    # Structured JSON Block output for backend parsing
    result_data = {
        "video_name": video_base,
        "total_frames": total_frames,
        "duration_sec": round(total_frames / fps, 2),
        "percentages": pred_percentages,
        "has_ground_truth": has_ground_truth,
        "accuracy": round(accuracy_val, 2) if has_ground_truth else None,
        "precision": round(precision_val, 2) if has_ground_truth else None,
        "recall": round(recall_val, 2) if has_ground_truth else None,
        "f1_score": round(f1_val, 2) if has_ground_truth else None,
        "frame_images_dir": frames_out_dir if args.save_frames else None
    }
    
    # We output a standard JSON block at the very end of stdout
    print("\n--- JSON_RESULT_START ---")
    print(json.dumps(result_data, indent=2))
    print("--- JSON_RESULT_END ---")

if __name__ == "__main__":
    main()
