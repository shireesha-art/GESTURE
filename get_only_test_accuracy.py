import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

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
        return 1  # Hand Flapping
    elif 'bodyrocking' in cat_name or 'body rocking' in cat_name or 'rocking' in cat_name:
        return 2  # Body Rocking
    elif 'spinning' in cat_name or 'spin' in cat_name:
        return 3  # Spinning
    elif 'headbanging' in cat_name or 'head banging' in cat_name:
        return 4  # Head Banging
    elif 'toewalking' in cat_name or 'toe walking' in cat_name:
        return 5  # Toe Walking
    elif 'repetitive' in cat_name or 'repetitive movements' in cat_name or 'repetitivemovements' in cat_name:
        return 6  # Repetitive Movements
    else:
        return 0  # Normal Behavior (Normal/Background)

def build_temporal_features(features, labels, window_size=5):
    X, y = [], []
    half_w = window_size // 2
    for i in range(half_w, len(features) - half_w):
        window = features[i - half_w : i + half_w + 1].flatten()
        X.append(window)
        y.append(labels[i])
    return np.array(X), np.array(y)

def downsample_classes(X, y, max_samples_per_class=1500, random_seed=42):
    selected_indices = []
    np.random.seed(random_seed)
    for class_id in range(7):
        class_indices = np.where(y == class_id)[0]
        if len(class_indices) > 0:
            num_to_sample = min(len(class_indices), max_samples_per_class)
            sampled = np.random.choice(class_indices, size=num_to_sample, replace=False)
            selected_indices.extend(sampled)
    selected_indices = np.array(selected_indices)
    np.random.shuffle(selected_indices)
    return X[selected_indices], y[selected_indices]

def batch_predict(model, X, batch_size=1000):
    preds = []
    n_samples = X.shape[0]
    n_batches = (n_samples + batch_size - 1) // batch_size
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, n_samples)
        print(f"  Predicting batch {i+1}/{n_batches} (frames {start_idx} to {end_idx})...", flush=True)
        batch_preds = model.predict(X[start_idx:end_idx])
        preds.append(batch_preds)
    return np.concatenate(preds)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    
    if not os.path.exists(svm_path):
        print(f"Error: SVM model not found at '{svm_path}'.")
        sys.exit(1)
        
    print("Loading SVM model (529MB)...", flush=True)
    svm_model = joblib.load(svm_path)
    print("Model loaded successfully!", flush=True)
    
    # 17 videos kept aside for testing
    test_xmls = [
        "v_ArmFlapping_05.xml", "v_ArmFlapping_09.xml", "v_ArmFlapping_10.xml",
        "v_ArmFlapping_14.xml", "v_ArmFlapping_16.xml", "v_ArmFlapping_19.xml",
        "v_HeadBanging_01.xml", "v_HeadBanging_02.xml", "v_HeadBanging_07.xml",
        "v_HeadBanging_15.xml", "v_HeadBanging_17.xml", "v_HeadBanging_18.xml",
        "v_Spinning_02.xml", "v_Spinning_07.xml", "v_Spinning_09.xml",
        "v_Spinning_11.xml", "v_Spinning_25.xml"
    ]
    
    print(f"\nLoading features ONLY for the {len(test_xmls)} test videos...", flush=True)
    
    loaded_test_vids = []
    existing_features = set(os.listdir(features_dir))
    
    for idx, xml_file in enumerate(test_xmls):
        print(f"[{idx+1}/{len(test_xmls)}] Loading features for {xml_file}...", flush=True)
        xml_path = os.path.join(annotations_dir, xml_file)
        video_prefix = get_video_filename_prefix(xml_path)
        
        try:
            total_frames, fps, behaviours = parse_xml_annotations(xml_path)
        except Exception as e:
            print(f"Error parsing {xml_file}: {e}", flush=True)
            continue
            
        labels = np.zeros(total_frames, dtype=int)
        for b in behaviours:
            cat_idx = map_category_to_id(b['category'])
            labels[b['start_frame'] : b['end_frame'] + 1] = cat_idx
            
        video_features = []
        frames_loaded = 0
        for f_idx in range(total_frames):
            feat_name = f"{video_prefix}.mp4_{f_idx}.npy"
            alt_feat_name = f"{video_prefix}_{f_idx}.npy"
            
            if feat_name in existing_features:
                feat_path = os.path.join(features_dir, feat_name)
                video_features.append(np.load(feat_path))
                frames_loaded += 1
            elif alt_feat_name in existing_features:
                feat_path = os.path.join(features_dir, alt_feat_name)
                video_features.append(np.load(feat_path))
                frames_loaded += 1
            else:
                if video_features:
                    video_features.append(np.zeros_like(video_features[-1]))
                else:
                    video_features.append(np.zeros(1280))
                    
        if frames_loaded > 0:
            video_features = np.array(video_features)
            X_vid, y_vid = build_temporal_features(video_features, labels, window_size=5)
            if len(X_vid) > 0:
                loaded_test_vids.append({
                    'X': X_vid,
                    'y': y_vid
                })
                
    if not loaded_test_vids:
        print("Error: Could not load features for test videos.", flush=True)
        sys.exit(1)
        
    X_test_raw = np.vstack([vid['X'] for vid in loaded_test_vids])
    y_test_raw = np.concatenate([vid['y'] for vid in loaded_test_vids])
    
    # Downsample test split (max 1500 frames/class)
    X_test_down, y_test_down = downsample_classes(X_test_raw, y_test_raw, max_samples_per_class=1500, random_seed=42)
    
    print("\nRunning predictions on RAW test set (All Frames)...", flush=True)
    preds_raw = batch_predict(svm_model, X_test_raw, batch_size=1000)
    
    print("\nRunning predictions on DOWNSAMPLED test set...", flush=True)
    preds_down = batch_predict(svm_model, X_test_down, batch_size=1000)
    
    acc_raw = accuracy_score(y_test_raw, preds_raw)
    acc_down = accuracy_score(y_test_down, preds_down)
    
    print("\n" + "="*60)
    print("FAST TEST SET EVALUATION REPORT")
    print("="*60)
    print(f"Raw Test Set Accuracy (All Frames):       {acc_raw*100:.2f}% ({np.sum(preds_raw == y_test_raw)}/{len(y_test_raw)})")
    print(f"Downsampled Test Set Accuracy:            {acc_down*100:.2f}% ({np.sum(preds_down == y_test_down)}/{len(y_test_down)})")
    print("="*60)

if __name__ == "__main__":
    main()
