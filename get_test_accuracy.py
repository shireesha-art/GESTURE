import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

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

def downsample_classes(X, y, max_samples_per_class=5000, random_seed=42):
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

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    
    # 1. Train models if they do not exist
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    
    if not os.path.exists(svm_path):
        print("Model file not found. Training model first via train_model.py...")
        try:
            import train_model
            train_model.main()
        except Exception as e:
            print(f"Error training models: {e}")
            sys.exit(1)
            
    print("\nLoading model...")
    svm_model = joblib.load(svm_path)
    
    # 2. Load dataset features & labels exactly like train_model.py
    print("Listing features directory for fast lookup...")
    if not os.path.exists(features_dir):
        print(f"Error: Features directory not found at '{features_dir}'")
        sys.exit(1)
    existing_features = set(os.listdir(features_dir))
    
    print("Reconstructing dataset splits...")
    loaded_videos = []
    xml_files = sorted([f for f in os.listdir(annotations_dir) if f.endswith(".xml")])
    total_xmls = len(xml_files)
    
    for idx, xml_file in enumerate(xml_files):
        xml_path = os.path.join(annotations_dir, xml_file)
        video_prefix = get_video_filename_prefix(xml_path)
        print(f"[{idx+1}/{total_xmls}] Loading features for video: {video_prefix}...", end="", flush=True)
        try:
            total_frames, fps, behaviours = parse_xml_annotations(xml_path)
        except Exception as e:
            print(f" (Error parsing XML: {e})")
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
                # Determine primary category for stratification
                lower_name = xml_file.lower()
                if "armflapping" in lower_name:
                    category = "armflapping"
                elif "headbanging" in lower_name:
                    category = "headbanging"
                elif "spinning" in lower_name:
                    category = "spinning"
                else:
                    category = "other"
                
                loaded_videos.append({
                    'video_prefix': video_prefix,
                    'xml_file': xml_file,
                    'category': category,
                    'X': X_vid,
                    'y': y_vid
                })
                print(f" Loaded {frames_loaded} frames.")
        else:
            print(" (No feature files found in features directory)")

                
    if not loaded_videos:
        print("Error: Could not load any dataset features.")
        sys.exit(1)
        
    # Split into 70% Train/Val, 30% Test at video level (matching train_model.py exactly)
    video_categories = [vid['category'] for vid in loaded_videos]
    train_val_vids, test_vids = train_test_split(
        loaded_videos, test_size=0.30, random_state=42, stratify=video_categories
    )
    
    # Split Train/Val further into 80% Train, 20% Val
    train_val_categories = [vid['category'] for vid in train_val_vids]
    train_vids, val_vids = train_test_split(
        train_val_vids, test_size=0.20, random_state=42, stratify=train_val_categories
    )
    
    # 3. Concatenate frames for all splits
    X_train = np.vstack([vid['X'] for vid in train_vids])
    y_train = np.concatenate([vid['y'] for vid in train_vids])
    
    X_val = np.vstack([vid['X'] for vid in val_vids])
    y_val = np.concatenate([vid['y'] for vid in val_vids])
    
    X_test = np.vstack([vid['X'] for vid in test_vids])
    y_test = np.concatenate([vid['y'] for vid in test_vids])
    
    # 4. Downsample splits exactly like train_model.py
    X_train, y_train = downsample_classes(X_train, y_train, max_samples_per_class=5000, random_seed=42)
    X_val, y_val = downsample_classes(X_val, y_val, max_samples_per_class=1000, random_seed=42)
    X_test, y_test = downsample_classes(X_test, y_test, max_samples_per_class=1500, random_seed=42)
    
    # 5. Evaluate model on Training, Validation, and Testing sets
    print("Running predictions on all video splits...")
    train_preds = svm_model.predict(X_train)
    val_preds = svm_model.predict(X_val)
    test_preds = svm_model.predict(X_test)
    
    # Define class names mapping
    behavior_names = [
        'Normal Behavior',
        'Hand Flapping',
        'Body Rocking',
        'Spinning',
        'Head Banging',
        'Toe Walking',
        'Repetitive Movements'
    ]
    
    # Helper to calculate global metrics
    def calculate_global_metrics(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        return acc, prec, rec, f1, weighted_f1

    # Compute overall metrics
    train_acc, train_prec, train_rec, train_f1, train_wf1 = calculate_global_metrics(y_train, train_preds)
    val_acc, val_prec, val_rec, val_f1, val_wf1 = calculate_global_metrics(y_val, val_preds)
    test_acc, test_prec, test_rec, test_f1, test_wf1 = calculate_global_metrics(y_test, test_preds)
    
    # Class-wise metrics on test set
    test_class_prec = precision_score(y_test, test_preds, average=None, labels=range(7), zero_division=0)
    test_class_rec = recall_score(y_test, test_preds, average=None, labels=range(7), zero_division=0)
    test_class_f1 = f1_score(y_test, test_preds, average=None, labels=range(7), zero_division=0)
    test_class_support = [np.sum(y_test == c) for c in range(7)]

    # Compute confusion matrix for combined test results
    test_cm = confusion_matrix(y_test, test_preds, labels=range(7))
    
    # Print Overall Table
    print("\n" + "="*80)
    print("GLOBAL CONSOLIDATED PERFORMANCE REPORT")
    print("="*80)
    print(f"{'Split Name':15} | {'Frames':7} | {'Accuracy':10} | {'Macro Prec':10} | {'Macro Rec':10} | {'Macro F1':10} | {'Weighted F1':11}")
    print("-" * 88)
    print(f"{'Train (Down)':15} | {len(y_train):7d} | {train_acc*100:9.2f}% | {train_prec*100:9.2f}% | {train_rec*100:9.2f}% | {train_f1*100:9.2f}% | {train_wf1*100:10.2f}%")
    print(f"{'Val (Down)':15} | {len(y_val):7d} | {val_acc*100:9.2f}% | {val_prec*100:9.2f}% | {val_rec*100:9.2f}% | {val_f1*100:9.2f}% | {val_wf1*100:10.2f}%")
    print(f"{'Test (Down)':15} | {len(y_test):7d} | {test_acc*100:9.2f}% | {test_prec*100:9.2f}% | {test_rec*100:9.2f}% | {test_f1*100:9.2f}% | {test_wf1*100:10.2f}%")
    print("="*88)
    
    # Print Behavior-wise metrics for combined test set
    print("\nBEHAVIOR-WISE DETAILED METRICS (TEST SET):")
    print("-" * 80)
    print(f"{'Behavior Category':25} | {'Precision':10} | {'Recall':10} | {'F1-Score':10} | {'Support':10}")
    print("-" * 80)
    for class_id, class_name in enumerate(behavior_names):
        prec = test_class_prec[class_id] * 100
        rec = test_class_rec[class_id] * 100
        f1 = test_class_f1[class_id] * 100
        sup = test_class_support[class_id]
        if sup == 0:
            print(f"{class_name:25} | {'N/A':8} | {'N/A':8} | {'N/A':8} | {sup:10d}")
        else:
            print(f"{class_name:25} | {prec:8.2f}% | {rec:8.2f}% | {f1:8.2f}% | {sup:10d}")
    print("="*80)
    
    # Print Confusion Matrix to console
    print("\nCONFUSION MATRIX FOR COMBINED TEST VIDEOS (Rows = Actual, Columns = Predicted):")
    print("-" * 115)
    # Header row
    hdr = f"{'':25} | " + " | ".join(f"Pred {i:d}" for i in range(7))
    print(hdr)
    print("-" * 115)
    for i, class_name in enumerate(behavior_names):
        row_vals = " | ".join(f"{test_cm[i, j]:6d}" for j in range(7))
        print(f"({i}) {class_name:21} | {row_vals}")
    print("="*115)
    
    # Generate and save visual confusion matrix using matplotlib and seaborn
    plt.figure(figsize=(10, 8))
    sns.heatmap(test_cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=behavior_names, yticklabels=behavior_names)
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.title('Confusion Matrix - Consolidated Test Videos (SVM)')
    cm_img_path = os.path.join(base_dir, "combined_test_confusion_matrix.png")
    plt.savefig(cm_img_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved visual confusion matrix plot to: {cm_img_path}\n")

if __name__ == "__main__":
    main()

