import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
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
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    
    if not os.path.exists(svm_path):
        print(f"Error: Trained SVM model not found at '{svm_path}'. Please train it first using train_model.py.")
        sys.exit(1)
        
    print("Loading best SVM model...")
    svm_model = joblib.load(svm_path)
    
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
        
    # Split into 70% Train/Val, 30% Test at video level (matching training splits)
    video_categories = [vid['category'] for vid in loaded_videos]
    train_val_vids, test_vids = train_test_split(
        loaded_videos, test_size=0.30, random_state=42, stratify=video_categories
    )
    
    # Split Train/Val further into 80% Train, 20% Val
    train_val_categories = [vid['category'] for vid in train_val_vids]
    train_vids, val_vids = train_test_split(
        train_val_vids, test_size=0.20, random_state=42, stratify=train_val_categories
    )
    
    print("\n" + "="*80)
    print("CONSOLIDATED METRICS ON TRAINING SPLIT VIDEOS")
    print("="*80)
    print(f"Total Training Videos: {len(train_vids)}")
    print("List of Training Videos:")
    for vid in sorted([v['xml_file'] for v in train_vids]):
        print(f"  - {vid}")
    print("-"*80)
    
    # Concatenate frames for splits
    X_train_raw = np.vstack([vid['X'] for vid in train_vids])
    y_train_raw = np.concatenate([vid['y'] for vid in train_vids])
    
    X_val_raw = np.vstack([vid['X'] for vid in val_vids])
    y_val_raw = np.concatenate([vid['y'] for vid in val_vids])
    
    X_test_raw = np.vstack([vid['X'] for vid in test_vids])
    y_test_raw = np.concatenate([vid['y'] for vid in test_vids])
    
    # Downsample splits (matching train_model.py limits)
    X_train_down, y_train_down = downsample_classes(X_train_raw, y_train_raw, max_samples_per_class=5000, random_seed=42)
    X_val_down, y_val_down = downsample_classes(X_val_raw, y_val_raw, max_samples_per_class=1000, random_seed=42)
    X_test_down, y_test_down = downsample_classes(X_test_raw, y_test_raw, max_samples_per_class=1500, random_seed=42)
    
    # Predictions
    print("Running predictions on all splits...")
    preds_train_raw = svm_model.predict(X_train_raw)
    preds_train_down = svm_model.predict(X_train_down)
    
    preds_val_raw = svm_model.predict(X_val_raw)
    preds_val_down = svm_model.predict(X_val_down)
    
    preds_test_raw = svm_model.predict(X_test_raw)
    preds_test_down = svm_model.predict(X_test_down)
    
    behavior_names = {
        0: 'Normal Behavior',
        1: 'Hand Flapping',
        2: 'Body Rocking',
        3: 'Spinning',
        4: 'Head Banging',
        5: 'Toe Walking',
        6: 'Repetitive Movements'
    }
    
    # Helper to calculate metrics dict
    def get_metrics(y_true, y_pred):
        metrics = {}
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['macro_precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['macro_recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['weighted_precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['weighted_recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        metrics['class_prec'] = precision_score(y_true, y_pred, average=None, labels=range(7), zero_division=0)
        metrics['class_rec'] = recall_score(y_true, y_pred, average=None, labels=range(7), zero_division=0)
        metrics['class_f1'] = f1_score(y_true, y_pred, average=None, labels=range(7), zero_division=0)
        metrics['class_support'] = [np.sum(y_true == c) for c in range(7)]
        return metrics

    m_train_raw = get_metrics(y_train_raw, preds_train_raw)
    m_train_down = get_metrics(y_train_down, preds_train_down)
    
    m_val_raw = get_metrics(y_val_raw, preds_val_raw)
    m_val_down = get_metrics(y_val_down, preds_val_down)
    
    m_test_raw = get_metrics(y_test_raw, preds_test_raw)
    m_test_down = get_metrics(y_test_down, preds_test_down)
    
    # ------------------ PRINT CONSOLE REPORT ------------------
    print("\n### 1. OVERALL METRICS COMPARISON (EVALUATED TOGETHER)")
    print("-" * 110)
    print(f"{'Split Name':15} | {'Frames':7} | {'Accuracy':10} | {'Macro Prec':10} | {'Macro Rec':10} | {'Macro F1':10} | {'Weighted F1':11}")
    print("-" * 110)
    print(f"{'Train (Raw)':15} | {len(y_train_raw):7d} | {m_train_raw['accuracy']*100:9.2f}% | {m_train_raw['macro_precision']*100:9.2f}% | {m_train_raw['macro_recall']*100:9.2f}% | {m_train_raw['macro_f1']*100:9.2f}% | {m_train_raw['weighted_f1']*100:10.2f}%")
    print(f"{'Train (Down)':15} | {len(y_train_down):7d} | {m_train_down['accuracy']*100:9.2f}% | {m_train_down['macro_precision']*100:9.2f}% | {m_train_down['macro_recall']*100:9.2f}% | {m_train_down['macro_f1']*100:9.2f}% | {m_train_down['weighted_f1']*100:10.2f}%")
    print("-" * 110)
    print(f"{'Val (Raw)':15} | {len(y_val_raw):7d} | {m_val_raw['accuracy']*100:9.2f}% | {m_val_raw['macro_precision']*100:9.2f}% | {m_val_raw['macro_recall']*100:9.2f}% | {m_val_raw['macro_f1']*100:9.2f}% | {m_val_raw['weighted_f1']*100:10.2f}%")
    print(f"{'Val (Down)':15} | {len(y_val_down):7d} | {m_val_down['accuracy']*100:9.2f}% | {m_val_down['macro_precision']*100:9.2f}% | {m_val_down['macro_recall']*100:9.2f}% | {m_val_down['macro_f1']*100:9.2f}% | {m_val_down['weighted_f1']*100:10.2f}%")
    print("-" * 110)
    print(f"{'Test (Raw)':15} | {len(y_test_raw):7d} | {m_test_raw['accuracy']*100:9.2f}% | {m_test_raw['macro_precision']*100:9.2f}% | {m_test_raw['macro_recall']*100:9.2f}% | {m_test_raw['macro_f1']*100:9.2f}% | {m_test_raw['weighted_f1']*100:10.2f}%")
    print(f"{'Test (Down)':15} | {len(y_test_down):7d} | {m_test_down['accuracy']*100:9.2f}% | {m_test_down['macro_precision']*100:9.2f}% | {m_test_down['macro_recall']*100:9.2f}% | {m_test_down['macro_f1']*100:9.2f}% | {m_test_down['weighted_f1']*100:10.2f}%")
    print("="*110)
    
    print("\n### 2. BEHAVIOR-WISE DETAILED METRICS FOR TRAINING VIDEOS (RAW)")
    print("-" * 80)
    print(f"{'Behavior Category':25} | {'Precision':10} | {'Recall':10} | {'F1-Score':10} | {'Support':10}")
    print("-" * 80)
    for class_id, class_name in behavior_names.items():
        prec = m_train_raw['class_prec'][class_id] * 100
        rec = m_train_raw['class_rec'][class_id] * 100
        f1 = m_train_raw['class_f1'][class_id] * 100
        sup = m_train_raw['class_support'][class_id]
        print(f"{class_name:25} | {prec:8.2f}% | {rec:8.2f}% | {f1:8.2f}% | {sup:10d}")
    print("="*80)
    
    print("\n### 3. BEHAVIOR-WISE DETAILED METRICS FOR TRAINING VIDEOS (DOWNSAMPLED)")
    print("-" * 80)
    print(f"{'Behavior Category':25} | {'Precision':10} | {'Recall':10} | {'F1-Score':10} | {'Support':10}")
    print("-" * 80)
    for class_id, class_name in behavior_names.items():
        prec = m_train_down['class_prec'][class_id] * 100
        rec = m_train_down['class_rec'][class_id] * 100
        f1 = m_train_down['class_f1'][class_id] * 100
        sup = m_train_down['class_support'][class_id]
        print(f"{class_name:25} | {prec:8.2f}% | {rec:8.2f}% | {f1:8.2f}% | {sup:10d}")
    print("="*80)
    
    # Save results to a report file
    report_path = os.path.join(base_dir, "training_videos_evaluation_report.md")
    with open(report_path, "w") as f:
        f.write("# Training Videos Performance Evaluation Report\n\n")
        f.write("This report evaluates the SVM model on the training videos. For completeness, it displays overall metrics for all dataset splits side-by-side.\n\n")
        
        f.write("## 1. Overall Performance Metrics by Split\n\n")
        f.write("| Split Name | Total Frames | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(f"| **Train (Raw)** | {len(y_train_raw)} | {m_train_raw['accuracy']*100:.2f}% | {m_train_raw['macro_precision']*100:.2f}% | {m_train_raw['macro_recall']*100:.2f}% | {m_train_raw['macro_f1']*100:.2f}% | {m_train_raw['weighted_f1']*100:.2f}% |\n")
        f.write(f"| **Train (Downsampled)** | {len(y_train_down)} | {m_train_down['accuracy']*100:.2f}% | {m_train_down['macro_precision']*100:.2f}% | {m_train_down['macro_recall']*100:.2f}% | {m_train_down['macro_f1']*100:.2f}% | {m_train_down['weighted_f1']*100:.2f}% |\n")
        f.write(f"| **Val (Raw)** | {len(y_val_raw)} | {m_val_raw['accuracy']*100:.2f}% | {m_val_raw['macro_precision']*100:.2f}% | {m_val_raw['macro_recall']*100:.2f}% | {m_val_raw['macro_f1']*100:.2f}% | {m_val_raw['weighted_f1']*100:.2f}% |\n")
        f.write(f"| **Val (Downsampled)** | {len(y_val_down)} | {m_val_down['accuracy']*100:.2f}% | {m_val_down['macro_precision']*100:.2f}% | {m_val_down['macro_recall']*100:.2f}% | {m_val_down['macro_f1']*100:.2f}% | {m_val_down['weighted_f1']*100:.2f}% |\n")
        f.write(f"| **Test (Raw)** | {len(y_test_raw)} | {m_test_raw['accuracy']*100:.2f}% | {m_test_raw['macro_precision']*100:.2f}% | {m_test_raw['macro_recall']*100:.2f}% | {m_test_raw['macro_f1']*100:.2f}% | {m_test_raw['weighted_f1']*100:.2f}% |\n")
        f.write(f"| **Test (Downsampled)** | {len(y_test_down)} | {m_test_down['accuracy']*100:.2f}% | {m_test_down['macro_precision']*100:.2f}% | {m_test_down['macro_recall']*100:.2f}% | {m_test_down['macro_f1']*100:.2f}% | {m_test_down['weighted_f1']*100:.2f}% |\n\n")
        
        f.write("## 2. Behavior-wise Metrics (Raw Training Split)\n\n")
        f.write("| Behavior Category | Precision (%) | Recall (%) | F1-Score (%) | Support (Frames) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        for class_id, class_name in behavior_names.items():
            prec = m_train_raw['class_prec'][class_id] * 100
            rec = m_train_raw['class_rec'][class_id] * 100
            f1 = m_train_raw['class_f1'][class_id] * 100
            sup = m_train_raw['class_support'][class_id]
            f.write(f"| {class_name} | {prec:.2f}% | {rec:.2f}% | {f1:.2f}% | {sup} |\n")
        f.write("\n")
        
        f.write("## 3. Behavior-wise Metrics (Downsampled Training Split)\n\n")
        f.write("| Behavior Category | Precision (%) | Recall (%) | F1-Score (%) | Support (Frames) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        for class_id, class_name in behavior_names.items():
            prec = m_train_down['class_prec'][class_id] * 100
            rec = m_train_down['class_rec'][class_id] * 100
            f1 = m_train_down['class_f1'][class_id] * 100
            sup = m_train_down['class_support'][class_id]
            f.write(f"| {class_name} | {prec:.2f}% | {rec:.2f}% | {f1:.2f}% | {sup} |\n")
            
    print(f"\nSaved training videos metrics report to: {report_path}\n")

if __name__ == "__main__":
    main()
