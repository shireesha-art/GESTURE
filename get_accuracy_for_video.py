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

def normalize_id(video_id):
    video_id = video_id.lower().strip()
    replacements = {
        'l': 'i',
        '1': 'i',
        'o': '0',
    }
    for old, new in replacements.items():
        video_id = video_id.replace(old, new)
    return video_id

def build_temporal_features(features, labels, window_size=5):
    X, y = [], []
    half_w = window_size // 2
    for i in range(half_w, len(features) - half_w):
        window = features[i - half_w : i + half_w + 1].flatten()
        X.append(window)
        y.append(labels[i])
    return np.array(X), np.array(y)

def main():
    if len(sys.argv) < 2:
        print("Error: Please provide a video filename, prefix, path, or ID.")
        print("Usage:")
        print("  python get_accuracy_for_video.py <video_id_or_path>")
        print("Example:")
        print("  python get_accuracy_for_video.py v_ArmFlapping_14")
        print("  python get_accuracy_for_video.py pz1nIbRWb2M")
        sys.exit(1)
        
    input_target = sys.argv[1]
    base_name = os.path.splitext(os.path.basename(input_target))[0]
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    
    if not os.path.exists(svm_path):
        print(f"Error: Trained SVM model not found at '{svm_path}'. Please train it first.")
        sys.exit(1)
        
    # Resolve XML file
    xml_files = [f for f in os.listdir(annotations_dir) if f.endswith(".xml")]
    selected_xml = None
    
    # Try normalized matching to handle i/l/I/1 and o/O/0 typos
    norm_base = normalize_id(base_name)
    
    for f in xml_files:
        xml_path = os.path.join(annotations_dir, f)
        prefix = get_video_filename_prefix(xml_path)
        
        norm_file = normalize_id(os.path.splitext(f)[0])
        norm_prefix = normalize_id(prefix)
        
        # Check direct matches
        if norm_base == norm_file or \
           norm_base == norm_prefix or \
           norm_base in norm_file:
            selected_xml = f
            break
            
    if not selected_xml:
        # Check if v_ prefix needs to be added
        for f in xml_files:
            xml_path = os.path.join(annotations_dir, f)
            prefix = get_video_filename_prefix(xml_path)
            alt_name = "v_" + base_name
            norm_alt_name = normalize_id(alt_name)
            norm_file = normalize_id(os.path.splitext(f)[0])
            if norm_alt_name == norm_file or norm_alt_name in norm_file:
                selected_xml = f
                break

    if not selected_xml:
        print(f"Error: Could not find any annotation file matching target '{input_target}' in the Annotations folder.")
        sys.exit(1)
        
    xml_path = os.path.join(annotations_dir, selected_xml)
    video_prefix = get_video_filename_prefix(xml_path)
    video_name = os.path.splitext(selected_xml)[0]
    
    print("Loading SVM Model...")
    svm_model = joblib.load(svm_path)
    
    print(f"Parsing annotations from: {selected_xml} (Prefix: {video_prefix})")
    total_frames, fps, behaviours = parse_xml_annotations(xml_path)
    
    # Ground Truth Labels
    labels = np.zeros(total_frames, dtype=int)
    for b in behaviours:
        cat_idx = map_category_to_id(b['category'])
        labels[b['start_frame'] : b['end_frame'] + 1] = cat_idx
        
    # Load Frame Features
    print("Loading frame feature vectors...")
    video_features = []
    loaded_count = 0
    for f_idx in range(total_frames):
        feat_name = f"{video_prefix}.mp4_{f_idx}.npy"
        feat_path = os.path.join(features_dir, feat_name)
        if not os.path.exists(feat_path):
            alt_feat_name = f"{video_prefix}_{f_idx}.npy"
            feat_path = os.path.join(features_dir, alt_feat_name)
            
        if os.path.exists(feat_path):
            video_features.append(np.load(feat_path))
            loaded_count += 1
        else:
            if video_features:
                video_features.append(np.zeros_like(video_features[-1]))
            else:
                video_features.append(np.zeros(1280))
                
    if loaded_count == 0:
        print(f"Error: No features found in features folder for video prefix: '{video_prefix}'")
        return
        
    print(f"Successfully loaded {loaded_count} features.")
    
    # Reconstruct X and y with window size 5
    video_features = np.array(video_features)
    X_vid, y_vid = build_temporal_features(video_features, labels, window_size=5)
    
    # Predict
    preds = svm_model.predict(X_vid)
    
    # Calculate classification metrics on the temporal window segments
    accuracy = accuracy_score(y_vid, preds)
    precision = precision_score(y_vid, preds, average='macro', zero_division=0)
    recall = recall_score(y_vid, preds, average='macro', zero_division=0)
    f1 = f1_score(y_vid, preds, average='macro', zero_division=0)
    
    # Target behaviors
    behavior_names = {
        0: 'Normal Behavior',
        1: 'Hand Flapping',
        3: 'Spinning',
        4: 'Head Banging'
    }
    
    print("\n" + "="*70)
    print(f"ANALYSIS REPORT FOR VIDEO: {video_name} (Prefix: {video_prefix})")
    print("="*70)
    print(f"Total Video Frames:  {total_frames}")
    print(f"Total Video Duration:{total_frames / fps:.2f} seconds")
    print(f"Overall Model Accuracy on this Video: {accuracy * 100:.2f}%")
    print(f"Macro Precision:     {precision * 100:.2f}%")
    print(f"Macro Recall:        {recall * 100:.2f}%")
    print(f"Macro F1 Score:      {f1 * 100:.2f}%")
    print("-"*70)
    print("Behavior-wise Percentages Comparison:")
    print(f"{'Behavior Category':25} | {'Ground Truth (%)':18} | {'SVM Predicted (%)':18}")
    print("-"*70)
    
    for cat_idx, cat_name in behavior_names.items():
        # GT Percentage
        gt_count = np.sum(y_vid == cat_idx)
        gt_pct = (gt_count / len(y_vid)) * 100
        
        # Pred Percentage
        pred_count = np.sum(preds == cat_idx)
        pred_pct = (pred_count / len(preds)) * 100
        
        print(f"{cat_name:25} | {gt_pct:16.2f}% | {pred_pct:16.2f}%")
    print("="*70)

if __name__ == "__main__":
    main()
