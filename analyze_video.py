import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import joblib

# Define behavior map
category_map = {
    'Normal Behavior': 0,
    'Hand Flapping': 1,
    'Body Rocking': 2,
    'Spinning': 3,
    'Head Banging': 4,
    'Toe Walking': 5,
    'Repetitive Movements': 6
}
inv_category_map = {v: k for k, v in category_map.items()}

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
                parts = time_range.split(':')
                if len(parts) == 2:
                    start_str, end_str = parts[0], parts[1]
                else:
                    start_str, end_str = parts[0], parts[0]
            elif '-' in time_range:
                parts = time_range.split('-')
                if len(parts) == 2:
                    start_str, end_str = parts[0], parts[1]
                else:
                    start_str, end_str = parts[0], parts[0]
            else:
                start_str, end_str = time_range, time_range
                
            start_sec = parse_time_to_seconds(start_str)
            end_sec = parse_time_to_seconds(end_str)
            
            start_frame = min(int(start_sec * fps), frames - 1)
            end_frame = min(int(end_sec * fps), frames - 1)
            
            behaviours.append({
                'category': category,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'start_sec': start_sec,
                'end_sec': end_sec
            })
            
    return frames, fps, behaviours

def build_temporal_features_for_prediction(features, window_size=5):
    X = []
    half_w = window_size // 2
    for i in range(len(features)):
        # Pad bounds with edge features to maintain frame count match
        window = []
        for w_idx in range(i - half_w, i + half_w + 1):
            clamped_idx = max(0, min(len(features) - 1, w_idx))
            window.append(features[clamped_idx])
        X.append(np.array(window).flatten())
    return np.array(X)

def train_models_if_missing(base_dir):
    print("\nModel files not found. Initiating model training via train_model.py...")
    import train_model
    try:
        train_model.main()
        print("Training completed successfully!")
    except Exception as e:
        print(f"Error during model training: {e}")
        sys.exit(1)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    
    # 1. Ask user for video choice
    print("="*60)
    print("AUTISM GESTURE VIDEO BEHAVIOR ANALYSIS")
    print("="*60)
    
    xml_files = [f for f in os.listdir(annotations_dir) if f.endswith(".xml")]
    
    # List a few sample videos
    print("Available dataset videos:")
    for idx, f in enumerate(xml_files[:10]):
        print(f"  [{idx + 1}] {os.path.splitext(f)[0]}")
    if len(xml_files) > 10:
        print(f"  ... and {len(xml_files) - 10} more.")
        
    print("\nEnter a video index (e.g. 1), a specific XML name (e.g. v_ArmFlapping_01),")
    print("or a YouTube video ID/prefix (e.g. I7fdv1q9-m8) to analyze:")
    user_input = input(">> ").strip()
    
    selected_xml = None
    if user_input.isdigit():
        val = int(user_input) - 1
        if 0 <= val < len(xml_files):
            selected_xml = xml_files[val]
    elif user_input.endswith(".xml") and os.path.exists(os.path.join(annotations_dir, user_input)):
        selected_xml = user_input
    elif os.path.exists(os.path.join(annotations_dir, user_input + ".xml")):
        selected_xml = user_input + ".xml"
    else:
        # Search by video ID / prefix
        for f in xml_files:
            xml_path = os.path.join(annotations_dir, f)
            prefix = get_video_filename_prefix(xml_path)
            if user_input == prefix or user_input in f:
                selected_xml = f
                break
                
    if not selected_xml:
        print(f"\nCould not find a matching XML annotation for: '{user_input}'")
        print("Using the default 'v_ArmFlapping_01.xml' for demonstration.")
        selected_xml = "v_ArmFlapping_01.xml"
        
    xml_path = os.path.join(annotations_dir, selected_xml)
    video_prefix = get_video_filename_prefix(xml_path)
    video_name = os.path.splitext(selected_xml)[0]
    
    print(f"\nAnalyzing video: {video_name} (Prefix: {video_prefix})")
    
    # Parse annotations (Ground Truth)
    try:
        total_frames, fps, behaviours = parse_xml_annotations(xml_path)
        print(f"  - Total Frames: {total_frames}")
        print(f"  - FPS: {fps:.2f}")
        print(f"  - Duration: {total_frames/fps:.2f} seconds")
    except Exception as e:
        print(f"Error parsing annotations: {e}")
        return
        
    # Calculate ground truth percentages
    gt_labels = np.zeros(total_frames, dtype=int)
    for b in behaviours:
        cat_idx = map_category_to_id(b['category'])
        gt_labels[b['start_frame'] : b['end_frame'] + 1] = cat_idx
        
    print("\n" + "-"*50)
    print("GROUND TRUTH PERCENTAGES (From Annotations)")
    print("-"*50)
    for cat_name, cat_idx in category_map.items():
        count = np.sum(gt_labels == cat_idx)
        percentage = (count / total_frames) * 100
        print(f"  {cat_name:25}: {percentage:6.2f}% ({count} frames)")
        
    # Load frame features for predictions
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
        print(f"\nWarning: No feature files found in {features_dir} for this video prefix.")
        print("Predictions cannot be generated without frame feature files.")
        return
        
    # Load model
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    
    if not os.path.exists(svm_path):
        train_models_if_missing(base_dir)
        
    try:
        svm_model = joblib.load(svm_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    # Build features window
    X_vid = build_temporal_features_for_prediction(video_features, window_size=5)
    
    # Predict
    svm_preds = svm_model.predict(X_vid)
    
    print("\n" + "-"*55)
    print("MODEL PREDICTIONS PERCENTAGES")
    print("-"*55)
    print(f"{'Behavior':25} | {'SVM Predict (%)':15}")
    print("-"*45)
    for cat_name, cat_idx in category_map.items():
        svm_count = np.sum(svm_preds == cat_idx)
        svm_pct = (svm_count / total_frames) * 100
        print(f"{cat_name:25} | {svm_pct:13.2f}%")
        
    # Save frame-by-frame analysis
    df_out = pd.DataFrame({
        'Frame': range(total_frames),
        'Ground_Truth_Class': [inv_category_map[c] for c in gt_labels],
        'SVM_Predicted_Class': [inv_category_map[c] for c in svm_preds]
    })
    
    output_csv = os.path.join(base_dir, f"{video_name}_analysis_report.csv")
    df_out.to_csv(output_csv, index=False)
    print(f"\nFrame-by-frame predictions saved to:\n  {output_csv}\n")

if __name__ == "__main__":
    main()
