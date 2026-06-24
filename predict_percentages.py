import os
import sys
import numpy as np
import joblib
import xml.etree.ElementTree as ET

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
    try:
        import train_model
        train_model.main()
        print("Training completed successfully!")
    except Exception as e:
        print(f"Error during model training: {e}")
        sys.exit(1)

def main():
    if len(sys.argv) < 2:
        print("Error: Please provide a video filename, prefix, path, or ID.")
        print("Usage:")
        print("  python predict_percentages.py <video_id_or_path>")
        print("Example:")
        print("  python predict_percentages.py v_ArmFlapping_01")
        print("  python predict_percentages.py I7fdv1q9-m8")
        sys.exit(1)
        
    input_target = sys.argv[1]
    base_name = os.path.splitext(os.path.basename(input_target))[0]
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    
    # Resolve XML file to get the correct feature prefix
    xml_files = [f for f in os.listdir(annotations_dir) if f.endswith(".xml")]
    selected_xml = None
    
    norm_base = normalize_id(base_name)
    
    for f in xml_files:
        xml_path = os.path.join(annotations_dir, f)
        prefix = get_video_filename_prefix(xml_path)
        
        norm_file = normalize_id(os.path.splitext(f)[0])
        norm_prefix = normalize_id(prefix)
        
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
                
    if selected_xml:
        xml_path = os.path.join(annotations_dir, selected_xml)
        video_prefix = get_video_filename_prefix(xml_path)
    else:
        # Fallback to direct prefix name
        video_prefix = base_name[2:] if base_name.startswith('v_') else base_name
    
    print("="*60)
    print(f"ANALYZING PREDICTED BEHAVIORS FOR: {base_name}")
    print("="*60)
    
    # Find matching feature files
    # Feature files can be named <video_prefix>.mp4_<frame_idx>.npy or <video_prefix>_<frame_idx>.npy
    # Let's list all files in the features folder and filter
    if not os.path.exists(features_dir):
        print(f"Error: Features directory not found at: {features_dir}")
        sys.exit(1)
        
    all_features = os.listdir(features_dir)
    matching_files = []
    
    # We want to match files that start with our prefix
    for f in all_features:
        if f.endswith(".npy") and (f.startswith(video_prefix + ".mp4_") or f.startswith(video_prefix + "_")):
            matching_files.append(f)
            
    if not matching_files:
        print(f"Error: No pre-extracted feature files found for video prefix: '{video_prefix}'")
        print(f"Make sure frame feature files exist in the 'features/' directory, e.g. '{video_prefix}_0.npy'")
        sys.exit(1)
        
    # Sort files by frame index to load in sequential order
    # File format is prefix + suffix (e.g. prefix + ".mp4_X.npy" or prefix + "_X.npy")
    def get_frame_idx(filename):
        parts = filename.replace(".npy", "").split("_")
        try:
            return int(parts[-1])
        except ValueError:
            return 999999
            
    matching_files.sort(key=get_frame_idx)
    total_frames = len(matching_files)
    print(f"Found {total_frames} frame features for this video. Loading features...")
    
    # Load feature vectors
    video_features = []
    for f in matching_files:
        video_features.append(np.load(os.path.join(features_dir, f)))
        
    # Load Models
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    
    if not os.path.exists(svm_path):
        train_models_if_missing(base_dir)
        
    try:
        svm_model = joblib.load(svm_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
        
    # Build temporal frame windows (size 5)
    X_vid = build_temporal_features_for_prediction(video_features, window_size=5)
    
    # Run predictions
    svm_preds = svm_model.predict(X_vid)
    
    # Calculate percentages
    print("\n" + "="*60)
    print("PREDICTED AUTISM BEHAVIORS PERCENTAGE REPORT")
    print("="*60)
    print(f"{'Behavior Category':25} | {'SVM Model (%)':15}")
    print("-"*45)
    
    for cat_name, cat_idx in category_map.items():
        svm_count = np.sum(svm_preds == cat_idx)
        svm_pct = (svm_count / total_frames) * 100
        print(f"{cat_name:25} | {svm_pct:12.2f}%")
        
    print("="*60)
    print(f"Total Video Frames Analyzed: {total_frames}")
    print("="*60)

if __name__ == "__main__":
    main()
