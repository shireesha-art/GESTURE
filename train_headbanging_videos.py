import os
import sys

# Add current folder to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import check_missing_headbanging
import extract_features
import train_model

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    videos_dir = os.path.join(base_dir, "videos")
    features_dir = os.path.join(base_dir, "features")
    
    # 1. Find the headbanging videos that have MP4 but no features
    xml_files = sorted([f for f in os.listdir(annotations_dir) if "headbanging" in f.lower() and f.endswith(".xml")])
    
    missing_with_mp4 = []
    
    for f in xml_files:
        xml_path = os.path.join(annotations_dir, f)
        prefix = check_missing_headbanging.get_video_filename_prefix(xml_path)
        
        feat_name_1 = f"{prefix}.mp4_0.npy"
        feat_name_2 = f"{prefix}_0.npy"
        
        has_features = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                       os.path.exists(os.path.join(features_dir, feat_name_2))
                       
        if not has_features:
            mp4_path = os.path.join(videos_dir, f"{prefix}.mp4")
            if os.path.exists(mp4_path):
                missing_with_mp4.append((prefix, mp4_path))
                
    if not missing_with_mp4:
        print("No headbanging videos are currently missing features while having an MP4 file!")
        print("Model is already trained on all available headbanging videos.")
        return
        
    print(f"Found {len(missing_with_mp4)} headbanging videos to process:")
    for prefix, mp4_path in missing_with_mp4:
        print(f"  - {os.path.basename(mp4_path)} (ID: {prefix})")
        
    # 2. Extract features for them
    print("\nInitializing feature extraction model...")
    extract_features.init_models()
    
    for prefix, mp4_path in missing_with_mp4:
        print(f"\nExtracting features for: {os.path.basename(mp4_path)}...")
        extract_features.extract_features_for_video(mp4_path, features_dir, prefix)
        
    # 3. Retrain the model
    print("\nRetraining the SVM model with the new features...")
    train_model.main()
    
    print("\nDone! Headbanging videos processed and model successfully retrained.")

if __name__ == "__main__":
    main()
