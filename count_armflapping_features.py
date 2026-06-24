import os
import xml.etree.ElementTree as ET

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

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    
    print("="*60)
    print("HANDFLAPPING (ARMFLAPPING) VIDEOS TRAINING STATUS")
    print("="*60)
    
    found_count = 0
    missing_count = 0
    
    # Check all 25 ArmFlapping XML annotation files
    for idx in range(1, 26):
        xml_name = f"v_ArmFlapping_{idx:02d}.xml"
        xml_path = os.path.join(annotations_dir, xml_name)
        
        if not os.path.exists(xml_path):
            print(f"  - {xml_name:22} : XML FILE MISSING")
            missing_count += 1
            continue
            
        video_prefix = get_video_filename_prefix(xml_path)
        
        # Verify if frame features are present in the features folder
        feat_name_1 = f"{video_prefix}.mp4_0.npy"
        feat_name_2 = f"{video_prefix}_0.npy"
        
        has_features = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                       os.path.exists(os.path.join(features_dir, feat_name_2))
                       
        if has_features:
            print(f"  - {xml_name:22} (ID: {video_prefix:12}) : LOADED & TRAINED")
            found_count += 1
        else:
            print(f"  - {xml_name:22} (ID: {video_prefix:12}) : MISSING FEATURES (Skipped)")
            missing_count += 1
            
    print("="*60)
    print(f"Total Handflapping Videos Annotated: 25")
    print(f"Total Handflapping Videos Trained:   {found_count}")
    print(f"Total Handflapping Videos Skipped:   {missing_count}")
    print("="*60)

if __name__ == "__main__":
    main()
