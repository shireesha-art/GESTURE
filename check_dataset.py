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
    
    if not os.path.exists(annotations_dir) or not os.path.exists(features_dir):
        print("Error: Missing 'Annotations' or 'features' folder.")
        return
        
    xml_files = sorted([f for f in os.listdir(annotations_dir) if f.endswith(".xml")])
    
    categories = {
        "armflapping": {"total": 0, "loaded": 0, "missing_list": []},
        "headbanging": {"total": 0, "loaded": 0, "missing_list": []},
        "spinning": {"total": 0, "loaded": 0, "missing_list": []}
    }
    
    print("Checking features for each annotation file...\n")
    
    for xml_file in xml_files:
        xml_path = os.path.join(annotations_dir, xml_file)
        video_prefix = get_video_filename_prefix(xml_path)
        
        # Determine the primary category of the video based on its XML file name
        lower_name = xml_file.lower()
        if "armflapping" in lower_name:
            cat = "armflapping"
        elif "headbanging" in lower_name:
            cat = "headbanging"
        elif "spinning" in lower_name:
            cat = "spinning"
        else:
            continue
            
        categories[cat]["total"] += 1
        
        # Check if features exist for frame 0
        feat_name_1 = f"{video_prefix}.mp4_0.npy"
        feat_name_2 = f"{video_prefix}_0.npy"
        
        has_features = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                       os.path.exists(os.path.join(features_dir, feat_name_2))
                       
        if has_features:
            categories[cat]["loaded"] += 1
        else:
            categories[cat]["missing_list"].append(xml_file)
            
    print("="*60)
    print("TRAINING DATASET STATUS REPORT")
    print("="*60)
    print(f"{'Category':15} | {'Total Annotated':15} | {'Successfully Loaded':20} | {'Missing Features':15}")
    print("-"*60)
    for cat, stats in categories.items():
        missing_count = stats["total"] - stats["loaded"]
        print(f"{cat.capitalize():15} | {stats['total']:15d} | {stats['loaded']:20d} | {missing_count:15d}")
    print("="*60)
    
    # Detail missing videos
    has_missing = False
    for cat, stats in categories.items():
        if stats["missing_list"]:
            has_missing = True
            print(f"\nMissing {cat.capitalize()} videos (no features extracted):")
            for m in stats["missing_list"]:
                print(f"  - {m}")
                
    if not has_missing:
        print("\nAll videos have matching features! The model is trained on 100% of the annotations.")
    else:
        print("\nNote: The model only trains on videos that have features successfully loaded.")

if __name__ == "__main__":
    main()
