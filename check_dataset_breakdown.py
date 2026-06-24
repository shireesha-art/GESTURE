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
        print("Error: Annotations or features directory not found.")
        return
        
    xml_files = sorted([f for f in os.listdir(annotations_dir) if f.endswith(".xml")])
    
    categories = {
        "armflapping": {"annotated": 0, "loaded": 0, "frames": 0, "missing": []},
        "headbanging": {"annotated": 0, "loaded": 0, "frames": 0, "missing": []},
        "spinning": {"annotated": 0, "loaded": 0, "frames": 0, "missing": []}
    }
    
    for xml_file in xml_files:
        xml_path = os.path.join(annotations_dir, xml_file)
        video_prefix = get_video_filename_prefix(xml_path)
        
        # Categorize based on XML filename
        lower_name = xml_file.lower()
        if "armflapping" in lower_name:
            cat = "armflapping"
        elif "headbanging" in lower_name:
            cat = "headbanging"
        elif "spinning" in lower_name:
            cat = "spinning"
        else:
            continue
            
        categories[cat]["annotated"] += 1
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            total_frames = int(root.find('frames').text)
        except Exception:
            continue
            
        # Check features
        feat_name_1 = f"{video_prefix}.mp4_0.npy"
        feat_name_2 = f"{video_prefix}_0.npy"
        has_features = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                       os.path.exists(os.path.join(features_dir, feat_name_2))
                       
        if has_features:
            categories[cat]["loaded"] += 1
            categories[cat]["frames"] += total_frames
        else:
            categories[cat]["missing"].append(xml_file)
            
    print("\n" + "="*80)
    print("DATASET DETAILED BREAKDOWN")
    print("="*80)
    print(f"{'Behavior Category':20} | {'Annotated Vids':15} | {'Loaded Vids':15} | {'Total Loaded Frames':20}")
    print("-"*80)
    
    total_annotated = 0
    total_loaded = 0
    total_frames = 0
    
    for cat, stats in categories.items():
        name = "Arm Flapping" if cat == "armflapping" else ("Head Banging" if cat == "headbanging" else "Spinning")
        print(f"{name:20} | {stats['annotated']:15d} | {stats['loaded']:15d} | {stats['frames']:20d}")
        total_annotated += stats['annotated']
        total_loaded += stats['loaded']
        total_frames += stats['frames']
        
    print("-"*80)
    print(f"{'Total':20} | {total_annotated:15d} | {total_loaded:15d} | {total_frames:20d}")
    print("="*80)
    
    for cat, stats in categories.items():
        if stats["missing"]:
            name = "Arm Flapping" if cat == "armflapping" else ("Head Banging" if cat == "headbanging" else "Spinning")
            print(f"\nMissing {name} Videos (Total {len(stats['missing'])}):")
            for m in stats["missing"]:
                print(f"  - {m}")

if __name__ == "__main__":
    main()
