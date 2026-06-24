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
    
    xml_files = sorted([f for f in os.listdir(annotations_dir) if "headbanging" in f.lower() and f.endswith(".xml")])
    
    missing = []
    found = []
    
    for f in xml_files:
        xml_path = os.path.join(annotations_dir, f)
        prefix = get_video_filename_prefix(xml_path)
        
        feat_name_1 = f"{prefix}.mp4_0.npy"
        feat_name_2 = f"{prefix}_0.npy"
        
        has_features = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                       os.path.exists(os.path.join(features_dir, feat_name_2))
                       
        if has_features:
            found.append((f, prefix))
        else:
            missing.append((f, prefix))
            
    print(f"Total Headbanging Videos: {len(xml_files)}")
    print(f"  - Loaded with features: {len(found)}")
    print(f"  - Missing features: {len(missing)}")
    
    if missing:
        print("\nMissing Headbanging Videos:")
        for m_file, m_prefix in missing:
            # Check if the mp4 file exists in videos/
            mp4_exists = os.path.exists(os.path.join(base_dir, "videos", f"{m_prefix}.mp4"))
            status = "MP4 EXISTS" if mp4_exists else "MP4 MISSING"
            print(f"  - {m_file:22} (Prefix: {m_prefix:12}) : {status}")

if __name__ == "__main__":
    main()
