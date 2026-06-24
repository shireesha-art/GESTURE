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
    videos_dir = os.path.join(base_dir, "videos")
    features_dir = os.path.join(base_dir, "features")
    
    print("="*75)
    print("SPINNING VIDEOS DETAILED STATUS")
    print("="*75)
    
    missing_features_with_video = []
    missing_video_and_features = []
    fully_trained = []
    
    for idx in range(1, 26):
        xml_name = f"v_Spinning_{idx:02d}.xml"
        xml_path = os.path.join(annotations_dir, xml_name)
        
        if not os.path.exists(xml_path):
            continue
            
        prefix = get_video_filename_prefix(xml_path)
        
        video_exists = os.path.exists(os.path.join(videos_dir, f"{prefix}.mp4"))
        
        feat_name_1 = f"{prefix}.mp4_0.npy"
        feat_name_2 = f"{prefix}_0.npy"
        features_exist = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                         os.path.exists(os.path.join(features_dir, feat_name_2))
                         
        status_info = {
            "xml": xml_name,
            "id": prefix,
            "video_exists": video_exists,
            "features_exist": features_exist
        }
        
        if features_exist:
            fully_trained.append(status_info)
        elif video_exists:
            missing_features_with_video.append(status_info)
        else:
            missing_video_and_features.append(status_info)
            
    print(f"Total Spinning Videos: 25")
    print(f"  - Fully Trained (Features exist): {len(fully_trained)} / 25")
    print(f"  - Unprocessed but MP4 exists:     {len(missing_features_with_video)} / 25")
    print(f"  - Missing MP4 & Features:        {len(missing_video_and_features)} / 25")
    print("-" * 75)
    
    if missing_features_with_video:
        print("\nTHE 4 UNPROCESSED SPINNING VIDEOS (MP4 present, features missing):")
        for idx, item in enumerate(missing_features_with_video):
            print(f"  {idx+1}. {item['xml']:18} (Video ID: {item['id']:12})")
            
    if missing_video_and_features:
        print("\nSKIPPED SPINNING VIDEOS (No MP4 file in videos/ folder):")
        for idx, item in enumerate(missing_video_and_features):
            print(f"  - {item['xml']:18} (Video ID: {item['id']:12})")
            
    print("="*75)

if __name__ == "__main__":
    main()
