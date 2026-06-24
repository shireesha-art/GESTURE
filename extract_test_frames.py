import os
import sys
import xml.etree.ElementTree as ET

try:
    import cv2
except ImportError:
    print("Error: OpenCV is required. Please install it using: pip install opencv-python")
    sys.exit(1)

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
    output_base_dir = os.path.join(base_dir, "test_frames")

    # List of 17 test videos
    test_xmls = [
        # Arm Flapping (6)
        "v_ArmFlapping_05.xml",
        "v_ArmFlapping_09.xml",
        "v_ArmFlapping_10.xml",
        "v_ArmFlapping_14.xml",
        "v_ArmFlapping_16.xml",
        "v_ArmFlapping_19.xml",
        # Head Banging (6)
        "v_HeadBanging_01.xml",
        "v_HeadBanging_02.xml",
        "v_HeadBanging_07.xml",
        "v_HeadBanging_15.xml",
        "v_HeadBanging_17.xml",
        "v_HeadBanging_18.xml",
        # Spinning (5)
        "v_Spinning_02.xml",
        "v_Spinning_07.xml",
        "v_Spinning_09.xml",
        "v_Spinning_11.xml",
        "v_Spinning_25.xml"
    ]

    print("="*60)
    print("TEST VIDEOS FRAME EXTRACTION")
    print("="*60)
    print(f"Targeting {len(test_xmls)} videos...")
    
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
        print(f"Created output root folder: {output_base_dir}")

    success_count = 0
    missing_count = 0

    for idx, xml_name in enumerate(test_xmls):
        xml_path = os.path.join(annotations_dir, xml_name)
        
        if not os.path.exists(xml_path):
            print(f"[{idx+1}/{len(test_xmls)}] Error: Annotation file not found: {xml_name}")
            missing_count += 1
            continue
            
        video_prefix = get_video_filename_prefix(xml_path)
        video_file = f"{video_prefix}.mp4"
        video_path = os.path.join(videos_dir, video_file)
        
        # Fallback check
        if not os.path.exists(video_path):
            alt_video_file = f"{xml_name.replace('.xml', '')}.mp4"
            video_path = os.path.join(videos_dir, alt_video_file)
            
        if not os.path.exists(video_path):
            print(f"[{idx+1}/{len(test_xmls)}] Skip: Video file for {xml_name} not found (searched for {video_file})")
            missing_count += 1
            continue

        video_label = xml_name.replace(".xml", "")
        video_out_dir = os.path.join(output_base_dir, video_label)
        if not os.path.exists(video_out_dir):
            os.makedirs(video_out_dir)

        print(f"[{idx+1}/{len(test_xmls)}] Extracting: {video_label} -> {video_out_dir}...")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"  Error: Could not open {video_path}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            out_name = f"{video_label}_{frame_idx}.jpg"
            out_path = os.path.join(video_out_dir, out_name)
            
            cv2.imwrite(out_path, frame)
            frame_idx += 1
            
        cap.release()
        print(f"  Finished: Extracted {frame_idx}/{total_frames} frames.")
        success_count += 1

    print("\n" + "="*60)
    print("EXTRACTION SUMMARY")
    print("="*60)
    print(f"Successfully processed: {success_count} videos")
    print(f"Skipped / Missing:       {missing_count} videos")
    print(f"All extracted frames are saved in: {output_base_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
