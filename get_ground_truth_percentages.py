import os
import sys
import xml.etree.ElementTree as ET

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
            
            behaviours.append({
                'category': category,
                'start_sec': start_sec,
                'end_sec': end_sec
            })
            
    return frames, duration, behaviours

def main():
    if len(sys.argv) < 2:
        print("Error: Please specify the XML file or video ID.")
        print("Usage:")
        print("  python get_ground_truth_percentages.py <video_id_or_name>")
        print("Example:")
        print("  python get_ground_truth_percentages.py v_ArmFlapping_01")
        sys.exit(1)
        
    input_target = sys.argv[1]
    
    # Resolve file name
    base_name = os.path.splitext(os.path.basename(input_target))[0]
    if not base_name.endswith(".xml"):
        xml_name = base_name + ".xml"
    else:
        xml_name = base_name
        
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    xml_path = os.path.join(annotations_dir, xml_name)
    
    # Try searching by prefix if direct name does not exist
    if not os.path.exists(xml_path):
        found = False
        for f in os.listdir(annotations_dir):
            if f.endswith(".xml"):
                path_to_check = os.path.join(annotations_dir, f)
                prefix = get_video_filename_prefix(path_to_check)
                if base_name == prefix or base_name in f:
                    xml_path = path_to_check
                    xml_name = f
                    found = True
                    break
        if not found:
            print(f"Error: Could not find annotations for video/id: '{input_target}'")
            print("Please make sure the name or prefix matches a file in the 'Annotations/' folder.")
            sys.exit(1)
            
    try:
        frames, duration, behaviours = parse_xml_annotations(xml_path)
    except Exception as e:
        print(f"Error parsing XML file '{xml_name}': {e}")
        sys.exit(1)
        
    # Segment duration second-by-second to compute percentages
    timeline = ["background"] * int(duration + 1)
    for b in behaviours:
        cat = b['category']
        if 'flap' in cat or 'armflapping' in cat or 'handflapping' in cat:
            category_name = 'armflapping'
        elif 'head' in cat or 'headbanging' in cat:
            category_name = 'headbanging'
        elif 'spin' in cat or 'spinning' in cat:
            category_name = 'spinning'
        else:
            category_name = 'background'
            
        start_s = int(b['start_sec'])
        end_s = int(b['end_sec'])
        
        for s in range(start_s, min(end_s + 1, len(timeline))):
            timeline[s] = category_name
            
    total_sec = len(timeline)
    arm_sec = timeline.count("armflapping")
    head_sec = timeline.count("headbanging")
    spin_sec = timeline.count("spinning")
    bg_sec = timeline.count("background")
    
    print("="*60)
    print(f"BEHAVIOR PERCENTAGES FOR: {xml_name.replace('.xml', '')}")
    print("="*60)
    print(f"Total Duration: {duration} seconds")
    print(f"Total Frames:   {frames} frames")
    print("-"*60)
    print(f"  - Handflapping (Armflapping): { (arm_sec / total_sec) * 100 :6.2f}% ({arm_sec}s)")
    print(f"  - Head Banging:               { (head_sec / total_sec) * 100 :6.2f}% ({head_sec}s)")
    print(f"  - Spinning:                  { (spin_sec / total_sec) * 100 :6.2f}% ({spin_sec}s)")
    print(f"  - Background:                { (bg_sec / total_sec) * 100 :6.2f}% ({bg_sec}s)")
    print("="*60)

if __name__ == "__main__":
    main()
