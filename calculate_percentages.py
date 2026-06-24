import os
import xml.etree.ElementTree as ET
import pandas as pd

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

def parse_xml_annotations(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    video_id = root.attrib.get('id', os.path.splitext(os.path.basename(xml_path))[0])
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
            
            behaviours.append({
                'category': category,
                'start_sec': start_sec,
                'end_sec': end_sec
            })
            
    return video_id, frames, duration, behaviours

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    
    if not os.path.exists(annotations_dir):
        print(f"Error: 'Annotations' folder not found in {base_dir}")
        return
        
    xml_files = [f for f in os.listdir(annotations_dir) if f.endswith(".xml")]
    print(f"Found {len(xml_files)} annotation files in {annotations_dir}")
    
    results = []
    total_dataset_seconds = 0
    total_armflapping_seconds = 0
    total_headbanging_seconds = 0
    total_spinning_seconds = 0
    total_background_seconds = 0
    
    for xml_file in xml_files:
        xml_path = os.path.join(annotations_dir, xml_file)
        try:
            video_id, frames, duration, behaviours = parse_xml_annotations(xml_path)
        except Exception as e:
            print(f"Error parsing {xml_file}: {e}")
            continue
            
        # Segment duration second-by-second to count overlapping/non-overlapping behaviors
        # Initialize a timeline of seconds
        timeline = ["background"] * int(duration + 1)
        for b in behaviours:
            cat = b['category']
            # Map category name variants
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
        
        # Accumulate for dataset-wide stats
        total_dataset_seconds += total_sec
        total_armflapping_seconds += arm_sec
        total_headbanging_seconds += head_sec
        total_spinning_seconds += spin_sec
        total_background_seconds += bg_sec
        
        results.append({
            "Video ID": video_id,
            "Duration (sec)": duration,
            "ArmFlapping (%)": round((arm_sec / total_sec) * 100, 2),
            "HeadBanging (%)": round((head_sec / total_sec) * 100, 2),
            "Spinning (%)": round((spin_sec / total_sec) * 100, 2),
            "Background (%)": round((bg_sec / total_sec) * 100, 2)
        })
        
    df = pd.DataFrame(results)
    output_path = os.path.join(base_dir, "autism_behaviors_percentages.csv")
    df.to_csv(output_path, index=False)
    
    print("\n" + "="*50)
    print("DATASET-WIDE SUMMARY STATISTICS")
    print("="*50)
    print(f"Total Videos Analyzed: {len(results)}")
    print(f"Total Cumulative Duration: {total_dataset_seconds} seconds (~{total_dataset_seconds/60:.2f} minutes)")
    print("-"*50)
    print(f"Hand/Arm Flapping: {total_armflapping_seconds} sec ({ (total_armflapping_seconds/total_dataset_seconds)*100 :.2f}%)")
    print(f"Head Banging:      {total_headbanging_seconds} sec ({ (total_headbanging_seconds/total_dataset_seconds)*100 :.2f}%)")
    print(f"Spinning:          {total_spinning_seconds} sec ({ (total_spinning_seconds/total_dataset_seconds)*100 :.2f}%)")
    print(f"Background:        {total_background_seconds} sec ({ (total_background_seconds/total_dataset_seconds)*100 :.2f}%)")
    print("="*50)
    print(f"Detailed percentages per video saved to:\n  {output_path}\n")

if __name__ == "__main__":
    main()
