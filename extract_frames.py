import os
import sys

try:
    import cv2
except ImportError:
    print("Error: OpenCV is required. Please install it using: pip install opencv-python")
    sys.exit(1)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(base_dir, "videos")
    train_dir = os.path.join(base_dir, "train")
    
    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
        print(f"Created directory: {train_dir}")
        
    video_name = "siri.mp4"
    video_path = os.path.join(videos_dir, video_name)
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        return
        
    print(f"Opening video file: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file.")
        return
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames in video: {total_frames}")
    
    frame_idx = 0
    print("Extracting frames as JPGs to 'train/' folder...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        out_name = f"siri.mp4_{frame_idx}.jpg"
        out_path = os.path.join(train_dir, out_name)
        
        cv2.imwrite(out_path, frame)
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Extracted {frame_idx}/{total_frames} frames...")
            
    cap.release()
    print(f"Finished! Extracted {frame_idx} frames. Files saved in: {train_dir}")

if __name__ == "__main__":
    main()
