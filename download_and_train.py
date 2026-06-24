import os
import sys
import subprocess

def install_package(package):
    print(f"Installing/upgrading {package} to ensure latest YouTube signature support...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", package])
    except Exception as e:
        print(f"Warning: Could not upgrade {package}: {e}")


def download_video(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(base_dir, "videos")
    output_path = os.path.join(videos_dir, f"{video_id}.mp4")
    
    if os.path.exists(output_path):
        print(f"Video {video_id}.mp4 already exists. Skipping download.")
        return True
        
    print(f"\nDownloading video: {url} ...")
    try:
        # Run yt-dlp via Python module to avoid PATH issues
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", "best[ext=mp4]/mp4/best",
            "-o", os.path.join(videos_dir, "%(id)s.%(ext)s"),
            url
        ]
        subprocess.check_call(cmd)
        
        # Verify the file was downloaded
        if os.path.exists(output_path):
            print(f"Successfully downloaded {video_id}.mp4")
            return True
        else:
            # Check if it was downloaded with a different extension
            for f in os.listdir(videos_dir):
                if f.startswith(video_id):
                    ext = os.path.splitext(f)[1]
                    if ext != ".mp4":
                        os.rename(os.path.join(videos_dir, f), output_path)
                        print(f"Downloaded and renamed {f} to {video_id}.mp4")
                        return True
            print(f"Error: Download finished but could not find the file for video ID {video_id}.")
            return False
    except Exception as e:
        print(f"Failed to download video {video_id}: {e}")
        return False

def main():
    # 1. Install yt-dlp if needed
    install_package("yt-dlp")
    
    # 2. Target video IDs (v_HeadBanging_04 and v_HeadBanging_08)
    video_ids = ["pzPhXbGEpSo", "Pqd9Vu-juPI"]
    
    success_count = 0
    for vid_id in video_ids:
        if download_video(vid_id):
            success_count += 1
            
    if success_count == 0:
        print("\nError: Could not download any of the target videos. Cannot proceed with feature extraction.")
        return
        
    # 3. Import extraction and training modules
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    import extract_features
    import train_model
    
    # 4. Extract features
    print("\nInitializing feature extraction model...")
    extract_features.init_models()
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(base_dir, "videos")
    features_dir = os.path.join(base_dir, "features")
    
    for vid_id in video_ids:
        video_path = os.path.join(videos_dir, f"{vid_id}.mp4")
        if os.path.exists(video_path):
            print(f"\nExtracting features for: {vid_id}.mp4...")
            extract_features.extract_features_for_video(video_path, features_dir, vid_id)
            
    # 5. Retrain the model
    print("\nRetraining the SVM model with the new features...")
    train_model.main()
    
    print("\nDone! Download, feature extraction, and retraining completed successfully.")

if __name__ == "__main__":
    main()
