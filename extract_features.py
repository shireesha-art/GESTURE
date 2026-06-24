import os
import sys

# Define required packages check
try:
    import cv2
except ImportError:
    print("Error: OpenCV is required. Please install it using: pip install opencv-python")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("Error: numpy is required. Please install it using: pip install numpy")
    sys.exit(1)

# Check for PyTorch or TensorFlow
has_torch = False
has_tf = False

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    from PIL import Image
    has_torch = True
    print("Using PyTorch backend for feature extraction.")
except ImportError:
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
        from tensorflow.keras.preprocessing import image
        has_tf = True
        print("Using TensorFlow backend for feature extraction.")
    except ImportError:
        print("Error: Feature extraction requires either PyTorch or TensorFlow.")
        print("Please install one of them:")
        print("  pip install torch torchvision")
        print("  or")
        print("  pip install tensorflow")
        sys.exit(1)

# Global variables for models
torch_model = None
torch_preprocess = None
tf_model = None
device = None

def init_models():
    global torch_model, torch_preprocess, tf_model, device
    if has_torch:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")
        torch_model = models.mobilenet_v2(pretrained=True)
        torch_model.classifier = torch.nn.Identity()
        torch_model = torch_model.to(device)
        torch_model.eval()
        torch_preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    elif has_tf:
        tf_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

def extract_features_for_video(video_path, output_dir, prefix):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return False
        
    frame_idx = 0
    if has_torch:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            # Preprocess
            tensor_img = torch_preprocess(pil_img).unsqueeze(0).to(device)
            # Predict
            with torch.no_grad():
                features = torch_model(tensor_img).squeeze().cpu().numpy()
            # Save
            out_name = f"{prefix}.mp4_{frame_idx}.npy"
            np.save(os.path.join(output_dir, out_name), features)
            frame_idx += 1
    elif has_tf:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized_frame = cv2.resize(frame_rgb, (224, 224))
            x = image.img_to_array(resized_frame)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            features = tf_model.predict(x, verbose=0).squeeze()
            out_name = f"{prefix}.mp4_{frame_idx}.npy"
            np.save(os.path.join(output_dir, out_name), features)
            frame_idx += 1
            
    cap.release()
    print(f"Extracted features for {frame_idx} frames from '{prefix}.mp4'.")
    return True

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(base_dir, "videos")
    features_dir = os.path.join(base_dir, "features")
    
    if not os.path.exists(features_dir):
        os.makedirs(features_dir)
        
    # Check arguments
    target_video = sys.argv[1] if len(sys.argv) > 1 else None
    
    init_models()
    
    if target_video:
        # Extract single target video
        video_path = os.path.join(videos_dir, target_video)
        if not os.path.exists(video_path):
            # Try appending .mp4
            if not target_video.endswith(".mp4"):
                video_path = os.path.join(videos_dir, target_video + ".mp4")
                
        if not os.path.exists(video_path):
            print(f"Error: Video file not found: {target_video}")
            sys.exit(1)
            
        prefix = os.path.splitext(os.path.basename(video_path))[0]
        print(f"Extracting features for specific video: {os.path.basename(video_path)}")
        extract_features_for_video(video_path, features_dir, prefix)
    else:
        # Extract features for all videos in videos/ directory that are missing features
        all_videos = [f for f in os.listdir(videos_dir) if f.endswith(".mp4")]
        print(f"Found {len(all_videos)} total videos in videos/ folder.")
        
        extracted_count = 0
        for vid in all_videos:
            prefix = os.path.splitext(vid)[0]
            
            # Check if features already exist (check frame 0)
            feat_name_1 = f"{prefix}.mp4_0.npy"
            feat_name_2 = f"{prefix}_0.npy"
            
            has_features = os.path.exists(os.path.join(features_dir, feat_name_1)) or \
                           os.path.exists(os.path.join(features_dir, feat_name_2))
                           
            if not has_features:
                video_path = os.path.join(videos_dir, vid)
                print(f"Extracting missing features for: {vid} ...")
                success = extract_features_for_video(video_path, features_dir, prefix)
                if success:
                    extracted_count += 1
            else:
                pass
                
        if extracted_count == 0:
            print("No missing feature files detected. All videos in the videos/ folder are already processed!")
        else:
            print(f"Completed! Extracted features for {extracted_count} missing videos.")

if __name__ == "__main__":
    main()
