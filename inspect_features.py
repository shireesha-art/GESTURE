import os
import numpy as np

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    features_dir = os.path.join(base_dir, "features")
    
    if not os.path.exists(features_dir):
        print("Features directory not found.")
        return
        
    files = [f for f in os.listdir(features_dir) if f.endswith(".npy")]
    if not files:
        print("No feature files found.")
        return
        
    feat_path = os.path.join(features_dir, files[0])
    feat = np.load(feat_path)
    
    print(f"File inspected: {files[0]}")
    print(f"Shape: {feat.shape}")
    print(f"Min: {feat.min():.6f}")
    print(f"Max: {feat.max():.6f}")
    print(f"Mean: {feat.mean():.6f}")
    print(f"Std: {feat.std():.6f}")
    print(f"First 10 values: {feat[:10]}")

if __name__ == "__main__":
    main()
