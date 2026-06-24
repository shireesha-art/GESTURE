import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    features_dir = os.path.join(base_dir, "features")
    
    if not os.path.exists(features_dir):
        print("Features directory not found.")
        return
        
    files = os.listdir(features_dir)
    siri_files = [f for f in files if "siri" in f.lower()]
    
    print(f"Found {len(siri_files)} feature files for 'siri':")
    for f in siri_files[:10]:
        print(f"  - {f}")
    if len(siri_files) > 10:
        print(f"  ... and {len(siri_files) - 10} more.")

if __name__ == "__main__":
    main()
