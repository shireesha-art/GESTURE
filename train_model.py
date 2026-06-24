import os
import sys
import xml.etree.ElementTree as ET
import numpy as np

# Check and prompt for required dependencies
required_libs = ["numpy", "scikit-learn", "joblib", "pandas", "matplotlib", "seaborn"]
missing_libs = []
for lib in required_libs:
    try:
        if lib == "scikit-learn":
            import sklearn
        else:
            __import__(lib)
    except ImportError:
        missing_libs.append(lib)

if missing_libs:
    print(f"Error: Missing required packages: {missing_libs}")
    print("Please install them by running the following command in your terminal/cmd:")
    print(f"pip install {' '.join(missing_libs)}")
    sys.exit(1)

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def parse_time_to_seconds(time_str):
    time_str = time_str.strip()
    if len(time_str) == 4 and time_str.isdigit():
        # MMSS format (e.g., 0130 -> 1 min 30 sec -> 90 sec)
        minutes = int(time_str[:2])
        seconds = int(time_str[2:])
        return minutes * 60 + seconds
    elif len(time_str) == 2 and time_str.isdigit():
        # SS format (e.g., 18 -> 18 sec)
        return int(time_str)
    elif ':' in time_str:
        # MM:SS format just in case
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
                video_id = url_text.split('v=')[-1].split('&')[0]
                return video_id
            else:
                video_id = url_text.split('/')[-1]
                if video_id.endswith('.mp4'):
                    video_id = video_id[:-4]
                return video_id
    except Exception as e:
        print(f"Warning: Could not parse URL from {xml_path}: {e}")
    # Fallback to XML base name
    base_name = os.path.splitext(os.path.basename(xml_path))[0]
    # Remove prefix like 'v_' if present
    if base_name.startswith('v_'):
        base_name = base_name[2:]
    return base_name

def parse_xml_annotations(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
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
                start_str, end_str = time_range.split(':')
            elif '-' in time_range:
                start_str, end_str = time_range.split('-')
            else:
                start_str, end_str = time_range, time_range
                
            start_sec = parse_time_to_seconds(start_str)
            end_sec = parse_time_to_seconds(end_str)
            
            start_frame = min(int(start_sec * fps), frames - 1)
            end_frame = min(int(end_sec * fps), frames - 1)
            
            behaviours.append({
                'category': category,
                'start_frame': start_frame,
                'end_frame': end_frame
            })
            
    return frames, fps, behaviours

def build_temporal_features(features, labels, window_size=5):
    X, y = [], []
    half_w = window_size // 2
    for i in range(half_w, len(features) - half_w):
        # Concatenate adjacent frames to capture context
        window = features[i - half_w : i + half_w + 1].flatten()
        X.append(window)
        y.append(labels[i])
    return np.array(X), np.array(y)

def map_category_to_id(cat_name):
    cat_name = cat_name.strip().lower()
    if 'armflapping' in cat_name or 'handflapping' in cat_name or 'hand flapping' in cat_name or 'flap' in cat_name:
        return 1  # Hand Flapping
    elif 'bodyrocking' in cat_name or 'body rocking' in cat_name or 'rocking' in cat_name:
        return 2  # Body Rocking
    elif 'spinning' in cat_name or 'spin' in cat_name:
        return 3  # Spinning
    elif 'headbanging' in cat_name or 'head banging' in cat_name:
        return 4  # Head Banging
    elif 'toewalking' in cat_name or 'toe walking' in cat_name:
        return 5  # Toe Walking
    elif 'repetitive' in cat_name or 'repetitive movements' in cat_name or 'repetitivemovements' in cat_name:
        return 6  # Repetitive Movements
    else:
        return 0  # Normal Behavior (Normal/Background)

def downsample_classes(X, y, max_samples_per_class=5000, random_seed=42):
    selected_indices = []
    np.random.seed(random_seed)
    for class_id in range(7):
        class_indices = np.where(y == class_id)[0]
        if len(class_indices) > 0:
            num_to_sample = min(len(class_indices), max_samples_per_class)
            sampled = np.random.choice(class_indices, size=num_to_sample, replace=False)
            selected_indices.extend(sampled)
    selected_indices = np.array(selected_indices)
    np.random.shuffle(selected_indices)
    return X[selected_indices], y[selected_indices]

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    annotations_dir = os.path.join(base_dir, "Annotations")
    features_dir = os.path.join(base_dir, "features")
    
    if not os.path.exists(annotations_dir) or not os.path.exists(features_dir):
        print("Error: Missing 'Annotations' or 'features' folder in the current directory.")
        print(f"Make sure this script is placed inside: {base_dir}")
        sys.exit(1)
        
    behavior_names = [
        'Normal Behavior',
        'Hand Flapping',
        'Body Rocking',
        'Spinning',
        'Head Banging',
        'Toe Walking',
        'Repetitive Movements'
    ]
    
    loaded_videos = []
    xml_files = sorted([f for f in os.listdir(annotations_dir) if f.endswith(".xml")])
    
    print(f"Found {len(xml_files)} annotation files. Loading features and labels...")
    
    loaded_count = 0
    missing_count = 0
    
    for idx, xml_file in enumerate(xml_files):
        xml_path = os.path.join(annotations_dir, xml_file)
        video_prefix = get_video_filename_prefix(xml_path)
        
        try:
            total_frames, fps, behaviours = parse_xml_annotations(xml_path)
        except Exception as e:
            print(f"Error parsing {xml_file}: {e}")
            continue
            
        labels = np.zeros(total_frames, dtype=int)
        for b in behaviours:
            cat_idx = map_category_to_id(b['category'])
            labels[b['start_frame'] : b['end_frame'] + 1] = cat_idx
            
        video_features = []
        frames_loaded = 0
        
        for f_idx in range(total_frames):
            feat_name = f"{video_prefix}.mp4_{f_idx}.npy"
            feat_path = os.path.join(features_dir, feat_name)
            
            if not os.path.exists(feat_path):
                alt_feat_name = f"{video_prefix}_{f_idx}.npy"
                feat_path = os.path.join(features_dir, alt_feat_name)
                
            if os.path.exists(feat_path):
                video_features.append(np.load(feat_path))
                frames_loaded += 1
            else:
                if video_features:
                    video_features.append(np.zeros_like(video_features[-1]))
                else:
                    video_features.append(np.zeros(1280))
                    
        if frames_loaded > 0:
            video_features = np.array(video_features)
            X_vid, y_vid = build_temporal_features(video_features, labels, window_size=5)
            if len(X_vid) > 0:
                # Determine primary category for stratification
                lower_name = xml_file.lower()
                if "armflapping" in lower_name:
                    category = "armflapping"
                elif "headbanging" in lower_name:
                    category = "headbanging"
                elif "spinning" in lower_name:
                    category = "spinning"
                else:
                    category = "other"
                
                loaded_videos.append({
                    'video_prefix': video_prefix,
                    'xml_file': xml_file,
                    'category': category,
                    'X': X_vid,
                    'y': y_vid
                })
                loaded_count += 1
        else:
            missing_count += 1
            
    print(f"\nSuccessfully loaded features for {loaded_count} videos.")
    if missing_count > 0:
        print(f"Warning: {missing_count} videos had no matching feature files in the 'features' folder.")
        
    if not loaded_videos:
        print("Error: No features could be loaded.")
        sys.exit(1)
        
    train_all_mode = "--all" in sys.argv or "--train-all" in sys.argv
    
    if train_all_mode:
        print("\n--- Train-All Mode Activated ---")
        print("Training on all loaded videos (no video-level test/val split).")
        train_vids = loaded_videos
        val_vids = []
        test_vids = []
        
        # Concatenate frames for training
        X_train = np.vstack([vid['X'] for vid in train_vids])
        y_train = np.concatenate([vid['y'] for vid in train_vids])
        
        # Downsample training set to prevent MemoryError and balance dataset
        print("\nDownsampling classes to prevent MemoryError...")
        X_train, y_train = downsample_classes(X_train, y_train, max_samples_per_class=5000, random_seed=42)
        
        # In Train-All mode, evaluate on the training set itself as a sanity check
        X_val = X_train
        y_val = y_train
        X_test = X_train
        y_test = y_train
        
        print(f"Training set size (all data): {X_train.shape[0]}")
        print(f"Feature vector dimensionality per window: {X_train.shape[1]}")
    else:
        # Split into 70% Train/Val, 30% Test at video level
        print("\nSplitting videos into 70% Train/Val and 30% Test...")
        video_categories = [vid['category'] for vid in loaded_videos]
        train_val_vids, test_vids = train_test_split(
            loaded_videos, test_size=0.30, random_state=42, stratify=video_categories
        )
        
        # Split Train/Val further into 80% Train, 20% Val
        train_val_categories = [vid['category'] for vid in train_val_vids]
        train_vids, val_vids = train_test_split(
            train_val_vids, test_size=0.20, random_state=42, stratify=train_val_categories
        )
        
        print("\n--- Video splits created ---")
        print(f"Training videos ({len(train_vids)}):")
        for vid in sorted([v['xml_file'] for v in train_vids]):
            print(f"  - {vid}")
        print(f"Validation videos ({len(val_vids)}):")
        for vid in sorted([v['xml_file'] for v in val_vids]):
            print(f"  - {vid}")
        print(f"Testing videos ({len(test_vids)}):")
        for vid in sorted([v['xml_file'] for v in test_vids]):
            print(f"  - {vid}")
        print("----------------------------\n")
        
        # Concatenate frames for each split
        X_train = np.vstack([vid['X'] for vid in train_vids])
        y_train = np.concatenate([vid['y'] for vid in train_vids])
        
        X_val = np.vstack([vid['X'] for vid in val_vids])
        y_val = np.concatenate([vid['y'] for vid in val_vids])
        
        X_test = np.vstack([vid['X'] for vid in test_vids])
        y_test = np.concatenate([vid['y'] for vid in test_vids])
        
        print(f"Total training samples before downsampling: {X_train.shape[0]}")
        print(f"Total validation samples before downsampling: {X_val.shape[0]}")
        print(f"Total testing samples before downsampling: {X_test.shape[0]}")
        
        # Class Downsampling to prevent MemoryError and balance dataset
        print("\nDownsampling classes to prevent MemoryError...")
        X_train, y_train = downsample_classes(X_train, y_train, max_samples_per_class=5000, random_seed=42)
        X_val, y_val = downsample_classes(X_val, y_val, max_samples_per_class=1000, random_seed=42)
        X_test, y_test = downsample_classes(X_test, y_test, max_samples_per_class=1500, random_seed=42)
        
        print(f"Training set size:   {X_train.shape[0]}")
        print(f"Validation set size: {X_val.shape[0]}")
        print(f"Testing set size:    {X_test.shape[0]}")
        print(f"Feature vector dimensionality per window: {X_train.shape[1]}")
    
    # Class distribution in the downsampled training dataset
    print("\nClass distribution in the downsampled training dataset:")
    for cat_idx, cat_name in enumerate(behavior_names):
        count = np.sum(y_train == cat_idx)
        percentage = (count / len(y_train)) * 100 if len(y_train) > 0 else 0
        print(f"  - {cat_name} (Class {cat_idx}): {count} frames ({percentage:.2f}%)")
    
    # 1. Train SVM Classifier
    print("\n--- Training SVM Classifier (RBF Kernel) ---")
    svm_clf = SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True, random_state=42)
    svm_clf.fit(X_train, y_train)
    
    # Evaluate on Test Set
    svm_preds = svm_clf.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_preds)
    
    print(f"SVM Test Accuracy:     {svm_acc * 100:.2f}%")
    
    # Select Best Model
    best_model = svm_clf
    best_model_name = "SVM"
    y_pred = svm_preds
    best_acc = svm_acc
        
    print(f"\nSelected Model: {best_model_name}")
    
    # Compute overall metrics for Best Model
    macro_prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    weighted_prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    weighted_rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Class-wise metrics
    class_prec = precision_score(y_test, y_pred, average=None, labels=range(7), zero_division=0)
    class_rec = recall_score(y_test, y_pred, average=None, labels=range(7), zero_division=0)
    class_f1 = f1_score(y_test, y_pred, average=None, labels=range(7), zero_division=0)
    class_support = [np.sum(y_test == c) for c in range(7)]
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=range(7))
    
    # Overfitting Check
    train_acc_best = accuracy_score(y_train, best_model.predict(X_train))
    val_acc_best = accuracy_score(y_val, best_model.predict(X_val))
    test_acc_best = best_acc
    
    overfitting = (train_acc_best - val_acc_best) > 0.08
    
    overfitting_status = "YES" if overfitting else "NO"
    overfitting_explanation = ""
    overfitting_recs = []
    
    if overfitting:
        overfitting_explanation = (
            f"The training accuracy ({train_acc_best*100:.2f}%) is significantly higher than the validation accuracy "
            f"({val_acc_best*100:.2f}%), indicating that the model is memorizing noise in the training set rather than "
            f"learning generalizable patterns."
        )
        overfitting_recs = [
            "Collect more diverse video samples to expand the gesture library.",
            "Apply heavier L1 (Lasso) or L2 (Ridge) regularization to penalize complex models.",
            "Use Principal Component Analysis (PCA) to reduce feature dimension from 6400 to a smaller latent space (e.g., 256).",
            "Perform stricter temporal smoothing or downsample frames to filter out redundant transitions."
        ]
    else:
        overfitting_explanation = (
            f"The training accuracy ({train_acc_best*100:.2f}%) and validation accuracy ({val_acc_best*100:.2f}%) "
            f"are close, meaning the model is learning generalizable features."
        )
        overfitting_recs = [
            "Current model capacity is well-suited for the training set size.",
            "To improve performance, focus on extracting feature maps for the remaining 31 videos to increase training diversity."
        ]
        
    # Analyze best/worst and low precision/recall classes
    valid_classes = [c for c in range(7) if class_support[c] > 0]
    best_class_idx = max(valid_classes, key=lambda c: class_f1[c])
    worst_class_idx = min(valid_classes, key=lambda c: class_f1[c])
    
    low_recall_classes = [behavior_names[c] for c in valid_classes if class_rec[c] < 0.70]
    low_precision_classes = [behavior_names[c] for c in valid_classes if class_prec[c] < 0.70]
    
    # SVM does not have epoch-wise losses to plot, so we skip XGBoost training curves.
    
    # Plot Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=behavior_names, yticklabels=behavior_names)
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.title(f'Confusion Matrix ({best_model_name})')
    cm_img_path = os.path.join(base_dir, "confusion_matrix.png")
    plt.savefig(cm_img_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save results in structured report: autism_detection_report.md
    report_path = os.path.join(base_dir, "autism_detection_report.md")
    with open(report_path, 'w') as f:
        f.write("# Autism Behavior Detection System Performance Report\n\n")
        if train_all_mode:
            f.write("This report summarizes the performance evaluation of the autism gesture behavior classifier on the entire dataset (Train-All Mode).\n\n")
        else:
            f.write("This report summarizes the performance evaluation of the autism gesture behavior classifier on the unseen 30% test set.\n\n")
        
        f.write("## 1. Overall Performance Metrics\n\n")
        f.write(f"- **Best Model Selected**: {best_model_name}\n")
        f.write(f"- **Overall Test Accuracy**: {best_acc * 100:.2f}%\n")
        f.write(f"- **Macro Precision**: {macro_prec * 100:.2f}%\n")
        f.write(f"- **Macro Recall**: {macro_rec * 100:.2f}%\n")
        f.write(f"- **Macro F1 Score**: {macro_f1 * 100:.2f}%\n")
        f.write(f"- **Weighted Precision**: {weighted_prec * 100:.2f}%\n")
        f.write(f"- **Weighted Recall**: {weighted_rec * 100:.2f}%\n")
        f.write(f"- **Weighted F1 Score**: {weighted_f1 * 100:.2f}%\n\n")
        
        f.write("## 2. Behavior-wise Results\n\n")
        f.write("| Behavior Name | Precision (%) | Recall (%) | F1 Score (%) | Support |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        for i, name in enumerate(behavior_names):
            f.write(f"| {name} | {class_prec[i]*100:.2f}% | {class_rec[i]*100:.2f}% | {class_f1[i]*100:.2f}% | {class_support[i]} |\n")
        f.write("\n")
        
        f.write("## 3. Behavior Analysis\n\n")
        f.write(f"- **Best Classified Behavior**: {behavior_names[best_class_idx]} (F1: {class_f1[best_class_idx]*100:.2f}%)\n")
        f.write(f"- **Worst Classified Behavior**: {behavior_names[worst_class_idx]} (F1: {class_f1[worst_class_idx]*100:.2f}%)\n")
        
        low_rec_str = ", ".join(low_recall_classes) if low_recall_classes else "None"
        low_prec_str = ", ".join(low_precision_classes) if low_precision_classes else "None"
        f.write(f"- **Classes with Low Recall (<70%)**: {low_rec_str}\n")
        f.write(f"- **Classes with Low Precision (<70%)**: {low_prec_str}\n\n")
        
        f.write("### Gesture Reliability Breakdown:\n")
        reliable_thresh = 0.70
        for name in ['Spinning', 'Hand Flapping', 'Head Banging', 'Body Rocking', 'Toe Walking']:
            idx = behavior_names.index(name)
            if class_support[idx] == 0:
                f.write(f"- **{name}**: Untested (No support samples in test set).\n")
            elif class_f1[idx] >= reliable_thresh:
                f.write(f"- **{name}**: **Detected Reliably** (F1: {class_f1[idx]*100:.2f}%)\n")
            else:
                f.write(f"- **{name}**: **Unreliable Detection** (F1: {class_f1[idx]*100:.2f}% - check dataset quality or features)\n")
        f.write("\n")
        
        f.write("## 4. Overfitting Diagnosis\n\n")
        f.write(f"- **Training Accuracy**: {train_acc_best * 100:.2f}%\n")
        f.write(f"- **Validation Accuracy**: {val_acc_best * 100:.2f}%\n")
        f.write(f"- **Testing Accuracy**: {test_acc_best * 100:.2f}%\n")
        f.write(f"- **Overfitting Detected**: {overfitting_status}\n\n")
        f.write(f"**Explanation**:\n{overfitting_explanation}\n\n")
        
        f.write("**Recommendations**:\n")
        for rec in overfitting_recs:
            f.write(f"- {rec}\n")
        f.write("\n")
        
        f.write("## 5. Visualizations\n\n")
        f.write("Visualizations are saved as image files in the project folder:\n")
        f.write(f"- [Labeled Confusion Matrix](file:///{cm_img_path.replace('\\', '/')})\n")

    # Save SVM Model
    svm_path = os.path.join(base_dir, "best_svm_model.joblib")
    joblib.dump(svm_clf, svm_path)
    
    print("\n--- Training & Evaluation Completed Successfully! ---")
    print(f"Results report saved to: {report_path}")
    print(f"Saved SVM model to: {svm_path}")
    print(f"Confusion matrix saved to: {cm_img_path}\n")
    
    # PRINT SUMMARY DIRECTLY TO CONSOLE
    print("="*60)
    print("FINAL SUMMARY REPORT")
    print("="*60)
    print(f"Overall Test Accuracy: {best_acc * 100:.2f}%")
    print(f"Macro Precision:       {macro_prec * 100:.2f}%")
    print(f"Macro Recall:          {macro_rec * 100:.2f}%")
    print(f"Macro F1 Score:        {macro_f1 * 100:.2f}%")
    print("-"*60)
    print("Behavior-wise Results:")
    print(f"{'Behavior Name':25} | {'Precision':10} | {'Recall':10} | {'F1 Score':10}")
    print("-"*63)
    for i, name in enumerate(behavior_names):
        print(f"{name:25} | {class_prec[i]*100:8.2f}% | {class_rec[i]*100:8.2f}% | {class_f1[i]*100:8.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()
