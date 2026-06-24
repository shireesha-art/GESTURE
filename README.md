# Autism Behavior Detection System

This repository contains the source code for an automated **Autism Behavior Detection System**. The system processes video files, extracts spatial/temporal feature maps, and classifies gesture behaviors (such as Hand Flapping, Spinning, and Head Banging) using a Support Vector Machine (SVM) classifier.

## 📊 Performance Summary

The system has been trained and evaluated with the following results:
* **Best Model**: SVM (Support Vector Machine)
* **Overall Test Accuracy**: **94.36%**
* **Macro F1 Score**: **94.36%**

### Behavior-wise Reliability:
* **Head Banging**: **Detected Reliably** (F1-score: **97.47%**)
* **Spinning**: **Detected Reliably** (F1-score: **96.76%**)
* **Hand Flapping**: **Detected Reliably** (F1-score: **91.77%**)

---

## ⚠️ Dataset & Large Files Note (Ignored)

Due to GitHub's file size limits (100 MB max) and to keep the repository lightweight, all large datasets, media files, and binary models are **excluded from this repository** via the `.gitignore` file. 

The excluded directories and files are:
* `videos/`: Original MP4 video samples used for behavior analysis.
* `train/` & `test_frames/`: Extracted individual image frames from videos.
* `static/frames/`: Temporary cached static image frames.
* `features/`: Extracted high-dimensional feature arrays saved as `.npy` files.
* `best_svm_model.joblib`: The trained SVM model binary (~530 MB).

---

## 📁 Key Source Files

* **`process_video_pipeline.py`**: The main entry point/pipeline that orchestrates frame extraction, feature computation, and model inference.
* **`train_model.py`**: Script used to train the SVM classifier on the extracted features.
* **`analyze_video.py`**: Core logic for analyzing video sequences and identifying gestures.
* **`predict_percentages.py`**: Calculates the occurrence percentages of different autism-related behaviors in a video.
* **`evaluate_all_test_videos.py`**: Evaluates model performance on the test set.
* **`confusion_matrix.png`**: Visual representation of the classification performance.

---

## 🚀 How to Run (Local Setup)

1. **Clone the repository**:
   ```bash
   git clone <YOUR_GITHUB_REPOSITORY_URL>
   cd GESTURE
   ```

2. **Recreate empty folders**:
   To run the pipeline locally, you will need to create the folders for datasets and models that were gitignored:
   ```bash
   mkdir videos features train test_frames static
   ```

3. **Install dependencies**:
   ```bash
   pip install numpy opencv-python scikit-learn joblib
   ```

4. **Inference / Prediction**:
   Place a video inside the `videos/` folder and run the prediction pipeline:
   ```bash
   python predict_percentages.py --video videos/your_video.mp4
   ```
