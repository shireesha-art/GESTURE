# Consolidated Test Videos Performance Evaluation Report

This report evaluates the SVM model on all testing videos pooled together. It shows results for both the **Raw Test Set** (every frame evaluated) and the **Downsampled Test Set** (classes limited to a maximum of 1500 frames, matching training settings).

## 1. Evaluation Methodology

Rather than computing evaluation metrics (Accuracy, Precision, Recall, F1) individually for each video and averaging them (which is biased by video length and introduces high variance), this evaluation compiles all frames across all test videos together and calculates the performance metrics globally.

- **Total Test Videos**: 17
- **Test Videos List**:
  - `v_ArmFlapping_05.xml`
  - `v_ArmFlapping_09.xml`
  - `v_ArmFlapping_10.xml`
  - `v_ArmFlapping_14.xml`
  - `v_ArmFlapping_16.xml`
  - `v_ArmFlapping_19.xml`
  - `v_HeadBanging_01.xml`
  - `v_HeadBanging_02.xml`
  - `v_HeadBanging_07.xml`
  - `v_HeadBanging_15.xml`
  - `v_HeadBanging_17.xml`
  - `v_HeadBanging_18.xml`
  - `v_Spinning_02.xml`
  - `v_Spinning_07.xml`
  - `v_Spinning_09.xml`
  - `v_Spinning_11.xml`
  - `v_Spinning_25.xml`

## 2. Overall Performance Comparison

| Metric | Raw Test Set (All Frames) | Downsampled Test Set (Max 1500/Class) |
| :--- | :---: | :---: |
| **Total Test Frames** | 38709 | 6000 |
| **Overall Accuracy** | 83.07% | 92.50% |
| **Macro Precision** | 76.19% | 92.87% |
| **Macro Recall** | 92.24% | 92.50% |
| **Macro F1-Score** | 81.12% | 92.36% |
| **Weighted Precision** | 90.15% | 92.87% |
| **Weighted Recall** | 83.07% | 92.50% |
| **Weighted F1-Score** | 84.40% | 92.36% |

## 3. Behavior-wise Metrics (Raw Test Set)

| Behavior Category | Precision (%) | Recall (%) | F1-Score (%) | Support (Frames) |
| :--- | :---: | :---: | :---: | :---: |
| Normal Behavior | 99.37% | 76.72% | 86.59% | 27252 |
| Hand Flapping | 48.13% | 99.76% | 64.93% | 4493 |
| Body Rocking | 0.00% | 0.00% | 0.00% | 0 |
| Spinning | 72.95% | 94.24% | 82.24% | 1909 |
| Head Banging | 84.30% | 98.24% | 90.74% | 5055 |
| Toe Walking | 0.00% | 0.00% | 0.00% | 0 |
| Repetitive Movements | 0.00% | 0.00% | 0.00% | 0 |

## 4. Behavior-wise Metrics (Downsampled Test Set)

| Behavior Category | Precision (%) | Recall (%) | F1-Score (%) | Support (Frames) |
| :--- | :---: | :---: | :---: | :---: |
| Normal Behavior | 92.47% | 77.73% | 84.46% | 1500 |
| Hand Flapping | 84.78% | 99.87% | 91.70% | 1500 |
| Body Rocking | 0.00% | 0.00% | 0.00% | 0 |
| Spinning | 97.72% | 94.13% | 95.89% | 1500 |
| Head Banging | 96.53% | 98.27% | 97.39% | 1500 |
| Toe Walking | 0.00% | 0.00% | 0.00% | 0 |
| Repetitive Movements | 0.00% | 0.00% | 0.00% | 0 |
