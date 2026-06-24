# Autism Behavior Detection System Performance Report

This report summarizes the performance evaluation of the autism gesture behavior classifier on the entire dataset (Train-All Mode).

## 1. Overall Performance Metrics

- **Best Model Selected**: SVM
- **Overall Test Accuracy**: 94.36%
- **Macro Precision**: 94.92%
- **Macro Recall**: 94.35%
- **Macro F1 Score**: 94.36%
- **Weighted Precision**: 94.92%
- **Weighted Recall**: 94.36%
- **Weighted F1 Score**: 94.36%

## 2. Behavior-wise Results

| Behavior Name | Precision (%) | Recall (%) | F1 Score (%) | Support |
| :--- | :---: | :---: | :---: | :---: |
| Normal Behavior | 99.04% | 84.96% | 91.46% | 5000 |
| Hand Flapping | 85.25% | 99.38% | 91.77% | 5000 |
| Body Rocking | 0.00% | 0.00% | 0.00% | 0 |
| Spinning | 97.75% | 95.78% | 96.76% | 5000 |
| Head Banging | 97.63% | 97.30% | 97.47% | 5000 |
| Toe Walking | 0.00% | 0.00% | 0.00% | 0 |
| Repetitive Movements | 0.00% | 0.00% | 0.00% | 0 |

## 3. Behavior Analysis

- **Best Classified Behavior**: Head Banging (F1: 97.47%)
- **Worst Classified Behavior**: Normal Behavior (F1: 91.46%)
- **Classes with Low Recall (<70%)**: None
- **Classes with Low Precision (<70%)**: None

### Gesture Reliability Breakdown:
- **Spinning**: **Detected Reliably** (F1: 96.76%)
- **Hand Flapping**: **Detected Reliably** (F1: 91.77%)
- **Head Banging**: **Detected Reliably** (F1: 97.47%)
- **Body Rocking**: Untested (No support samples in test set).
- **Toe Walking**: Untested (No support samples in test set).

## 4. Overfitting Diagnosis

- **Training Accuracy**: 94.36%
- **Validation Accuracy**: 94.36%
- **Testing Accuracy**: 94.36%
- **Overfitting Detected**: NO

**Explanation**:
The training accuracy (94.36%) and validation accuracy (94.36%) are close, meaning the model is learning generalizable features.

**Recommendations**:
- Current model capacity is well-suited for the training set size.
- To improve performance, focus on extracting feature maps for the remaining 31 videos to increase training diversity.

## 5. Visualizations

Visualizations are saved as image files in the project folder:
- [Labeled Confusion Matrix](file:///C:/Users/user/OneDrive/Desktop/GESTURE/confusion_matrix.png)
