# Elevate Labs AI & ML Internship – Task 4

## Classification with Logistic Regression

### Objective
Build a binary classification model using Logistic Regression.

### Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

### Dataset
Breast Cancer Wisconsin Dataset from Scikit-learn.

- Total samples: 569
- Training samples: 455
- Testing samples: 114
- Input features: 30
- Classes: Malignant and Benign

### Implementation
1. Loaded and explored the dataset.
2. Checked missing values.
3. Split data into training and testing sets.
4. Standardized features using StandardScaler.
5. Trained a Logistic Regression classifier.
6. Tuned the classification threshold using validation data.
7. Evaluated using confusion matrix, precision, recall, F1-score and ROC-AUC.
8. Visualized the ROC curve and sigmoid function.

### Model Results
- Test ROC-AUC: 0.9954
- Selected threshold: 0.3938

### Visualizations
- Confusion Matrices
- ROC Curve
- Sigmoid Function
- Threshold Comparison

### Output Files
- model_metrics.csv
- predictions.csv
- feature_coefficients.csv
- confusion_matrices.png
- roc_curve.png
- sigmoid_function.png
- threshold_comparison.png

### How to Run

```bash
pip install -r requirements.txt
python main.py
```

### Learning Outcomes
- Binary classification
- Logistic Regression
- Feature standardization
- Sigmoid function
- Confusion matrix
- Precision and recall
- ROC-AUC
- Threshold tuning

**Internship:** Elevate Labs AI & ML Internship  
**Task:** 4 – Logistic Regression