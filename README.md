# Predicting 30-Day Heart Failure Readmissions using Machine Learning

**Author:** Gaurav Kumar  
**Program:** B.Tech in Computer Science and Engineering  
**Institution:** ACE College of Engineering and Management, Agra (Affiliated with Dr. A.P.J. Abdul Kalam Technical University, Lucknow)  

## 1. Introduction & Objective
As part of my AI/ML coursework, I implemented an end-to-end classification pipeline on a 35-feature medical dataset to predict 30-day heart failure readmissions. In medical applications, relying solely on accuracy is risky because missing high-risk patients can have severe consequences. Evaluating Recall, F1-Score, and Fit Diagnosis alongside accuracy and ROC-AUC is crucial to ensure clinical safety and model reliability.

## 2. Dataset
* **File:** `dataset_12000_records.csv`
* **Size:** 12,000 records, 35 features.
* **Details:** The dataset includes patient demographics, medical history (e.g., Hypertension, Diabetes, BMI), and clinical readings (e.g., Blood Glucose, BNP, Ejection Fraction). Data preprocessing included converting categorical variables and mapping binary text values to integers.

## 3. Preprocessing & Implementation Steps
* **Train-Test Split:** Divided the dataset into training and testing sets to evaluate unseen data performance accurately.
* **Feature Scaling:** Applied `StandardScaler` (`fit_transform` on `X_train` and `transform` on `X_test`) for distance-based models (Logistic Regression and KNN) to prevent data leakage.
* **Unscaled Data:** Kept data unscaled for the Decision Tree model since tree-based algorithms are invariant to feature scaling.

## 4. Model Comparison Table

| Model | Train Acc. | Test Acc. | Precision | Recall | F1-Score | ROC-AUC | Fit Diagnosis |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 89.45% | 89.25% | 0.863 | 0.780 | 0.819 | 0.9545 | Good Fit |
| **KNN** | 88.40% | 83.33% | 0.826 | 0.591 | 0.689 | 0.8806 | Good Fit |
| **Decision Tree** | 100.00% | 80.00% | 0.689 | 0.657 | 0.673 | 0.7611 | Overfitting |

## 5. Detailed Metrics & Fit Diagnosis Analysis
* **Logistic Regression (Good Fit):** Shows an exceptional balance between training (89.45%) and test accuracy (89.25%). With a strong Recall of 0.780 and an F1-Score of 0.819, it successfully captures a high percentage of actual readmission cases while maintaining top-tier probability ranking via an 0.9545 ROC-AUC.
* **KNN (Good Fit):** Maintains a stable training (88.40%) and test accuracy (83.33%), representing a healthy Good Fit. However, its lower Recall (0.591) and F1-Score (0.689) indicate it misses a significant number of high-risk patients compared to Logistic Regression.
* **Decision Tree (Overfitting):** A textbook case of Overfitting. It memorized the training data entirely to reach 100.00% training accuracy, but its performance drops on unseen test data (80.00%), resulting in a lower Recall (0.657), F1-Score (0.673), and ROC-AUC (0.7611).

## 6. Final Conclusion & Verdict
Through this project, I observed that a model achieving 100% training accuracy (like the Decision Tree) is often unreliable due to overfitting. For this heart failure readmission problem, **Logistic Regression is the most effective model**. It delivers a robust Good Fit, high test accuracy (89.25%), superior clinical recall, a strong F1-score, and transparent coefficients that help explain the core risk factors behind patient readmissions.
