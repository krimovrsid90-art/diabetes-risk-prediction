# Diabetes Risk Prediction

Machine learning project that predicts whether a patient has diabetes from clinical and demographic variables.

## Goal
Compare interpretable and nonlinear models, handle class imbalance, and choose a decision threshold that misses as few diabetic patients as possible.

## Dataset
Pima Indians Diabetes Database (downloaded from Kaggle; [mirror link](https://huggingface.co/datasets/Genius-Society/Pima)):
768 patients, 8 features, target `Outcome` (1 = diabetes).

## Data issues found
- Class imbalance: about 65% no diabetes, 35% diabetes.
- Hidden missing values: impossible zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI.

## Methods
1. Replace impossible zeros with missing values, fill with the median, scale features (fitted on the training set only to avoid data leakage).
2. Stratified 80/20 train/test split.
3. Compare Logistic Regression, Random Forest and Gradient Boosting.
4. Handle imbalance with balanced class weights and show overfitting with an unlimited-depth Random Forest.
5. Evaluate with precision, recall, F1, ROC-AUC, confusion matrix and threshold analysis.

## Key results
- Final model: Logistic Regression with balanced class weights (ROC-AUC 0.813).
- Balancing raised its recall from 0.500 to 0.704.
- Lowering the threshold from 0.5 to 0.35 raises recall to 0.889 and cuts missed patients from 16 to 6.
- Glucose is the strongest risk factor, followed by BMI.
- Random Forest with unlimited depth overfits (train accuracy 1.000, test 0.773).

## Project structure
data/ notebooks/ src/ models/ figures/ tables/ requirements.txt

## How to run
pip install -r requirements.txt
python src/prediction.py

## Limitations
Small dataset (768 patients). This is a study project, not a tool for real diagnosis.

## Team
- Rashid
- Umud
- Sakhavat
