# Task 4: Email Spam Detection

## Objective

Build a machine learning model that classifies messages as spam or non-spam using text data.

## Steps Performed

1. Loaded the `spam.csv` dataset.
2. Cleaned the dataset by keeping the label and message columns.
3. Converted labels into numeric targets:
   - `ham` as 0
   - `spam` as 1
4. Removed missing, empty, and duplicate messages.
5. Split the data into training and testing sets using stratified sampling.
6. Converted text messages into TF-IDF features.
7. Trained and compared:
   - Multinomial Naive Bayes
   - Logistic Regression
8. Evaluated each model using accuracy, precision, recall, F1 score, confusion matrix, and classification report.
9. Saved the best model as `best_spam_detector.joblib`.
10. Tested the model on example spam and ham messages.

## Tools Used

- Python
- Pandas
- scikit-learn
- joblib

## Outcome

The Logistic Regression model performed best in the verified run:

- Accuracy: 0.984
- Precision: 0.931
- Recall: 0.945
- F1 score: 0.938

The trained model was saved as `best_spam_detector.joblib`.

## How to Run

```bash
python Task4.py
```
