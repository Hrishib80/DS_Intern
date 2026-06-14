# Task 1: Iris Flower Classification

## Objective

Build a machine learning model that classifies iris flowers into one of three species: setosa, versicolor, or virginica. The prediction is based on sepal length, sepal width, petal length, and petal width.

## Steps Performed

1. Loaded the Iris dataset from `sklearn.datasets`.
2. Split the data into training and testing sets using stratified sampling.
3. Trained multiple classification models:
   - Logistic Regression
   - K-Nearest Neighbors
   - Support Vector Machine
   - Decision Tree
   - Random Forest
   - Gaussian Naive Bayes
4. Evaluated each model using accuracy, precision, recall, F1 score, classification report, and confusion matrix.
5. Printed a final summary table comparing all models.

## Tools Used

- Python
- NumPy
- scikit-learn

## Outcome

The Support Vector Machine model performed best in the current run with:

- Accuracy: 0.9474
- Precision: 0.9487
- Recall: 0.9487
- F1 score: 0.9487

The project demonstrates how different classification algorithms can be compared on the same dataset.

## How to Run

```bash
python Task1.py
```
