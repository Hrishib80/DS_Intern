# Task 5: Sales Prediction

## Objective

Build a machine learning model that predicts product sales based on advertising budgets for TV, radio, and newspaper campaigns.

## Steps Performed

1. Loaded the `Advertising.csv` dataset.
2. Removed the extra unnamed index column.
3. Checked required columns: `TV`, `Radio`, `Newspaper`, and `Sales`.
4. Converted all required columns to numeric values.
5. Displayed dataset summary, missing values, descriptive statistics, and correlation with sales.
6. Split the data into training and testing sets.
7. Trained and compared:
   - Linear Regression
   - Ridge Regression
   - Polynomial Regression
   - Random Forest Regressor
8. Evaluated each model using RMSE, MAE, and R2 score.
9. Saved the best model as `best_sales_prediction_model.joblib`.
10. Printed sample predictions and custom advertising-budget predictions.

## Tools Used

- Python
- Pandas
- NumPy
- scikit-learn
- joblib

## Outcome

The Polynomial Regression model performed best in the verified run:

- RMSE: 0.643
- MAE: 0.526
- R2 score: 0.987

The trained model was saved as `best_sales_prediction_model.joblib`.

## How to Run

```bash
python Task5.py
```
