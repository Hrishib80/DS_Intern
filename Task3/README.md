# Task 3: Car Price Prediction

## Objective

Build a machine learning model that predicts car prices based on car specifications such as brand, engine details, fuel type, horsepower, mileage, body type, and other vehicle features.

## Steps Performed

1. Loaded the `CarPrice.csv` dataset from the project link, with fallback support for the local `car data.csv`.
2. Cleaned the dataset by removing unnecessary ID columns and extracting the car brand from `CarName`.
3. Split the data into input features and the target price column.
4. Detected numeric and categorical features automatically.
5. Applied preprocessing:
   - Standard scaling for numeric columns
   - One-hot encoding for categorical columns
6. Trained and compared:
   - Linear Regression
   - Random Forest Regressor
7. Evaluated each model using RMSE, MAE, and R2 score.
8. Saved the best model as `best_car_price_model.joblib`.
9. Printed sample predicted prices.

## Tools Used

- Python
- Pandas
- NumPy
- scikit-learn
- joblib

## Outcome

The Random Forest model performed best in the verified run:

- RMSE: 1833.45
- MAE: 1254.44
- R2 score: 0.957

The trained model was saved as `best_car_price_model.joblib`.

## How to Run

```bash
python Task3.py
```
