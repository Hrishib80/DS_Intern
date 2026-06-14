# Task 2: Unemployment Analysis in India

## Objective

Analyze unemployment data in India and understand patterns across time, states or regions, and COVID-era changes.

## Steps Performed

1. Loaded unemployment data from a CSV file, ZIP file, folder, or Kaggle download.
2. Cleaned column names so they are easier to process.
3. Identified important columns such as year, month, state or region, and unemployment rate.
4. Displayed dataset summary information, missing values, sample rows, and numeric statistics.
5. Calculated yearly average unemployment rates when year data is available.
6. Compared state or regional average unemployment rates.
7. Checked monthly or seasonal unemployment patterns when month data is available.
8. Created a line plot of yearly unemployment trends if Matplotlib is installed.

## Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Kaggle API

## Outcome

The script provides a structured unemployment analysis report from the available dataset. It identifies unemployment-rate trends, highlights states or regions with higher and lower average unemployment, and supports COVID-era unemployment comparison when the required years are present.

## How to Run

```bash
python Task2.py
```

To pass a specific dataset path:

```bash
python Task2.py --dataset Unemployment_Rate_upto_11_2020.csv
```
