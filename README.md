# Task-01: House Price Prediction with Linear Regression

Predicts house prices from square footage, number of bedrooms and number of bathrooms.

## Dataset
[House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)

Download `train.csv` and `test.csv` from Kaggle and place them in the project folder.

## Features
| Feature | Meaning |
|---|---|
| `GrLivArea` | Above-ground living area (sq ft) |
| `BedroomAbvGr` | Bedrooms above ground |
| `TotalBath` | Full baths + 0.5 x half baths, including basement |

Target: `SalePrice`

## How to run
```bash
pip install -r requirements.txt
python house_price_model.py
```

## Method
1. Load the data and combine the bathroom columns.
2. Split the training data 80/20.
3. Fit a linear regression model.
4. Evaluate with MAE, RMSE, R^2 and 5-fold cross-validation.
5. Retrain on all training data and predict the test set.

## Output
- Metrics and coefficients printed in the terminal
- `actual_vs_predicted.png`
- `submission.csv`

## Limitations
Only three inputs are used, so location, house quality and age are ignored.

## Results
| Metric (20% validation split) | Value |
|---|---|
| MAE | 34,396 |
| RMSE | 51,223 |
| R^2 | 0.658 |
| R^2 (5-fold cross-validation) | 0.606 |

Coefficients: each extra square foot adds about 94.66 to the price and each extra bathroom about 30,178. Each extra bedroom lowers it by about 23,244 when area and bathrooms stay the same, likely because the same space is split into smaller rooms.

![Actual vs predicted prices](actual_vs_predicted(3).png)
