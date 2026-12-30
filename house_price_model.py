"""Task-01: Predict house prices with linear regression.

Features: living area (sq ft), bedrooms and bathrooms.
Dataset: Kaggle "House Prices - Advanced Regression Techniques".
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

FEATURES = ["GrLivArea", "BedroomAbvGr", "TotalBath"]
TARGET = "SalePrice"


def prepare_features(df):
    """Build the three model inputs from the raw Kaggle columns."""
    total_bath = (
        df["FullBath"].fillna(0)
        + 0.5 * df["HalfBath"].fillna(0)
        + df["BsmtFullBath"].fillna(0)
        + 0.5 * df["BsmtHalfBath"].fillna(0)
    )
    return df.assign(TotalBath=total_bath)[FEATURES]


def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    X = prepare_features(train)
    y = train[TARGET]

    # Hold out 20% of the data to check performance on unseen houses
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    print("Validation results")
    print(f"  MAE : {mean_absolute_error(y_val, predictions):,.0f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_val, predictions)):,.0f}")
    print(f"  R^2 : {r2_score(y_val, predictions):.3f}")

    cv_scores = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")
    print(f"  5-fold cross-validation R^2: {cv_scores.mean():.3f}")

    print("\nModel coefficients")
    print(f"  Intercept: {model.intercept_:,.2f}")
    for name, value in zip(FEATURES, model.coef_):
        print(f"  {name}: {value:,.2f}")

    # Plot actual against predicted prices
    plt.figure(figsize=(7, 6))
    plt.scatter(y_val, predictions, alpha=0.6)
    limits = [y_val.min(), y_val.max()]
    plt.plot(limits, limits, "r--", label="Perfect prediction")
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title("Actual vs Predicted House Prices")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)

    # Retrain on all training data, then predict the Kaggle test set
    model.fit(X, y)
    submission = pd.DataFrame(
        {"Id": test["Id"], TARGET: model.predict(prepare_features(test))}
    )
    submission.to_csv("submission.csv", index=False)
    print("\nSaved submission.csv and actual_vs_predicted.png")


if __name__ == "__main__":
    main()
