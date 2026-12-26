# House price prediction using XG Boost Regressor
![Project Workflow](project_workflow.png)
## 1. Problem Definition

The House Price Prediction task is a supervised continuous regression problem aimed at estimating the market sale price (price) of residential properties based on structural dimensions, build quality, temporal markers, geospatial location, and neighborhood benchmarks.

Manual property valuation in real estate is complex and susceptible to human bias, where incorrect pricing can lead to market stagnation or lost revenue. The objective is to construct an advanced, non-linear gradient-boosted regression pipeline using the XGBoost Regressor (XGBRegressor) that captures multi-variable interactions (e.g., location coordinates, spatial footprint, build grade) to deliver accurate, automated property valuations.

## 2. Concepts Used

- **Supervised Continuous Regression:** Modeling the mathematical mapping between structural, geospatial, and temporal feature space to a continuous pricing outcome (price).
- **Gradient Boosted Decision Trees (XGBoost):** An optimized ensemble technique that sequentially builds decision trees, where each subsequent tree minimizes the loss function using gradient descent.
- **Geospatial & Neighborhood Benchmarking:** Leveraging precise coordinate coordinates (lat, long) and 15-neighbor spatial benchmarks (sqft_living15, sqft_lot15) to capture localized land value trends.
- **Feature Engineering & Temporal Extraction:** Parsing timestamp strings (date) and constructing age/renovation features from historical markers (yr_built, yr_renovated).
- **Multicollinearity & Spatial Feature Handling:** Handling spatial density and collinear structural dimensions (sqft_living, sqft_above, sqft_basement) to optimize decision tree splits.
- **Model Evaluation & Residual Diagnostics:** Assessing regression error across evaluation metrics including Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Absolute Percentage Error (MAPE), and Coefficient of Determination (R²).

## 3. Tech Stack Used

- **Language:** Python
- **Data Manipulation & Analysis:** pandas, numpy
- **Data Visualization:** matplotlib, seaborn
- **Machine Learning Frameworks:** xgboost (XGBRegressor), scikit-learn (train_test_split, StandardScaler/RobustScaler, GridSearchCV/RandomizedSearchCV, R², MAE, MSE, RMSE)
- **Development Environment:** Jupyter Notebook / Google Colab

## 4. Implementation Workflow

- **Import Necessary Libraries:** Load modules for numerical processing (pandas, numpy), visualization (matplotlib, seaborn), gradient boosted regression (GradientBoostingRegressor), and evaluation metrics (scikit-learn).

- **Import the Dataset:** Read the housing dataset containing target price labels (price), spatial dimensions, quality ratings, temporal timestamps, and geospatial coordinates.

- **Exploratory Data Analysis (EDA):**
  - Inspect distributions of the target variable (price) and continuous spatial attributes (sqft_living, sqft_lot).
  - Analyze pricing relationships against quality grades (grade, condition), views (waterfront, view), and location factors (zipcode, lat, long).
  - Profile neighborhood baseline indicators (sqft_living15, sqft_lot15).

- **Data Preprocessing and Feature Engineering:**
  - Parse the date feature into actionable temporal components (e.g., sale year, sale month).
  - Feature engineer age metrics (e.g., property age based on yr_built) and binary/decay indicators for renovations (yr_renovated).
  - Encode categorical location variables like zipcode (e.g., via target encoding or one-hot encoding).
  - Perform train-test splitting and feature scaling.

- **Model Building & Training (XGBoost Regressor):**
  - Instantiate and train an initial baseline XGBRegressor on the training set.
  - Conduct hyperparameter optimization (GridSearchCV or RandomizedSearchCV) across tree parameters (n_estimators, max_depth, learning_rate, subsample, colsample_bytree, gamma, reg_alpha, reg_lambda).

- **Model Explainability:**
  - Extract feature importances to determine the key drivers of house pricing (e.g., sqft_living, grade, lat, long).

- **Inference Pipeline (Price Prediction for Sample Home):**
  - Construct a end-to-end inference function that takes raw input features for an unpriced sample property, applies all preprocessing transformations, and outputs the final estimated continuous market value.

## 5. Data Description

### Target Variable

- **price:** The sale price of the house (This is your continuous dependent variable, or , for regression).

### Core Property Dimensions

- **bedrooms:** Number of bedrooms.
- **bathrooms:** Number of bathrooms (fractional values like 2.25 or 2.5 signify powder rooms or half-baths without full showers).
- **floors:** Number of floors/levels in the house.

### Square Footage (Space Breakdown)

- **sqft_living:** Square footage of the interior living space.
- **sqft_lot:** Square footage of the total land lot.
- **sqft_above:** Square footage of the house space excluding the basement.
- **sqft_basement:** Square footage of the basement space alone.

### Quality & Aesthetics

- **waterfront:** A binary indicator (1 if the property has a waterfront view, 0 if not).
- **view:** An index from 0 to 4 rating how good the view from the property is.
- **condition:** An assessment rating from 1 to 5 capturing the overall physical state of the house.
- **grade:** An overall grade given to the construction unit based on the King County grading system (captures quality of materials and craftsmanship).

### Temporal/Historical Data

- **date:** The timestamp/date string when the home sale was executed.
- **yr_built:** The year the house was originally constructed.
- **yr_renovated:** The year of the house's last restoration (0 means it has never been renovated).

### Geospatial/Location Data

- **zipcode:** The postal code area where the house is situated.
- **lat:** Latitude coordinate.
- **long:** Longitude coordinate.

### Neighborhood Benchmarks

- **sqft_living15:** The average square footage of interior living space for the nearest 15 neighbors in the year 2015.
- **sqft_lot15:** The average square footage of the land lots for the nearest 15 neighbors in 2015.
