import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
try:
    df1= pd.read_csv('/content/drive/MyDrive/retail_store_inventory.csv')
except FileNotFoundError as e:
    print(f"Error: {e}. Please check the file paths and ensure the files exist in your Google Drive.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
from ydata_profiling import ProfileReport
profile = ProfileReport(df1, title="Profiling Report")
profile.to_file(output_file = 'output1.html')
dfnew=df1
Lbl = LabelEncoder()
columns_to_encode = ["Seasonality", "Weather Condition", "Region", "Category"]
dfnew[columns_to_encode] = dfnew[columns_to_encode].apply(Lbl.fit_transform)
dfnew
dfnew = dfnew.drop(["Date", "Store ID", "Product ID"], axis=1)
X=dfnew.drop("Demand Forecast",axis=1)
y=dfnew["Demand Forecast"]


X_selected=dfnew[["Units Sold","Inventory Level","Units Ordered"]]

scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
X_selected = scaler.fit_transform(X_selected)
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.10, random_state=44, shuffle =True)
reg_moduel=RandomForestRegressor(n_estimators=50,random_state=44)
reg_moduel.fit(X_train,y_train)
print("train score ", reg_moduel.score(X_train,y_train))
print("test score ", reg_moduel.score(X_test,y_test))


try:
    df2= pd.read_csv('/content/drive/MyDrive/Walmart.csv')
except FileNotFoundError as e:
    print(f"Error: {e}. Please check the file paths and ensure the files exist in your Google Drive.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
from ydata_profiling import ProfileReport
profile = ProfileReport(df2, title="Profiling Report")
profile.to_file(output_file = 'output2.html')
data_copy = df2.copy()
data_copy.drop(['date', 'year', 'quarter', 'month', 'day_of_week'], axis = 1, inplace = True)
data_copy['store'] = data_copy['store'].astype('object')
data_copy['is_holiday'] = data_copy['is_holiday'].astype('object')
data_copy['week'] = data_copy['week'].astype('object')
 data = df2.copy()

def get_season(quarter):

    '''this function is to get season according to quarter column'''

    if quarter == 1:
        return 'Winter'
    elif quarter == 2:
        return 'Spring'
    elif quarter == 3:
        return 'Summer'
    else:
        return 'Autumn'


  # correct data format of the 'date' column
data['Date'] = pd.to_datetime(data['Date'], format = "%d-%m-%Y")

# Create a new column "year" containing the year
data['year'] = data['Date'].dt.year

# Create a new column "quarter" containing the season number
data['quarter'] = data['Date'].dt.quarter

# Create a new column "season" containing the season
data['season'] = data['quarter'].apply(get_season)

# Create a new column "month" containing the month number
data['month'] = data['Date'].dt.month

# Create a new column "month_name" containing the month names
data['month_name'] = data['Date'].dt.month_name()

# Create a new column "week" containing the week number
data['week'] = data['Date'].dt.isocalendar().week

# Create a new column "day_of_week" containing the day names
data['day_of_week'] = data['Date'].dt.day_name()

data['week'] = data['week'].astype('int32')
data.columns  = data.columns.str.lower()
data.rename({'holiday_flag': 'is_holiday'}, axis = 1, inplace = True)
data.columns
data_copy = data.copy()
data_copy.drop(['date', 'year', 'quarter', 'month', 'day_of_week'], axis = 1, inplace = True)
data_copy['store'] = data_copy['store'].astype('object')
data_copy['is_holiday'] = data_copy['is_holiday'].astype('object')
data_copy['week'] = data_copy['week'].astype('object')
cols = ['fuel_price', 'temperature', 'cpi', 'unemployment']
plt.figure(figsize=(20,18))
for i,col in enumerate(cols):
    print(i, col)
    plt.subplot(3,2,i+1)
    sns.boxplot(data_copy, x = col, color = 'red')
plt.show()

print('Number of data rows: ', data_copy.shape[0])
# Remove outliers from the temperature column
data_copy.drop(data_copy[data_copy['temperature'] < 7].index, axis = 0, inplace = True)
# Remove outliers from the unemployment column
data_copy.drop(data_copy[data_copy['unemployment'] < 4.4].index, axis = 0, inplace = True)
data_copy.drop(data_copy[data_copy['unemployment'] > 11].index, axis = 0, inplace = True)
cols = ['temperature', 'fuel_price', 'cpi', 'unemployment']
plt.figure(figsize=(20,18))
for i, col in enumerate(cols):
    print(i, col)
    plt.subplot(3,2,i+1)
    sns.boxplot(data_copy, x = col, color = 'g')
plt.show()

print('Number of data rows: ', data_copy.shape[0])
from sklearn.compose import ColumnTransformer
from category_encoders import BinaryEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


X = data_copy.drop('weekly_sales', axis = 1)
y = data_copy['weekly_sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
# Splitting the data into Numerical Features and Categorical Features
num_features = data_copy.select_dtypes('number').columns.to_list()
num_features.remove('weekly_sales')

cat_features = data_copy.select_dtypes('object').columns.to_list()

print(f'Numerical Features : {num_features}')
print(f'Categorical Features: {cat_features}')

# data transformation pipeline
preprocessor = ColumnTransformer([
                                  ('num_features', StandardScaler(), num_features),
                                  ('cat_features', BinaryEncoder(), cat_features),
                                ])

# Fitting the training data
preprocessor.fit(X_train)


# Transform the training data
X_train_transformed = preprocessor.transform(X_train)

# Transform the testing data
X_test_transformed = preprocessor.transform(X_test)
def hyperparameter_tunning(estimator, X_train, y_train, param_grid, score = 'r2', n = 5):

    '''This function is used to find the best set of hyperparameters for the model to optimize its performance'''


    # Perform grid search
    grid_search = GridSearchCV(estimator = estimator,
                               param_grid = param_grid,
                               scoring = score,
                               cv = n)

    # Fit the data
    grid_search.fit(X_train,y_train)

    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    # Print the best parameters and score
    print(f'Best parameters: {best_params} \n')
    print(f'Best score: {best_score}')
 # best estimator
    best_estimator = grid_search.best_estimator_

    return best_estimator
    from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Polynomial Regression Model
LR_pipe = Pipeline([('poly_feat', PolynomialFeatures()),
                    ('lin_reg', LinearRegression())])

# Define the parameter grid to search
param_grid = {'poly_feat__degree': [2, 3, 4]}

best_estimator = hyperparameter_tunning(LR_pipe, X_train_transformed, y_train, param_grid, score = 'r2', n = 5)
poly_reg = best_estimator
poly_reg.fit(X_train_transformed, y_train)
y_pred = poly_reg.predict(X_test_transformed)
from sklearn.metrics import mean_squared_error, r2_score

def model_evaluation(estimator, Training_Testing, X, y):

    ''' This function is used to evaluate the model through RMSE and R2'''

    # Y predict of X train or X test
    predict_data = estimator.predict(X)

    print(f'{Training_Testing} Accuracy: \n')
    print(f'-> Root Mean Squared Error: {round(np.sqrt(mean_squared_error(y, predict_data)), 2)}')
    print(f'-> R-Squere score Training: {round(r2_score(y, predict_data) * 100, 2)} % \n')
model_evaluation(poly_reg, 'Training', X_train_transformed, y_train)
