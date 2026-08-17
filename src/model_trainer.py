import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OrdinalEncoder,
    OneHotEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import RandomizedSearchCV

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)



def create_preprocessor():

    skew_col = ['Study_Hours']

    other_col = ['Age','Avg_Daily_Usage_Hours','Daily_Unlocks','Physical_Activity_Hours','Sleep_Hours_Per_Night']

    ordinal_col = ['Stress_Level']

    nominal_col = ['Gender','Academic_Level','Most_Used_Platform','Purpose_Of_Use','Grouped_Countries']

    skew_pipeline = Pipeline([("log", FunctionTransformer(np.log1p)),("scale", StandardScaler())])

    numerical_pipeline = Pipeline([("scale", StandardScaler())])

    ordinal_pipeline = Pipeline([("encoding",OrdinalEncoder(categories=[['Low', 'Medium', 'High', 'Very High']]))])

    nominal_pipeline = Pipeline([("encoding",OneHotEncoder(handle_unknown="ignore"))])

    preprocessor = ColumnTransformer([
        ("skew", skew_pipeline, skew_col),
        ("num", numerical_pipeline, other_col),
        ("ordinal", ordinal_pipeline, ordinal_col),
        ("nominal", nominal_pipeline, nominal_col)
    ])

    return preprocessor 

def train_linear_regression(X_train, y_train):

    pipeline = Pipeline([("preprocessor", create_preprocessor()),("model", LinearRegression())])

    pipeline.fit(X_train, y_train)

    return pipeline

def train_random_forest(X_train, y_train):

    pipeline = Pipeline([("preprocessor", create_preprocessor()),
                         ("model", RandomForestRegressor(random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    return pipeline



def train_tuned_random_forest(X_train, y_train):

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", RandomForestRegressor(random_state=42))
    ])

    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [5, 10, 15],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 5]
    }

    random_search = RandomizedSearchCV(

        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=15,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=-1

    )

    random_search.fit(X_train, y_train)

    print("Best Parameters:")
    print(random_search.best_params_)

    print("Best CV Score:")
    print(random_search.best_score_)

    return random_search.best_estimator_


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    }


def save_model(model, path):

    joblib.dump(model, path)

    print(f"Model saved : {path}")