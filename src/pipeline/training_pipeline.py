import os
import sys

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
)

from sklearn.model_selection import train_test_split

from src.data_ingestion import load_raw_data, clean_data
from src.data_transformation import top_countries, group_countries

from src.model_trainer import train_linear_regression,train_random_forest,train_tuned_random_forest,evaluate_model,save_model



def run_pipeline():

    print("Step 1 : Loading Data")

    df = load_raw_data("data/raw/Student Social Media And Mental Health Impact.csv")

    df = clean_data(df)

    print("Step 2 : Feature Engineering")

    top_country_list = top_countries(df)
    df["Grouped_Countries"] = df["Country"].apply(lambda x: group_countries(x, top_country_list))

    print("Step 3 : Train Test Split")

    X = df.drop(columns=["Mental_Health_Score"])
    y = df["Mental_Health_Score"]

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.30,random_state=42)

    print("Step 4 : Model Training")

    linear_model = train_linear_regression(X_train,y_train)
    random_forest_model = train_random_forest(X_train,y_train)
    tuned_random_forest_model = train_tuned_random_forest(X_train,y_train)

    print("Step 5 : Model Evaluation")

    models = {
        "Linear Regression": linear_model,
        "Random Forest": random_forest_model,
        "Random Forest Tuned": tuned_random_forest_model

    }

    results = {}

    for name, model in models.items():

        metrics = evaluate_model(model,X_test,y_test)

        results[name] = metrics

        print(f"\n{name}")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.4f}")

    print("Step 6 : Saving Models")

    os.makedirs("Models", exist_ok=True)

    save_model(linear_model,f"Models/LinearRegression_RMSE_{results['Linear Regression']['RMSE']:.2f}.pkl")

    save_model(random_forest_model,f"Models/RandomForest_RMSE_{results['Random Forest']['RMSE']:.2f}.pkl" )

    save_model(tuned_random_forest_model,f"Models/RandomForestTuned_RMSE_{results['Random Forest Tuned']['RMSE']:.2f}.pkl")

    print("\nPipeline Completed Successfully.")

    return results


if __name__ == "__main__":
    run_pipeline()