import os
import sys
import joblib
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


class PredictionPipeline:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)

    def predict(self, input_data):
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])

        prediction = self.model.predict(input_data)

        return float(prediction[0])


def load_model(model_path):
    return joblib.load(model_path)


if __name__ == "__main__":

    model_path = "Models/Mental_Health_Model.pkl"   

    predictor = PredictionPipeline(model_path)

    sample_data = {

        "Study_Hours": 5,
        "Age": 21,
        "Avg_Daily_Usage_Hours": 4.5,
        "Daily_Unlocks": 65,
        "Physical_Activity_Hours": 1.5,
        "Sleep_Hours_Per_Night": 7,
        "Stress_Level": "Medium",
        "Gender": "Female",
        "Academic_Level": "Undergraduate",
        "Most_Used_Platform": "Instagram",
        "Purpose_Of_Use": "Entertainment",
        "Grouped_Countries": "India"

    }

    prediction = predictor.predict(sample_data)

    print(f"Predicted Mental Health Score: {prediction:.2f}")