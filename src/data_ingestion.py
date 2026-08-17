import pandas as pd
def load_raw_data(path="C:/Users/yashika/OneDrive/Desktop/Mental Health Score Sreamlit/data/raw/Student Social Media And Mental Health Impact.csv"):
    df=pd.read_csv(path)
    return df


def clean_data(df):
    df=df.drop_duplicates()
    df=df.dropna()
    return df