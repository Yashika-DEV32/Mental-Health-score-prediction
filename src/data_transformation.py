def top_countries(df, n=10):
    return df["Country"].value_counts().head(n).index.tolist()


def group_countries(country, top_country_list):
    if country in top_country_list:
        return country
    else:
        return "Other"