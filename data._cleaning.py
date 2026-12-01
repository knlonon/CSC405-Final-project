import pandas as pd


def load_data(filepath):
    """
    Load dataset from CSV.
    """
    df = pd.read_csv(filepath)
    return df


def remove_duplicates(df):
    """
    Remove duplicate records.
    """
    print(f"Duplicates before removal: {df.duplicated().sum()}")
    df = df.drop_duplicates()
    print(f"Dataset shape after removing duplicates: {df.shape}")
    return df


def handle_missing_values(df):
    """
    Fill missing values with mode.
    """
    missing = df.isnull().sum()

    print("Missing Values:")
    print(missing)

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)

    return df


def remove_outliers(df):
    """
    Remove rent outliers using IQR.
    """
    q1 = df["Rent"].quantile(0.25)
    q3 = df["Rent"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    cleaned_df = df[
        (df["Rent"] >= lower) &
        (df["Rent"] <= upper)
    ]

    print(f"Original Shape: {df.shape}")
    print(f"After Outlier Removal: {cleaned_df.shape}")

    return cleaned_df


if __name__ == "__main__":

    DATA_PATH = "../data/House_Rent_Dataset.csv"

    df = load_data(DATA_PATH)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = remove_outliers(df)

    df.to_csv(
        "../data/cleaned_house_rent.csv",
        index=False
    )

    print("Cleaned dataset saved.")