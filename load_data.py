import os
import pandas as pd


DATA_PATH = r"C:\Users\ASUS\PycharmProjects\MLPRO2\placement_predict_50k Dataset (3)(in).csv"


def load_dataset(path=DATA_PATH):
    """
    Load the placement dataset.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    return df


def get_data_summary(df):
    """
    Return dataset summary.
    """

    summary = {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "missing_counts": {col: int(df[col].isnull().sum()) for col in df.columns},
        "preview": df.head(10).to_dict("records")
    }

    return summary


if __name__ == "__main__":

    df = load_dataset()

    summary = get_data_summary(df)

    print(summary)