import pandas as pd
df= None

def load_dataset(file):
    global df
    df=pd.read_csv(file)

def get_dataframe():
    return df

def set_dataframe(new_df):
    global df
    df=new_df

def require_dataframe():
    df=get_dataframe()

    if df is None:
        raise ValueError('No Dataset has been loaded')

    return df


def save_dataset(filename: str):
    """
    Save the current cleaned dataset to a CSV file.

    Args:
        filename (str): Name of the output CSV file.

    Returns:
        dict: Success or error message.
    """
    df = require_dataframe()
    try:
        if not filename.endswith(".csv"):
            filename += ".csv"

        df.to_csv(filename, index=False)

        return {
            "message": f"Dataset successfully saved as '{filename}'."
        }

    except Exception as e:
        return {
            "error": str(e)
        }
