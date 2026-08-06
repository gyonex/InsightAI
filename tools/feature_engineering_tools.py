from langchain_core.tools import tool
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.preprocessing import PolynomialFeatures

from dataset_manager import require_dataframe, set_dataframe
from tool_helpers import find_column

@tool
def extract_datetime_features(column_name:str,features:list[str] | None=None):
     """
    Extracts useful datetime features from a datetime column.

    Use this tool when:
        A datetime column can be expanded into useful features such as year,
        month, day, weekday, and quarter.

    Args:
        column_name: Name of the datetime column.

    Returns:
        A success or error message.
    """
     df=require_dataframe()

     column=find_column(df,column_name)

     if column is None:
          return f"Column '{column_name}' not found."

     try:
        df[column] = pd.to_datetime(df[column])

     except Exception:
        return f"Column '{column}' cannot be converted to datetime."

     if features is None:
        features = [
        "year",
        "month",
        "day",
        "weekday",
        "quarter",
        "is_weekend",
        "day_of_year",
        ]
     feature_extractors = {
    "year": lambda s: s.dt.year,
    "month": lambda s: s.dt.month,
    "day": lambda s: s.dt.day,
    "weekday": lambda s: s.dt.day_name(),
    "quarter": lambda s: s.dt.quarter,
    "is_weekend": lambda s: s.dt.weekday >= 5,
    "day_of_year": lambda s: s.dt.dayofyear,
    }
     for feature in features:
        if feature not in feature_extractors:
            return f"'{feature}' is not a supported datetime feature."  

        df[f"{column}_{feature.title()}"] = feature_extractors[feature](df[column])

     set_dataframe(df)

     return f"Datetime features extracted successfully from column '{column}'."


@tool
def bin_numeric_column(
    column_name: str,
    bins: int,
    labels: list[str] | None = None 
):
    """
    Bin a numeric column into categories.

    Use this tool when:
        A numeric column should be converted into bucketed categories.

    Args:
        column_name: Name of the numeric column.
        bins: Number of bins.
        labels: Optional labels for the resulting bins.

    Returns:
        A success or error message.
    """
    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column {column_name} not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column_name}' is not numeric."

    if bins< 2:
        return "Number of bins must be at least 2."

    if labels is not None and len(labels) != bins:
        return "Number of labels must match the number of bins."

    try:
        df[f"{column}_Bin"] = pd.cut(
            df[column],
              bins=bins,
             labels=labels,
             include_lowest=True
        )

        set_dataframe(df)

        return f"Numeric column '{column_name}' was binned into {bins} categories successfully."
    
    except Exception as e:
         return f"Error while binning column '{column}': {str(e)}"


@tool
def interaction_features(column1:str,column2:str):
    """
    Creates an interaction feature by multiplying two numeric columns.

    Use this tool when:
        Two numeric features may have a combined effect that is useful for
        machine learning.

    Args:
        column1: Name of the first numeric column.
        column2: Name of the second numeric column.

    Returns:
        A success or error message.
    """
    df=require_dataframe()


    col1 = find_column(df, column1)
    col2 = find_column(df, column2)

    if col1 is None:
        return f"Column '{column1}' not found."

    if col2 is None:
        return f"Column '{column2}' not found."

    if not is_numeric_dtype(df[col1]):
        return f"Column '{col1}' is not numeric."

    if not is_numeric_dtype(df[col2]):
        return f"Column '{col2}' is not numeric."

    try:
        new_column = f"{col1}_{col2}_Interaction"

        df[new_column] = df[col1] * df[col2]

        set_dataframe(df)

        return (
            f"Interaction feature '{new_column}' created successfully."
        )

    except Exception as e:
        return f"Error while creating interaction feature: {str(e)}"

@tool
def ratio_feature(column1: str, column2: str):
    """
    Creates a ratio feature by dividing one numeric column by another.

    Use this tool when:
        Two numeric columns can be combined into a meaningful ratio.

    Args:
        column1: Numerator column.
        column2: Denominator column.

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    col1 = find_column(df, column1)
    col2 = find_column(df, column2)

    if col1 is None:
        return f"Column '{column1}' not found."

    if col2 is None:
        return f"Column '{column2}' not found."

    if not is_numeric_dtype(df[col1]):
        return f"Column '{col1}' is not numeric."

    if not is_numeric_dtype(df[col2]):
        return f"Column '{col2}' is not numeric."

    if (df[col2] == 0).any():
        return f"Column '{col2}' contains zero values and cannot be used as a denominator."

    try:
        new_column = f"{col1}_{col2}_Ratio"

        df[new_column] = df[col1] / df[col2]

        set_dataframe(df)

        return f"Ratio feature '{new_column}' created successfully."

    except Exception as e:
        return f"Error while creating ratio feature: {str(e)}"

@tool
def difference_feature(column1: str, column2: str):
    """
    Creates a difference feature by subtracting one numeric column from another.

    Use this tool when:
        Two numeric columns can be combined into a meaningful difference.

    Args:
        column1: Minuend column.
        column2: Subtrahend column.

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    col1 = find_column(df, column1)
    col2 = find_column(df, column2)

    if col1 is None:
        return f"Column '{column1}' not found."

    if col2 is None:
        return f"Column '{column2}' not found."

    if not is_numeric_dtype(df[col1]):
        return f"Column '{col1}' is not numeric."

    if not is_numeric_dtype(df[col2]):
        return f"Column '{col2}' is not numeric."

    try:
        new_column = f"{col1}_{col2}_Difference"

        df[new_column] = df[col1] - df[col2]

        set_dataframe(df)

        return f"Difference feature '{new_column}' created successfully."

    except Exception as e:
        return f"Error while creating difference feature: {str(e)}"

@tool
def polynomial_features(columns:list[str], degree: int = 2,include_bias: bool=False):
    """
    Creates polynomial features for one or more numeric column.

    Use this tool when:
        A numeric feature has a nonlinear relationship and higher-order
        polynomial terms may improve machine learning performance.

    Args:
        columns: List of  numeric column.
        degree: Polynomial degree (must be at least 2).

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    if degree < 2:
        return "Polynomial degree must be at least 2."

    resolved_columns=[]

    for column_name in columns:
        column = find_column(df, column_name)

        if column is None:
            return f"Column '{column_name}' not found."


        if not is_numeric_dtype(df[column]):
            return f"Column '{column}' is not numeric."

        resolved_columns.append(column)

    

    try:
        poly = PolynomialFeatures(
            degree=degree,
            include_bias=include_bias
        )

        transformed = poly.fit_transform(df[resolved_columns])

        feature_names = poly.get_feature_names_out(resolved_columns)

        poly_df = pd.DataFrame(
            transformed,
            columns=feature_names,
            index=df.index
        )

        new_features=poly_df.drop(columns=resolved_columns)

        df = pd.concat([df, new_features], axis=1)

        set_dataframe(df)

        return (
            f"Polynomial features up to degree {degree} "
            f"created successfully for column:"
            f"{', '.join(resolved_columns)}."
        )

    except Exception as e:
        return f"Error while creating polynomial features: {str(e)}"

feature_engineering_tools = [
    extract_datetime_features,
    bin_numeric_column,
    interaction_features,
    ratio_feature,
    difference_feature,
    polynomial_features,
]