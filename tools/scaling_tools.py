from langchain_core.tools import tool
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from pandas.api.types import is_numeric_dtype

from dataset_manager import require_dataframe, set_dataframe
from tool_helpers import find_column

@tool
def standard_scale(column_name:str):
    """
    Standard scales a numeric column.

    Use this tool when:
        A numeric feature needs to be standardized to zero mean and unit variance.

    Args:
        column_name: Name of the numeric column to scale.

    Returns:
        A success or error message.
    """
    df=require_dataframe()

    column=find_column(df,column_name)

    if column is None:
       return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
       return f"Column '{column}' is not numeric and cannot be standard scaled."

    scaler=StandardScaler()

    df[[column]]=scaler.fit_transform(df[[column]])

    set_dataframe(df)

    return f"Column '{column}' has been standard scaled successfully."

@tool
def minmax_scale(column_name: str):
    """
    Applies Min-Max scaling to a numeric column.

    Use this tool when:
        A numeric feature needs to be scaled to a fixed range (typically 0 to 1).

    Args:
        column_name: Name of the numeric column to scale.

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric and cannot be Min-Max scaled."

    scaler = MinMaxScaler()

    df[[column]] = scaler.fit_transform(df[[column]])

    set_dataframe(df)

    return f"Column '{column}' has been Min-Max scaled successfully."

@tool
def robust_scale(column_name: str):
    """
    Applies Robust scaling to a numeric column.

    Use this tool when:
     A numeric feature contains outliers and needs robust scaling..

    Args:
        column_name: Name of the numeric column to scale.

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric and cannot be robust scaled."

    scaler = RobustScaler()

    df[[column]] = scaler.fit_transform(df[[column]])

    set_dataframe(df)

    return f"Column '{column}' has been robust scaled successfully."

scaling_tools = [
    standard_scale,
    minmax_scale,
    robust_scale,
]