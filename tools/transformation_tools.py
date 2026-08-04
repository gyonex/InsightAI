from langchain_core.tools import tool
from sklearn.preprocessing import PowerTransformer
from pandas.api.types import is_numeric_dtype

from dataset_manager import require_dataframe, set_dataframe
from tool_helpers import find_column

@tool
def boxcox_transform(column_name: str):
    """
    Applies Box-Cox transformation to a numeric column.

    Use this tool when:
        A numeric feature contains only positive values and needs to be transformed
        to approximate a normal distribution.

    Args:
        column_name: Name of the numeric column.

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric and cannot be Box-Cox transformed."

    if (df[column] <= 0).any():
        return f"Column '{column}' contains zero or negative values and cannot be Box-Cox transformed."

    try:
        transformer = PowerTransformer(method="box-cox")

        df[[column]] = transformer.fit_transform(df[[column]])

        set_dataframe(df)

        return f"Column '{column}' has been box-cox transformed successfully."
    
    except Exception as e:
        return f"Error while applying box-cox transformation: {str(e)}"

@tool
def yeojohnson_transform(column_name: str):
    """
    Applies Yeo-Johnson transformation to a numeric column.

    Use this tool when:
        A numeric feature contains positive, zero, or negative values and needs
        to be transformed to approximate a normal distribution.

    Args:
        column_name: Name of the numeric column.

    Returns:
        A success or error message.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric and cannot be Yeo-Johnson transformed."

    try:
        transformer = PowerTransformer(method="yeo-johnson")

        df[[column]] = transformer.fit_transform(df[[column]])

        set_dataframe(df)

        return f"Column '{column}' has been Yeo-Johnson transformed successfully."
    
    except Exception as e:
         return f"Error while applying Yeo-Johnson transformation: {str(e)}"


transformation_tools = [
    boxcox_transform,
    yeojohnson_transform,
]