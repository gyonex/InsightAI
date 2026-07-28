from dataset_manager import require_dataframe
from langchain_core.tools import tool
from pandas.api.types import is_numeric_dtype
from tool_helpers import find_column

@tool
def column_statistics(column_name:str):
    '''
    Use this tool to retrieve statistical information
    such as highest, lowest, count, and average
    for any numeric column in the currently loaded dataset.
    '''
    df=require_dataframe()

    user_input = column_name

    column_name = find_column(df, column_name)

    if column_name is None:
        return {
        "error": f"Column '{user_input}' does not exist."
    }

    if not is_numeric_dtype(df[column_name]):
        return {
        "error": f"{column_name} is not a numeric column."
    }

    return {
        "Highest": float(df[column_name].max()),
        "Lowest": float(df[column_name].min()),
        "Count": int(df[column_name].count()),
        "Average": float(df[column_name].mean())
    }

@tool
def dataset_summary():
    '''
    Return a high-level summary of the currently loaded dataset.

This includes:
- Total number of rows
- Total number of columns
- Number of numeric columns
- Number of categorical columns

Use this tool when the user asks for an overview of the dataset.
    '''
    df=require_dataframe()
    rows,columns=df.shape

    numeric_columns=df.select_dtypes(include='number').shape[1]

    categorical_columns=df.select_dtypes(include='object').shape[1]

    return{
        'Rows': rows,
        'Columns': columns,
        'Numeric Columns': numeric_columns,
        'Categorical Columns': categorical_columns    
        }

@tool
def missing_value_summary():
    '''
    Return the number of missing values in each column
    that contains missing data
    '''
    df=require_dataframe()

    missing=df.isna().sum()

    missing=missing[missing>0]#boolean indexing

    if missing.empty:
        return{
            'message': 'No missing values found.'
        }

    return missing.to_dict()

@tool
def duplicate_summary():
    '''
    Return the number of duplicate rows in the currently loaded dataset.
    Use this tool when the user asks 
    whether the dataset contains duplicate records 
    or wants to know how many duplicate rows exist.
    '''
    df=require_dataframe()
    duplicate_count=df.duplicated().sum()

    if duplicate_count==0:
        return{
            'message':'No duplicates found.'
        }
    return {
        'Duplicate Rows':duplicate_count
    }

@tool
def data_types_summary():
    '''
    Return a dictionary mapping each column name to it's
    data type
    '''
    df=require_dataframe()
    return {
        column: str(dtype)
        for column, dtype in df.dtypes.items()
    }

inspection_tools=[
    column_statistics,
    dataset_summary,
    missing_value_summary,
    duplicate_summary,
    data_types_summary
]