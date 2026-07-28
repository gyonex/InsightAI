from dataset_manager import require_dataframe, set_dataframe
from langchain_core.tools import tool
from pandas.api.types import is_numeric_dtype
from tool_helpers import find_column
from typing import Any

@tool
def fill_missing_with_mean(column:str):
    '''
    Fill missing values in a numeric column using the mean
    Use this tool when the user wants to replace missing values
    in a numeric column with the average of the existing values.
    '''
    df=require_dataframe()

    user_input=column
    column=find_column(df,column)
    if column is None:
        return {
        "error": f"Column '{user_input}' does not exist."
    }

    if not is_numeric_dtype(df[column]):
        return {
        "error": f"{column} is not a numeric column."
    }

    mean_value=df[column].mean()

    df[column] = df[column].fillna(mean_value)
    set_dataframe(df)

    return{
        'message':f'Missing values in {column} were filled using the mean.'
    }

@tool
def fill_missing_with_median(column:str):
    '''
    Fill missing values in a numeric column using the median.
    Use this tool when the user wants to replace missing values
    in a numeric column with the median of the existing values.

    '''
    df = require_dataframe()

    user_input=column
    column=find_column(df,column)
    if column is None:
        return {
        "error": f"Column '{user_input}' does not exist."
    }

    if not is_numeric_dtype(df[column]):
        return{
            'error':f'{column} is not a numeric column.'
        }
    median_value=df[column].median()
    df[column]=df[column].fillna(median_value)

    set_dataframe(df)

    return{
        'message':f'Missing values in {column} were filled using the median.'
    }

@tool
def fill_missing_with_mode(column:str):
    '''
    Fill missing values in a column using the mode
    '''
    df = require_dataframe()
    
    user_input=column
    column=find_column(df,column)
    if column is None:
        return {
        "error": f"Column '{user_input}' does not exist."
    }

    mode_value=df[column].mode()[0]
    df[column]=df[column].fillna(mode_value)

    set_dataframe(df)

    return {
       'message':f'Missing values in {column} were filled using the mode.'
        } 
    
@tool
def fill_missing_with_constant(column:str,value:Any):
    '''
    '''
    df = require_dataframe()
   
    user_input=column
    column=find_column(df,column)
    if column is None:
        return {
        "error": f"Column '{user_input}' does not exist."
    }

    df[column]=df[column].fillna(value)

    set_dataframe(df)

    return{
        'message':f'Missing values in {column} were filled with {value}.'
    }

@tool
def drop_missing_rows():
    '''
    Remove all rows containing missing values.
    '''
    df=require_dataframe()
    rows_before=df.shape[0]
    df=df.dropna()
    set_dataframe(df)
    rows_after=df.shape[0]

    removed_rows=rows_before-rows_after

    return {
        "message": f"{removed_rows} rows containing missing values were removed."
    }

@tool
def drop_missing_columns():
    """
    Remove all columns containing missing values.
    """
    df=require_dataframe()

    columns_before = df.shape[1]

    df = df.dropna(axis=1)

    set_dataframe(df)

    columns_after = df.shape[1]

    removed_columns = columns_before - columns_after

    return {
        "message": f"{removed_columns} columns containing missing values were removed."
    }

@tool
def remove_duplicates():
    """
    Remove duplicate rows from the dataset.
    """
    df=require_dataframe()

    rows_before = df.shape[0]

    df = df.drop_duplicates()

    set_dataframe(df)

    rows_after = df.shape[0]

    removed_duplicates = rows_before - rows_after

    return {
        "message": f"{removed_duplicates} duplicate rows were removed."
    }

cleaning_tools=[
    fill_missing_with_mean,
    fill_missing_with_median,
    fill_missing_with_mode,
    fill_missing_with_constant,
    drop_missing_rows,
    drop_missing_columns,
    remove_duplicates
]