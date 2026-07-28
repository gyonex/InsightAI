from typing import List

import pandas as pd
from langchain_core.tools import tool
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder

from dataset_manager import require_dataframe,set_dataframe
from tool_helpers import find_column
from pandas.api.types import is_numeric_dtype

@tool
def label_encode(column_name:str):
    '''
     Label encodes a categorical column.

    Use this tool when:
        A categorical column needs to be converted into numerical labels.

    Args:
        column_name: Name of the column to encode.

    Returns:
        A success message indicating the column has been encoded.

    '''
    df=require_dataframe()

    column=find_column(df,column_name)

    if column is None:
        return f"Column'{column_name}' not found."

    if is_numeric_dtype(df[column]):
        return f" Column '{column}' is already numeric and cannot be label encoded"

    encoder=LabelEncoder()

    df[column]=encoder.fit_transform(df[column])

    set_dataframe(df)

    return f"Column '{column}' has been label encoded successfully."

@tool
def one_hot_encode(column_name:str):
    '''
    '''

    df=require_dataframe()

    column=find_column(df,column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if is_numeric_dtype(df[column]):
        return f" Column '{column}' is already numeric and cannot be one-hot encoded."

    encoded_df=pd.get_dummies(df[column],prefix=column)

    df=pd.concat([df,encoded_df],axis=1)

    df=df.drop(columns=[column])
    set_dataframe(df)

    return f" Column '{column}' has been one-hot encoded successfully"

@tool
def ordinal_encode(column_name:str,categories:List[str]):
    '''
    '''
    df=require_dataframe()
    column=find_column(df,column_name)

    if column is None:
        return f" Column '{column}' not found."

    if is_numeric_dtype(df[column]):
        return f"Column '{column}' is already numeric."

    encoder=OrdinalEncoder(categories=[categories])
    df[[column]]=encoder.fit_transform(df[[column]])

    set_dataframe(df)
    return f"Column '{column}' has been ordinal encoded successfully."
    
encoded_tools=[
    label_encode,
    one_hot_encode,
    ordinal_encode
]
    