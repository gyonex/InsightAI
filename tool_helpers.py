def find_column(df, column_name):
    """
    Find a column in the DataFrame using a case-insensitive search.
    Returns the correctly cased column name if found,
    otherwise returns None.
    """
    for col in df.columns:
        if col.lower() == column_name.lower():
            return col

    return None