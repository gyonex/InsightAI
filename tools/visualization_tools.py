from langchain_core.tools import tool
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

from dataset_manager import require_dataframe
from tool_helpers import find_column
from pandas.api.types import is_numeric_dtype


@tool
def histogram_plot(column_name: str, bins: int = 20):
    """
    Creates a histogram for a numeric column.

    Use this tool when:
        The distribution of a numeric feature needs to be visualized.

    Args:
        column_name: Name of the numeric column.
        bins: Number of histogram bins.

    Returns:
        A success or error message with the chart path.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric."

    if bins < 2:
        return "Number of bins must be at least 2."

    try:
        os.makedirs("outputs/visualizations", exist_ok=True)

        plt.figure(figsize=(8, 5))
        plt.hist(df[column].dropna(), bins=bins)

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.tight_layout()

        file_path = f"outputs/visualizations/{column}_histogram.png"
        plt.savefig(file_path)
        plt.close()

        return f"Histogram created successfully: {file_path}"

    except Exception as e:
        return f"Error while creating histogram: {str(e)}"


@tool
def box_plot(column_name: str):
    """
    Creates a box plot for a numeric column.

    Use this tool when:
        The distribution and potential outliers of a numeric feature
        need to be visualized.

    Args:
        column_name: Name of the numeric column.

    Returns:
        A success or error message with the chart path.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if not is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric."

    try:
        os.makedirs("outputs/visualizations", exist_ok=True)

        plt.figure(figsize=(8, 5))

        plt.boxplot(df[column].dropna())

        plt.title(f"Box Plot of {column}")
        plt.ylabel(column)
        plt.tight_layout()

        file_path = f"outputs/visualizations/{column}_boxplot.png"

        plt.savefig(file_path)
        plt.close()

        return f"Box plot created successfully: {file_path}"

    except Exception as e:
        return f"Error while creating box plot: {str(e)}"


@tool
def scatter_plot(column1: str, column2: str):
    """
    Creates a scatter plot between two numeric columns.

    Use this tool when:
        The relationship or correlation between two numeric features
        needs to be visualized.

    Args:
        column1: Name of the first numeric column.
        column2: Name of the second numeric column.

    Returns:
        A success or error message with the chart path.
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
        os.makedirs("outputs/visualizations", exist_ok=True)

        plt.figure(figsize=(8, 5))

        plt.scatter(df[col1], df[col2])

        plt.title(f"{col1} vs {col2}")
        plt.xlabel(col1)
        plt.ylabel(col2)
        plt.tight_layout()

        file_path = (
            f"outputs/visualizations/{col1}_{col2}_scatter.png"
        )

        plt.savefig(file_path)
        plt.close()

        return f"Scatter plot created successfully: {file_path}"

    except Exception as e:
        return f"Error while creating scatter plot: {str(e)}"

@tool
def correlation_heatmap():
    """
    Creates a correlation heatmap for numeric columns.

    Use this tool when:
        Relationships between multiple numeric features need to be
        visualized at the same time.

    Returns:
        A success or error message with the chart path.
    """

    df = require_dataframe()

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        return "At least two numeric columns are required for a correlation heatmap."

    try:
        os.makedirs("outputs/visualizations", exist_ok=True)

        correlation_matrix = numeric_df.corr()

        plt.figure(figsize=(10, 7))

        sns.heatmap(
            correlation_matrix,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Correlation Heatmap")
        plt.tight_layout()

        file_path = "outputs/visualizations/correlation_heatmap.png"

        plt.savefig(file_path)
        plt.close()

        return f"Correlation heatmap created successfully: {file_path}"

    except Exception as e:
        return f"Error while creating correlation heatmap: {str(e)}"

@tool
def bar_chart(column_name: str):
    """
    Creates a bar chart showing the frequency of values in a categorical column.

    Use this tool when:
        The distribution of categories needs to be visualized.

    Args:
        column_name: Name of the categorical column.

    Returns:
        A success or error message with the chart path.
    """

    df = require_dataframe()

    column = find_column(df, column_name)

    if column is None:
        return f"Column '{column_name}' not found."

    if is_numeric_dtype(df[column]):
        return f"Column '{column}' is numeric. Bar charts are intended for categorical columns."

    try:
        os.makedirs("outputs/visualizations", exist_ok=True)

        value_counts = df[column].value_counts().head(20)

        if value_counts.empty:
            return f"Column '{column}' does not contain any values to visualize."

        plt.figure(figsize=(8, 5))

        value_counts.plot(kind="bar")

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        file_path = f"outputs/visualizations/{column}_bar_chart.png"

        plt.savefig(file_path)
        plt.close()

        return f"Bar chart created successfully: {file_path}"

    except Exception as e:
        return f"Error while creating bar chart: {str(e)}"

@tool
def missing_value_plot():
    """
    Creates a bar chart showing missing values in each column.

    Use this tool when:
        The dataset needs to be visually inspected for missing values.

    Returns:
        A success or error message with the chart path.
    """

    df = require_dataframe()

    try:
        os.makedirs("outputs/visualizations", exist_ok=True)

        missing_values = df.isnull().sum()

        missing_values = missing_values[missing_values > 0]

        if missing_values.empty:
            return "No missing values found in the dataset."

        plt.figure(figsize=(10, 6))

        missing_values.plot(kind="bar")

        plt.title("Missing Values by Column")
        plt.xlabel("Columns")
        plt.ylabel("Number of Missing Values")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        file_path = "outputs/visualizations/missing_values.png"

        plt.savefig(file_path)
        plt.close()

        return f"Missing value plot created successfully: {file_path}"

    except Exception as e:
        return f"Error while creating missing value plot: {str(e)}"

visualization_tools = [
    histogram_plot,
    box_plot,
    scatter_plot,
    correlation_heatmap,
    bar_chart,
    missing_value_plot,
]