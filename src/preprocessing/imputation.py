import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    df['utility_bill_average'] = df['utility_bill_average'].fillna(
        df['utility_bill_average'].median() if not df['utility_bill_average'].isna().all() else 0
    )
    df['repayment_history_pct'] = df['repayment_history_pct'].fillna(
        df['repayment_history_pct'].median() if not df['repayment_history_pct'].isna().all() else 0
    )
    return df

def remove_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Removes outliers using IQR method.
    """
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df
