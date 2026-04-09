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