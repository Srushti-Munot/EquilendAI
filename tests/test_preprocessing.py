import pytest
import pandas as pd
import numpy as np
from src.preprocessing.imputation import clean_data
from src.preprocessing.feature_engineering import engineer_features
from src.preprocessing.imputation import remove_outliers_iqr

def test_clean_data_handles_all_missing_utility():
    df = pd.DataFrame({
        'monthly_income': [50000, 60000],
        'utility_bill_average': [np.nan, np.nan],
        'repayment_history_pct': [80, 90],
        'gender': ['Male', 'Female'],
        'employment_length': ['1-3 years', '4-7 years'],
        'default_status': [0, 1]
    })
    result = clean_data(df)
    assert result['utility_bill_average'].isnull().sum() == 0

def test_engineer_features_high_income():
    df = pd.DataFrame({
        'monthly_income': [999999999],
        'utility_bill_average': [500],
        'repayment_history_pct': [100],
    })
    result = engineer_features(df)
    assert result['income_to_utility_ratio'].values[0] > 0


    

def test_remove_outliers_iqr():
    df = pd.DataFrame({
        'monthly_income': [50000, 52000, 48000, 51000, 999999999],
        'utility_bill_average': [2500, 2600, 2400, 2500, 2500],
        'repayment_history_pct': [80, 75, 85, 90, 80],
    })
    result = remove_outliers_iqr(df, ['monthly_income'])
    assert 999999999 not in result['monthly_income'].values
