import pandas as pd

df = pd.read_csv('backend/Solar Cell data set.csv', low_memory=False)
for col in df.columns:
    if df[col].dtype == 'object':
        print(f'{col}: {df[col].nunique()} unique')
