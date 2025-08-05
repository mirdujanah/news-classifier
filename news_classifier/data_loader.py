"""
Note: To improve model performance and relevance, consider adding more recent news articles to both the fake and true datasets. You can append new rows to the CSV files in the 'Data Sets' folder. Ensure the columns match: 'title', 'text', 'subject', 'date'.
"""
import pandas as pd
import os

def load_data(fake_path, true_path):
    def read_file(path):
        ext = os.path.splitext(path)[-1].lower()
        if ext == '.csv':
            return pd.read_csv(path)
        else:
            try:
                return pd.read_excel(path, sheet_name=0)
            except ValueError:
                sheet_names = pd.ExcelFile(path).sheet_names
                return pd.read_excel(path, sheet_name=sheet_names[0])

    fake_df = read_file(fake_path)
    true_df = read_file(true_path)
    fake_df['label'] = 0
    true_df['label'] = 1
    df = pd.concat([fake_df, true_df], ignore_index=True)
    return df
