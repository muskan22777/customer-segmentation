"""
Customer Segmentation - EDA
Author: Muskan
"""
import pandas as pd
import numpy as np

df = pd.read_csv('data/customer_data.csv')

print("=" * 55)
print("   CUSTOMER SEGMENTATION - EDA")
print("=" * 55)
print(f"\nShape      : {df.shape}")
print(f"Columns    : {list(df.columns)}")
print(f"\nBasic Stats:\n{df.describe().round(2)}")
print(f"\nNull Values: {df.isnull().sum().sum()}")
print(f"Duplicates : {df.duplicated().sum()}")
print(f"\nGender Split:\n{df['Gender'].value_counts()}")
print(f"\nTop Cities:\n{df['City'].value_counts()}")
print(f"\nTop Categories:\n{df['Preferred_Category'].value_counts()}")
