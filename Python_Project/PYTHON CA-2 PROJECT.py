# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 15:33:08 2026

@author: venkatasreeya
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("C:/Users/venkatasreeya/Downloads/archive (3).zip")  

print("Dataset Loaded Successfully\n")
print(df.head())


df.dropna(inplace=True)

print("\nMissing Values After Cleaning:\n", df.isnull().sum())

print("\nSummary Statistics:\n", df.describe())


num_col = df.select_dtypes(include=np.number).columns[0]
print("\nUsing Column:", num_col)


#HISTOGRAM

plt.figure()
plt.hist(df[num_col], bins=10)
plt.title("Histogram")
plt.xlabel(num_col)
plt.ylabel("Frequency")
plt.show()


#BAR CHART
top10 = df[num_col].value_counts().head(10)

plt.figure()
top10.plot(kind='bar')
plt.title("Top 10 Values")
plt.xlabel(num_col)
plt.ylabel("Count")
plt.show()

#PIE CHART

plt.figure()
top10.plot(kind='pie', autopct='%1.1f%%')
plt.title("Pie Chart")
plt.ylabel("")
plt.show()

#BOXPLOT
plt.figure()
sns.boxplot(x=df[num_col])
plt.title("Boxplot")
plt.show()

#HEATMAP
numeric_df = df.select_dtypes(include=np.number)

if numeric_df.shape[1] > 1:
    plt.figure()
    sns.heatmap(numeric_df.corr(), annot=True)
    plt.title("Correlation Matrix")
    plt.show()

#SCATTER PLOT
plt.figure()
plt.scatter(df.index, df[num_col])
plt.title("Scatter Plot")
plt.xlabel("Index")
plt.ylabel(num_col)
plt.show()


#REGRESSION LINE
plt.figure()
sns.regplot(x=df.index, y=df[num_col], scatter=True,
            line_kws={"color": "red"})
plt.title("Regression Line")
plt.xlabel("Index")
plt.ylabel(num_col)
plt.show()


#CATEGORIZATION
def categorize(val):
    if val < df[num_col].quantile(0.33):
        return "Low"
    elif val < df[num_col].quantile(0.66):
        return "Medium"
    else:
        return "High"

df['Category'] = df[num_col].apply(categorize)

category_count = df['Category'].value_counts()

plt.figure()
plt.bar(category_count.index, category_count.values)
plt.title("Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.show()


#MACHINE LEARNING
X = df.index.values.reshape(-1, 1)
y = df[num_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
