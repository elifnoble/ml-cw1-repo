import pandas as pd
import numpy as np
from sklearn.feature_selection import r_regression
import matplotlib.pyplot as plt
from utils import *

# Set seed
RANDOM_SEED=42
np.random.seed(RANDOM_SEED)

# Load training data
df = pd.read_csv('CW1_train.csv')

# Check for missing values
print("Missing values:")
print(df.isnull().sum(), "\n")
assert(df.isnull().sum().sum() == 0)

# Encode categorical features
# Use ordinal encoding for less dimensions
df = ordinal_encode(df)

# Split into features and outcome
X_train = df.drop(columns=['outcome'])
y_train = df['outcome']

# Correlation analysis with Pearson's
r = r_regression(X_train, y_train)
print(max(r))
print(pd.DataFrame({'Feature': X_train.columns, 'Correlation': r}))

plt.rcParams.update({'figure.autolayout': True})
plt.figure(figsize=(15, 5))
plt.suptitle("Correlation between features and outcome")
plt.bar(X_train.columns, r)
plt.show()
