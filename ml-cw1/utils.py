import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import make_column_transformer
from sklearn.feature_selection import r_regression
from scipy import stats

# One-hot encode categorical variables
def onehot_encode(df):
    categorical_cols = ['cut', 'color', 'clarity']
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)


# Ordinal encode categorical variables. The categories are ordered (they are
# diamond grading categories) so ordinal encoding may be better
def ordinal_encode(df):
    categorical_cols = ['cut', 'color', 'clarity']
    # Worst -> Best
    cuts = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
    colors = ['J', 'I', 'H', 'G', 'F', 'E', 'D' ]
    claritys = ['I3', 'I2', 'I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']
    encoder = OrdinalEncoder(categories=[cuts, colors, claritys])
    transformer = make_column_transformer(
        (encoder, categorical_cols),
        remainder='passthrough',
        sparse_threshold=0,
        verbose_feature_names_out=False)
    # Output pandas dataframe
    transformer.set_output(transform='pandas')
    return transformer.fit_transform(df)

# Load training data
def load_train_data(encode=onehot_encode):
    df = pd.read_csv('CW1_train.csv')

    # Check for missing values
    #print("Missing values:")
    #print(df.isnull().sum(), "\n")
    assert(df.isnull().sum().sum() == 0)

    # Encode categorical features
    df = encode(df)

    # Split input and outcome
    X = df.drop(columns=['outcome'])
    y = df['outcome']
    return X, y

# Load test data
def load_test_data(encode=onehot_encode):
    df = pd.read_csv('CW1_test.csv')

    # Check for missing values
    #print("Missing values:")
    #print(df.isnull().sum(), "\n")
    assert(df.isnull().sum().sum() == 0)

    # Encode categorical features
    df = encode(df)
    return df


# Extract features based on correlation threshold
def extract_features_by_correlation(X, y, threshold=0.01):
    # Compute Pearson’s r for each feature and the target
    r = r_regression(X, y)
    df = pd.DataFrame({'Feature': X.columns, 'Correlation': r})
    # Select columns based on threshold
    df = df[abs(df['Correlation']) >= threshold]
    return X[df['Feature']]


# Remove outliers based on zscore
def remove_outliers(X, y, score=3):
    X2 = X[(np.abs(stats.zscore(X)) < score).all(axis=1)]
    # Remove same rows from y
    y2 = y[X2.index]
    return X2, y2


# Test
if __name__ == "__main__":
    df = pd.read_csv('CW1_train.csv')
    df = ordinal_encode(df)
    print(df)
    X_train = df.drop(columns=['outcome'])
    y_train = df['outcome']
    X_train = extract_features_by_correlation(X_train, y_train, 0.02)
    print(X_train.columns)
    print(X_train.shape, y_train.shape)
    X_train, y_train = remove_outliers(X_train, y_train)
    print(X_train.shape, y_train.shape)
