import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import *
from sklearn.compose import *
from sklearn.pipeline import *
from sklearn.linear_model import *
from sklearn.ensemble import *
from sklearn.svm import *
from sklearn.tree import *
from sklearn.kernel_ridge import *
import matplotlib.pyplot as plt
from utils import *

# Set seed
RANDOM_SEED=42
np.random.seed(RANDOM_SEED)

# Load training data
X, y = load_train_data(encode=onehot_encode)
#X, y = load_train_data(encode=ordinal_encode)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_SEED
)

scalers = [
    ("None", "passthrough"),
    ("StandardScaler", StandardScaler()),
    ("RobustScaler", RobustScaler()),
    ("QuantileTransformer(normal)", QuantileTransformer(output_distribution='normal')),
    ("QuantileTransformer(uniform)", QuantileTransformer(output_distribution='uniform'))
]

models = [
    # sklearn.linear_models
    ("LinearRegression", LinearRegression()),
    ("RidgeCV", RidgeCV()),
    ("SGDRegressor", SGDRegressor()),
    ("ElasticNetCV", ElasticNetCV()),
    ("LarsCV", LarsCV()),
    ("LassoCV", LassoCV()),
    ("LassoLarsCV", LassoLarsCV()),
    ("ARDRegression", ARDRegression()),
    ("BayesianRidge", BayesianRidge()),
    ("HuberRegressor", HuberRegressor(max_iter=1000)),
    ("TweedieRegressor", TweedieRegressor()),
    # sklearn.svm
    ("SVR", SVR(max_iter=1000)),
    ("LinearSVR", LinearSVR(max_iter=1000)),
    # sklearn.kernel_ridge
    ("KernelRidge", KernelRidge()),
    # sklearn.ensemble
    ("AdaBoostRegressor", AdaBoostRegressor()),
    ("BaggingRegressor", BaggingRegressor()),
    ("ExtraTreesRegressor", ExtraTreesRegressor()),
    ("GradientBoostingRegressor", GradientBoostingRegressor()),
    ("HistGradientBoostingRegressor", HistGradientBoostingRegressor()),
    ("RandomForestRegressor", RandomForestRegressor())
]

df_results = pd.DataFrame(columns=['model','scaler','score'])
for model_name, model in models:
    # Set random_state if applicable to this model
    if 'random_state' in model.get_params():
        model.set_params(random_state=RANDOM_SEED)
    for scaler_name, scaler in scalers:
        pipeline = Pipeline([("scaler", scaler), ("model", model)])
        pipeline.fit(X_train, y_train)
        score = pipeline.score(X_test, y_test)
        df_results.loc[len(df_results)] = [model_name, scaler_name, score]
        print(model_name, scaler_name, score)

# Get the best score for each model and sort by score
best_scores = df_results.loc[df_results.groupby('model')['score'].idxmax()]
best_scores = best_scores.sort_values(by='score', ascending=False)
print("\nBest scores\n", best_scores.to_string(index=False))

# Horizontal bar chart
color_map = {
    "None": "red",
    "StandardScaler": "green",
    "RobustScaler": "blue",
    "QuantileTransformer(normal)": "yellow",
    "QuantileTransformer(uniform)": "purple"
}
colors = best_scores['scaler'].map(color_map)

plt.rcParams.update({'figure.autolayout': True})
plt.figure(figsize=(10, 5))
plt.barh(best_scores['model'], best_scores['score'], color=colors, height=0.5)
plt.suptitle("Model Best Scores (one-hot encoding)")
# Add legend
handles = [plt.Rectangle((0,0),1,1, color=color) for color in color_map.values()]
labels = color_map.keys()
plt.legend(handles, labels, title='Scaler', loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
plt.show()
