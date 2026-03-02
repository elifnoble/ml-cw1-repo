import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import *
from sklearn.compose import *
from sklearn.pipeline import *
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import matplotlib.pyplot as plt
from sklearn.metrics import PredictionErrorDisplay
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

# Ensemble tree models don't need scaling as was shown by model_analysis.py
#scaler="passthrough"
scaler=QuantileTransformer(output_distribution='normal')
model=GradientBoostingRegressor(random_state=RANDOM_SEED)
pipeline = Pipeline([("scaler", scaler), ("model", model)])

def grid_search():
    param_grid1 = [{
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__n_estimators": [100, 200, 300],
        "model__random_state": [RANDOM_SEED]
    }]
    param_grid2 = [{
        "model__learning_rate": [0.05],
        "model__n_estimators": [200],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__min_samples_split": [2, 3],
        "model__min_samples_leaf": [1, 2],
        "model__random_state": [RANDOM_SEED]
    }]
    param_grid3 = [{
        "model__learning_rate": [0.01, 0.02, 0.03, 0.04, 0.05],
        "model__n_estimators": [200, 250, 300, 350, 400, 450, 500],
        "model__subsample": [0.9],
        "model__random_state": [RANDOM_SEED]
    }]
    search = GridSearchCV(pipeline, param_grid1, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    print("Best Parameters:", search.best_params_)
    print("Best Estimator:", search.best_estimator_)

#grid_search()

# Default parameters (0.477)
model=GradientBoostingRegressor(random_state=RANDOM_SEED)
pipeline = Pipeline([("scaler", scaler), ("model", model)])
pipeline.fit(X_train, y_train)
print("Default:", pipeline.score(X_test, y_test))

# Best parameters (0.479)
#model=GradientBoostingRegressor(learning_rate=0.05, n_estimators=200, random_state=RANDOM_SEED)
#model=GradientBoostingRegressor(learning_rate=0.05, n_estimators=200, subsample=0.9, random_state=RANDOM_SEED)
model=GradientBoostingRegressor(learning_rate=0.04, n_estimators=250, subsample=0.9, random_state=RANDOM_SEED)
pipeline = Pipeline([("scaler", scaler), ("model", model)])
pipeline.fit(X_train, y_train)
print("Best:", pipeline.score(X_test, y_test))

# Plot of actual vs predicted on test split
y_pred = pipeline.predict(X_test)
display = PredictionErrorDisplay.from_predictions(y_true=y_test, y_pred=y_pred, kind="actual_vs_predicted")
plt.show()

# Output test set predictions
X_tst = load_test_data(encode=onehot_encode)
yhat_lm = pipeline.predict(X_tst)
out = pd.DataFrame({'yhat': yhat_lm})
out.to_csv('CW1_submission_23168390.csv', index=False) 
