"""
Logistic regression prediction for the spam classifier.

The model was trained once on the training data (TREC 2006, TREC 2007 and SpamAssassin
merged) by batch gradient ascent on the log-likelihood, with learning rate eta = 10 and at
most 300 iterations. eta and the decision threshold t = 0.1 were chosen by 3-fold
cross-validation on the training set. The parameters were saved in log_reg_parameters.csv:
one row per dictionary word, in dictionary order, holding the weight of that feature,
together with the bias and the threshold, which are the same on every row.
"""
from pathlib import Path

import numpy as np
import pandas as pd


PARAMETERS_PATH = Path(__file__).resolve().parent / "log_reg_parameters.csv"


def load_log_reg_parameters(path = PARAMETERS_PATH):
    """Read log_reg_parameters.csv and return (weights, bias, threshold)."""
    params = pd.read_csv(path, keep_default_na = False, dtype = {"word": str})
    weights = params["weight"].to_numpy(dtype = np.float64)
    bias = float(params["bias"].iloc[0])
    threshold = float(params["threshold"].iloc[0])
    return weights, bias, threshold


def test_logistic_regression(test_df, weights, bias, threshold = 0.5):
    """
    Classify every row of test_df with the logistic regression model defined by the given parameters.
    An email is spam when sigmoid(bias + x.w) > threshold, i.e. when bias + x.w > log(t / (1 - t)).
    Append the predicted labels (1 = spam, 0 = ham) as a new column 'predicted_label' to a copy of test_df and return it.
    """
    test_df = test_df.copy()
    cols = test_df.columns.drop("label", errors = "ignore")
    X = test_df[cols].to_numpy(dtype = np.float64)

    scores = bias + X @ np.asarray(weights)
    predicted_labels = (scores > np.log(threshold / (1 - threshold))).astype(int)

    test_df["predicted_label"] = predicted_labels
    return test_df
