"""
Gaussian Naive Bayes prediction for the spam classifier.

The model was trained once on the training data (TREC 2006, TREC 2007 and SpamAssassin
merged), and its parameters were saved in gnb_parameters.csv: one row per dictionary word,
in dictionary order, holding the class-wise means and variances of that feature, together
with the class priors p_class_1 = P(spam) and p_class_0 = P(ham), which are the same on every row.
"""
from pathlib import Path

import numpy as np
import pandas as pd


PARAMETERS_PATH = Path(__file__).resolve().parent / "gnb_parameters.csv"


def load_gnb_parameters(path = PARAMETERS_PATH):
    """Read gnb_parameters.csv and return (p_class_1, p_class_0, mean_class_1, mean_class_0, var_list_1, var_list_0)."""
    params = pd.read_csv(path, keep_default_na = False, dtype = {"word": str})
    p_class_1 = float(params["p_class_1"].iloc[0])
    p_class_0 = float(params["p_class_0"].iloc[0])
    mean_class_1 = params["mean_class_1"].to_numpy(dtype = np.float64)
    mean_class_0 = params["mean_class_0"].to_numpy(dtype = np.float64)
    var_list_1 = params["var_class_1"].to_numpy(dtype = np.float64)
    var_list_0 = params["var_class_0"].to_numpy(dtype = np.float64)
    return p_class_1, p_class_0, mean_class_1, mean_class_0, var_list_1, var_list_0


def test_gaussian_naive_bayes(test_df, p_class_1, p_class_0, mean_class_1, mean_class_0, var_list_1, var_list_0):
    """
    Classify every row of test_df with the Gaussian Naive Bayes classifier defined by the given parameters.
    Append the predicted labels (1 = spam, 0 = ham) as a new column 'predicted_label' to a copy of test_df and return it.
    """
    test_df = test_df.copy()
    cols = test_df.columns.drop("label", errors = "ignore")
    X = test_df[cols].to_numpy()
    var_1 = np.asarray(var_list_1) + 1e-9
    var_0 = np.asarray(var_list_0) + 1e-9

    log_likelihood_class_1 = -0.5 * np.sum(np.log(2 * np.pi * var_1)) - np.sum((X - mean_class_1) ** 2 / (2 * var_1), axis = 1)
    log_likelihood_class_0 = -0.5 * np.sum(np.log(2 * np.pi * var_0)) - np.sum((X - mean_class_0) ** 2 / (2 * var_0), axis = 1)

    log_posterior_class_1 = np.log(p_class_1) + log_likelihood_class_1
    log_posterior_class_0 = np.log(p_class_0) + log_likelihood_class_0

    predicted_labels = (log_posterior_class_1 > log_posterior_class_0).astype(int)

    test_df["predicted_label"] = predicted_labels
    return test_df
