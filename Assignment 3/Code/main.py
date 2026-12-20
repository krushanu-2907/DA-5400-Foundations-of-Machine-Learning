"""
Spam classifier: reads every email in a folder and predicts spam (1) or ham (0) for each.

Usage:  python main.py
"""
from pathlib import Path
import re

import pandas as pd

from pre_processor import process_file
from construct_dataset import construct_dataset
from model_log_reg import load_log_reg_parameters, test_logistic_regression
# To use Gaussian Naive Bayes instead, uncomment the line below and swap step 3 (see README.md).
# from model_gnb import load_gnb_parameters, test_gaussian_naive_bayes


def _natural_sort_key(path):
    # "email2.txt" comes before "email10.txt"
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def main():
    # Folder containing the emails to classify. If left empty, the folder "test"
    # in the current directory is used, as required by the assignment.
    directory = ""

    folder = Path(directory) if directory else Path.cwd() / "test"
    if not folder.is_dir():
        raise FileNotFoundError(f"Email folder not found: {folder}")

    email_files = sorted((f for f in folder.iterdir() if f.is_file()), key = _natural_sort_key)
    if not email_files:
        print(f"No emails found in {folder}")
        return {}

    # 1. Pre-process every email into a string of tokens.
    df = pd.DataFrame({
        "file_name": [f.name for f in email_files],
        "tokens": [process_file(f) for f in email_files],
    })

    # 2. Construct the feature matrix for all the emails, using the saved dictionary.
    X = construct_dataset(df[["tokens"]])

    # 3. Predict with the logistic regression model, using the saved parameters.
    params = load_log_reg_parameters()
    predictions = test_logistic_regression(X, *params)["predicted_label"].to_numpy()

    # Gaussian Naive Bayes alternative (uncomment its import above and these two lines,
    # and comment out the two logistic regression lines):
    # params = load_gnb_parameters()
    # predictions = test_gaussian_naive_bayes(X, *params)["predicted_label"].to_numpy()

    # 4. Report the predicted class of every email (1 = spam, 0 = ham).
    results = {}
    for file_name, label in zip(df["file_name"], predictions):
        results[file_name] = int(label)
        print(f'predicted class for "{file_name}" = {"spam" if label == 1 else "ham"}')
    return results


if __name__ == "__main__":
    main()
