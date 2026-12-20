# Spam/Ham Classifier using Logistic Regression

This program reads every email in a folder and predicts whether each one is **spam** or **ham** (not spam). By default it uses a logistic regression model trained on the TREC 2006, TREC 2007 and SpamAssassin datasets combined. A Gaussian Naive Bayes model trained on the same data is also included, and you can switch to it if you wish (see [Using Gaussian Naive Bayes instead](#using-gaussian-naive-bayes-instead)).

## Setting the email folder (do this first)

Open `main.py` and find the `main()` function. Write the path of the folder that holds the test emails in the `directory` variable:

```python
def main():
    # Folder containing the emails to classify. If left empty, the folder "test"
    # in the current directory is used, as required by the assignment.
    directory = r"C:\path\to\your\emails"
```

- Each email must be a separate file in that folder. Every file in the folder is classified; subfolders are not considered.
- If you leave `directory = ""`, the program looks for a folder called `test` in the directory you run it from.

## Running

```bash
pip install numpy pandas nltk
python main.py
```

On the first run, NLTK downloads the resources it needs (stopwords, WordNet and the POS tagger), so an internet connection is required.

The output has one line per email:

```
predicted class for "email1.txt" = spam
predicted class for "email2.txt" = ham
```

`main()` also returns a dictionary that maps each file name to its label (`1` = spam, `0` = ham).

## Using Gaussian Naive Bayes instead

Logistic regression is the default model. If you would rather classify the emails with Gaussian Naive Bayes, make two changes in `main.py`:

1. In the imports at the top, comment out the logistic regression import and uncomment the GNB one:

   ```python
   # from model_log_reg import load_log_reg_parameters, test_logistic_regression
   from model_gnb import load_gnb_parameters, test_gaussian_naive_bayes
   ```

2. In step 3 of `main()`, comment out the two logistic regression lines and uncomment the two GNB lines:

   ```python
   # params = load_log_reg_parameters()
   # predictions = test_logistic_regression(X, *params)["predicted_label"].to_numpy()

   params = load_gnb_parameters()
   predictions = test_gaussian_naive_bayes(X, *params)["predicted_label"].to_numpy()
   ```
