"""
Dataset construction for the spam classifier.

The dictionary of the d = 2500 most frequent words was built from the training
data (TREC 2006, TREC 2007 and SpamAssassin merged) and saved in dictionary.csv.
It is loaded here, and every email is turned into a d-dimensional feature vector.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd


DICTIONARY_PATH = Path(__file__).resolve().parent / "dictionary.csv"


def load_dictionary(path = DICTIONARY_PATH):
    """
    Read dictionary.csv (columns 'index', 'word') into a dict mapping word -> column index.
    keep_default_na = False stops words such as "null" or "nan" from being read as missing values.
    """
    df = pd.read_csv(path, keep_default_na = False, dtype = {"word": str})
    return dict(zip(df["word"].astype(str), df["index"].astype(int)))


DICTIONARY = load_dictionary()


def _split_tokens(series):
    """Turn a Series of token strings into a Series of token lists (NaN / empty -> [])."""
    return series.fillna("").astype(str).map(lambda s: re.findall(r"\S+", s))


def filter_to_dictionary(tokens_series, dictionary = None):
    """Keep only words present in the dictionary (defaults to the global DICTIONARY)."""
    vocab = DICTIONARY if dictionary is None else dictionary
    token_lists = _split_tokens(tokens_series)
    return token_lists.map(lambda toks: " ".join(t for t in toks if t in vocab))


def construct_dataset(df, dictionary = None, dtype = np.float64):
    """
    Turn df (column 'tokens', and optionally 'label') into an n x d DataFrame
    (n x (d + 1) if df has a 'label' column).

    For each text, let c_j = no. of times dictionary word j occurs in the text.
    Column j (named after the j-th dictionary word) holds the per-text z-score
        (c_j - mean(c)) / sd(c),
    where mean and sd are taken over the d dictionary-word counts of that same text.
    Texts whose counts are all equal (e.g. no dictionary words at all) have sd = 0
    and get an all-zero row. If df has a 'label' column, it is copied as the last column.
    """
    vocab = DICTIONARY if dictionary is None else dictionary
    n, d = len(df), len(vocab)

    token_lists = _split_tokens(df["tokens"])

    
    flat = token_lists.reset_index(drop = True).explode()          
    col_idx = flat.map(vocab)                                       
    keep = col_idx.notna().to_numpy()
    row_idx = flat.index.to_numpy()[keep]
    col_idx = col_idx.to_numpy()[keep].astype(np.int64)

    
    X = np.zeros((n, d), dtype = dtype)
    np.add.at(X, (row_idx, col_idx), 1)

    # per-text standardisation: (count - row mean) / row sd
    row_mean = X.mean(axis = 1, keepdims = True)
    row_sd = X.std(axis = 1, keepdims = True)
    X -= row_mean
    np.divide(X, row_sd, out = X, where = row_sd > 0)

    # feature columns are named after the words; a word literally called "label"
    # would clash with the label column, so its feature column becomes "label_word"
    words_in_order = sorted(vocab, key = vocab.get)
    feature_names = [w if w != "label" else "label_word" for w in words_in_order]
    out = pd.DataFrame(X, columns = feature_names, index = df.index)
    if "label" in df.columns:
        out["label"] = df["label"].to_numpy()
    return out
