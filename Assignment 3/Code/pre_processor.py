"""
Pre-processing functions for the spam classifier.

Every email is passed through process_file(), which applies, in order:
lower-casing, header removal, HTML removal, URL / money / number replacement,
punctuation handling, tokenisation with stop-word removal, lemmatisation and
token filtering. These are the same steps used to pre-process the training data.
"""
from functools import lru_cache
import re
import html

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tag.perceptron import PerceptronTagger


# NLTK resources needed by the pipeline; any that are missing are downloaded once.
_NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}
for _name, _path in _NLTK_RESOURCES.items():
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_name, quiet = True)

# Expensive NLTK resources are loaded once at import time instead of once per email.
_STOP_WORDS = frozenset(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()
_TAGGER = PerceptronTagger()

"""
The various pre-processing steps, based on the TREC06 dataset are implemented in the following functions.
"""
# ---------------------------------------------------------------------------
# 2 Removing email headers (specific to the TREC06)
# ---------------------------------------------------------------------------

# A header line looks like "Header-Name: value"
_HEADER_LINE_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+:")

# MIME part headers that appear inside the body of multipart emails in this dataset
_MIME_PART_HEADER_RE = re.compile(
    r"^(content-[a-z-]+|mime-version)\s*:.*(?:\n[ \t]+.*)*",
    re.IGNORECASE | re.MULTILINE,
)


def remove_email_headers(text):
    """
    We remove email headers (Received, From, To, Message-Id, Content-Type, etc.)
    and keep only the Subject line and the main body of the email.

    The pre-processing steps written here are the geared to the kind of content
    present in the TREC06 dataset. For example, here, we remove multipart boundaries and MIME headers, if present.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Headers end at the first blank line; everything after it is the body.
    parts = re.split(r"\n[ \t]*\n", text, maxsplit=1)
    header_block = parts[0]
    body = parts[1] if len(parts) > 1 else ""

    # If the first block doesn't look like headers, treat the whole text as body.
    first_line = header_block.lstrip("\n").split("\n", 1)[0]
    if not _HEADER_LINE_RE.match(first_line):
        header_block, body = "", text

    # Extract the Subject header (including those that span multiple lines).
    subject = ""
    match = re.search(
        r"^subject:[ \t]*(.*(?:\n[ \t]+.*)*)",
        header_block,
        re.IGNORECASE | re.MULTILINE,
    )
    if match:
        subject = re.sub(r"\s+", " ", match.group(1)).strip()

    # Multipart bodies contain their own boundary lines and MIME headers, which are culled here.
    boundaries = re.findall(r'boundary\s*=\s*"?([^";\s]+)"?', text, re.IGNORECASE)
    for b in set(boundaries):
        body = re.sub(r"^--" + re.escape(b) + r"(?:--)?[ \t]*$", "", body, flags=re.MULTILINE)
    body = _MIME_PART_HEADER_RE.sub("", body)
    body = body.strip()

    return f"{subject}\n\n{body}" if subject else body


# ---------------------------------------------------------------------------
# 3. Removing HTML tags while keeping the text inside them
# ---------------------------------------------------------------------------

def remove_html_tags(text):
    """Remove all HTML tags but keep the text written inside them."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)  # HTML comments
    text = re.sub(r"<[^>]+>", " ", text)                        # any tag
    text = html.unescape(text)                                  # &amp; -> &, &nbsp; -> space
    text = re.sub(r"[ \t]+", " ", text)                         # collapse the spaces left by the removal of tags
    return text


# ---------------------------------------------------------------------------
# 4. Handling URLs, money and number sequences
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"']+", re.IGNORECASE)

_NUM = r"\d+(?:[.,]\d+)*"

_MONEY_RE = re.compile(r"\$\s?" + _NUM)
_NUM_RE = re.compile(r"\b" + _NUM + r"\b")


def handle_urls_and_numbers(text):
    """
    We replace URLs with URL_TOKEN, "$" + number with MONEY_TOKEN and any
    remaining numbers or number sequences withNUM_SEQ_TOKEN, in this order.
    """
    text = _URL_RE.sub(" urltoken ", text)
    text = _MONEY_RE.sub(" moneytoken ", text)
    text = _NUM_RE.sub(" numtoken ", text)
    return text

# ------------------------------------------------------------------------------------
# 5. Handle punctuation marks by keeping "!"" and "?"" as tokens and dropping the rest
# ------------------------------------------------------------------------------------

def handle_punctuation(text):
    text = text.replace("!", " exclaimtoken ").replace("?", " questiontoken ")
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# ---------------------------------------------------
# 6. Tokenization of the text into words and numbers
# ---------------------------------------------------

def tokenize(text):
    """
    handle_punctuation() has already reduced the text to word characters and whitespace,
    so a whitespace split is sufficient (and much faster than word_tokenize).
    Here, we also filter out the stop words from the tokenized list of words.
    This is done to remove common words that may not contribute much to the meaning of the text.
    """
    return [word for word in text.split() if word.lower() not in _STOP_WORDS]

# --------------------------------------------------------------------------------
# 7. Lemmatization of the tokens to their base forms using the WORDNET lemmatizer.
# --------------------------------------------------------------------------------

def get_wordnet_pos_tags(tag):
    # Here, we consider the parts of speech Noun, Verb, Adjective and Adverb.

    if tag.startswith('J'):
        return 'a'  # Adjective
    elif tag.startswith('V'):
        return 'v'  # Verb
    elif tag.startswith('R'):
        return 'r'  # Adverb
    return 'n'      # Default to Noun

@lru_cache(maxsize = None)
def _lemma(word, pos):
    # Vocabulary repeats heavily across emails, so (word, pos) lookups are cached.
    return _LEMMATIZER.lemmatize(word, pos = pos)

def lemmatize(tokens):
    tagged = _TAGGER.tag(tokens)
    return [_lemma(word, get_wordnet_pos_tags(tag)) for word, tag in tagged]


def filter_tokens(tokens, min_len = 4, max_len = 25):
    out = []
    for t in tokens:
        if t.endswith("TOKEN"):
            out.append(t) 
            continue
        if not (min_len <= len(t) <= max_len):
            continue
        if len(t) > 6 and not re.search(r"[aeiouy]", t):
            out.append("GIBBERISH_TOKEN")
            continue
        out.append(t)
    return out

# -------------------------------------------------------------------------
# 7. Function to perform all the pre-processing steps on the given dataset.
# -------------------------------------------------------------------------

def process_file(file_path):
    """Run the full pre-processing pipeline on a single email file."""
    with open(file_path, "r", encoding = "utf-8", errors = "ignore") as f:
        text = f.read()
        text = text.lower()
    text = remove_email_headers(text)
    text = remove_html_tags(text)
    text = handle_urls_and_numbers(text)
    text = handle_punctuation(text)
    tokens = tokenize(text)
    tokens = lemmatize(tokens)
    tokens = filter_tokens(tokens)
    return " ".join(tokens)
