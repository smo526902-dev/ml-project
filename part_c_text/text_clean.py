"""Text cleaning for Part C (SMS Spam Collection).

The notebook and the GUI both import this file, so a message typed in the GUI
is cleaned exactly like the training messages.
Cleaning uses fixed rules only (nothing is learned from data), so it cannot leak test information.
"""
import html
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = frozenset(ENGLISH_STOP_WORDS)   # 318 common English words such as "the", "and", "you"
_stemmer = PorterStemmer()

_TAG = re.compile(r"<[^>]+>")                        # HTML tags such as <b> or <#>
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_CURRENCY = re.compile(r"[£$€]\s?\d+([.,]\d+)?")      # £1.50, $ 100
_PHONE = re.compile(r"\d{5,}")                       # phone numbers and short codes with 5+ digits (also when glued to letters)
_NUMBER = re.compile(r"\d+")
_NON_LETTER = re.compile(r"[^a-z\s]")                # punctuation, symbols, emoji
_SPACES = re.compile(r"\s+")


def clean_text(text, keep_special_tokens=True, stem=True):
    """Clean one SMS message and return a string of space-separated tokens.

    Steps: decode HTML entities and remove HTML tags -> lowercase ->
    (optionally) replace URLs, money amounts and phone numbers with placeholder words ->
    remove all remaining numbers and punctuation -> remove stopwords and 1-letter words ->
    (optionally) stem each word with the Porter stemmer.
    """
    text = html.unescape(text)             # '&lt;#&gt;' -> '<#>'
    text = _TAG.sub(" ", text)             # '<#>' -> ' '
    text = text.lower()
    if keep_special_tokens:
        text = _URL.sub(" urltoken ", text)
        text = _CURRENCY.sub(" moneytoken ", text)
        text = _PHONE.sub(" phonetoken ", text)
    else:
        text = _URL.sub(" ", text)
    text = _NUMBER.sub(" ", text)          # remove remaining numbers
    text = _NON_LETTER.sub(" ", text)      # remove punctuation and symbols
    words = [w for w in _SPACES.split(text) if len(w) > 1 and w not in STOPWORDS]
    if stem:
        words = [_stemmer.stem(w) for w in words]
    return " ".join(words)
