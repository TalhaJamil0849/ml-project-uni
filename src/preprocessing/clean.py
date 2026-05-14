"""Text cleaning for Roman Urdu sentiment.

Two variants:
- `clean_light`: lowercase, strip URLs/mentions/hashtags-marker, collapse whitespace.
  Intended for transformer input (XLM-R) — preserves token diversity.
- `clean_aggressive`: clean_light + collapse repeated chars + Roman Urdu spelling
  normalization. Intended for TF-IDF baseline — reduces sparsity.
"""
import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_HASH_RE = re.compile(r"#(\w+)")  # keep the word, drop the '#'
REPEAT_RE = re.compile(r"(.)\1{2,}")  # 3+ identical chars in a row
WS_RE = re.compile(r"\s+")
NON_ALPHANUM_RE = re.compile(r"[^a-z0-9\s]")

# Conservative Roman Urdu spelling normalization (~30 entries).
# Maps common variants to a canonical form. Kept small to avoid over-merging.
NORMALIZATION_MAP = {
    "nhi": "nahi",
    "nai": "nahi",
    "nahin": "nahi",
    "nhin": "nahi",
    "hy": "hai",
    "achha": "acha",
    "accha": "acha",
    "acchaa": "acha",
    "bahut": "bohot",
    "bohat": "bohot",
    "behut": "bohot",
    "kia": "kya",
    "krna": "karna",
    "krta": "karta",
    "krte": "karte",
    "krti": "karti",
    "mra": "mera",
    "mri": "meri",
    "mre": "mere",
    "aj": "aaj",
    "sb": "sab",
    "bs": "bas",
    "hn": "haan",
    "plz": "please",
    "pls": "please",
    "thx": "thanks",
    "yar": "yaar",
    "kb": "kab",
    "jb": "jab",
    "kuchh": "kuch",
    "zindgi": "zindagi",
}


def clean_light(text: str) -> str:
    """Light cleaning for transformer input."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_HASH_RE.sub(r"\1", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def clean_aggressive(text: str) -> str:
    """Aggressive cleaning for TF-IDF: collapses repeated chars and normalizes spelling."""
    text = clean_light(text)
    text = REPEAT_RE.sub(r"\1\1", text)  # 3+ same chars -> 2 (e.g., yaaaar -> yaar)
    text = NON_ALPHANUM_RE.sub(" ", text)  # drop punctuation/emoji
    tokens = [NORMALIZATION_MAP.get(t, t) for t in text.split()]
    return " ".join(tokens)


if __name__ == "__main__":
    samples = [
        "yaaaar yeh biryani BOHATTT achi thi 😍 https://t.co/abc @someone #foodie",
        "nhi yaar mjhe acchaa nhi laga, plz dobara mt bnao",
        "ACHHHHA tha movie, dil khush ho gya",
        "bhai bohat zindgi mushkil hai aajkal aj kal",
    ]
    for s in samples:
        print(f"raw:  {s}")
        print(f"light: {clean_light(s)}")
        print(f"agg:   {clean_aggressive(s)}")
        print()
