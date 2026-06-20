"""
Assignment 1 — Task 1: Tokenize text into sentences and words.

Reads friends.txt (scraped Wikipedia text) and uses NLTK to split it into:
    1. Sentences  — complete thoughts ending with . ? or !
    2. Words      — individual tokens within each sentence

Run:
    python assignment_1/tokenize_text.py

NOTE: Do not name this file tokenize.py — that shadows Python's built-in
tokenize module and breaks NLTK imports.

First run downloads small NLTK data files (~1 MB) automatically.
"""

from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# friends.txt was created in Assignment 0 (Wikipedia: Friendship)
FRIENDS_FILE = Path(__file__).resolve().parent.parent / "assignment_0" / "friends.txt"


def ensure_nltk_data() -> None:
    """
    NLTK tokenizers rely on pre-trained data files (not bundled in the pip package).

    - punkt_tab: modern sentence tokenizer for English (NLTK 3.8+)
    - punkt:     older name; kept as fallback for some NLTK versions

    We download them once; NLTK caches them in ~/nltk_data (or %APPDATA%\\nltk_data).
    """
    for resource in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except (LookupError, Exception):
            # Re-download if missing or corrupted (e.g. interrupted download)
            print(f"Downloading NLTK resource: {resource} ...")
            nltk.download(resource, quiet=True)


def load_text(filepath: Path) -> str:
    """Read the raw corpus file as one big string."""
    return filepath.read_text(encoding="utf-8")


def tokenize_sentences(text: str) -> list[str]:
    """
    Split a block of text into a list of sentences.

    Uses NLTK's Punkt sentence tokenizer — a statistical model trained on
    English text. It knows that "Dr. Smith went home." is ONE sentence,
    not three fragments at each period.

    Args:
        text: Raw string (can contain many paragraphs).

    Returns:
        List of sentence strings, in reading order.
    """
    return sent_tokenize(text)


def tokenize_words(sentence: str) -> list[str]:
    """
    Split one sentence into word-level tokens.

    Unlike text.split(), word_tokenize treats punctuation as its own tokens
    so "don't" might become ["do", "n't"] and "friendship," becomes
    ["friendship", ","].

    Args:
        sentence: A single sentence string.

    Returns:
        List of word/punctuation tokens.
    """
    return word_tokenize(sentence)


def tokenize_document(text: str) -> list[list[str]]:
    """
    Full Task 1 pipeline: document → sentences → words per sentence.

    Returns:
        A nested list: [[words in sentence 1], [words in sentence 2], ...]
    """
    sentences = tokenize_sentences(text)
    return [tokenize_words(sentence) for sentence in sentences]


def print_sample(sentences: list[str], words_per_sentence: list[list[str]], n: int = 5) -> None:
    """Show the first n sentences with their word tokens (for learning)."""
    print(f"\n{'=' * 70}")
    print(f" SAMPLE: first {n} sentences and their word tokens")
    print(f"{'=' * 70}\n")

    for i, (sentence, words) in enumerate(zip(sentences, words_per_sentence)):
        if i >= n:
            break
        print(f"Sentence {i + 1}:")
        print(f"  Raw : {sentence}")
        print(f"  Words ({len(words)} tokens): {words}")
        print()


def print_stats(text: str, sentences: list[str], words_per_sentence: list[list[str]]) -> None:
    """Print summary counts so you can see the effect of tokenization."""
    all_words = [word for words in words_per_sentence for word in words]
    unique_words = set(w.lower() for w in all_words if w.isalpha())

    print(f"{'=' * 70}")
    print(" TOKENIZATION STATISTICS")
    print(f"{'=' * 70}")
    print(f"  Characters in file     : {len(text):,}")
    print(f"  Sentences found        : {len(sentences):,}")
    print(f"  Total word tokens      : {len(all_words):,}")
    print(f"  Unique alphabetic words: {len(unique_words):,}")
    print(f"  Avg words per sentence : {len(all_words) / len(sentences):.1f}")
    print()


def compare_naive_split(text: str) -> None:
    """
    Demonstrate WHY we use NLTK instead of str.split().

    Naive splitting breaks on every period — even inside abbreviations
    and citation markers like [ 1 ].
    """
    naive = text.split(". ")
    nltk_sents = sent_tokenize(text)

    print(f"{'=' * 70}")
    print(" WHY NOT JUST text.split('.') ?")
    print(f"{'=' * 70}")
    print(f"  Naive split on '. '  -> {len(naive)} pieces")
    print(f"  NLTK sent_tokenize   -> {len(nltk_sents)} sentences")
    print()
    print("  NLTK groups punctuation intelligently; naive split fragments text.")
    print()


def main() -> None:
    ensure_nltk_data()

    print(f"Loading: {FRIENDS_FILE}")
    text = load_text(FRIENDS_FILE)

    # --- Task 1: tokenize into sentences and words ---
    sentences = tokenize_sentences(text)
    words_per_sentence = tokenize_document(text)

    compare_naive_split(text)
    print_stats(text, sentences, words_per_sentence)
    print_sample(sentences, words_per_sentence, n=5)

    print("Task 1 complete. Next: stop words, punctuation, stemmer, lemmatizer.")


if __name__ == "__main__":
    main()
