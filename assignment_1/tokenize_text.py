"""
Assignment 1 — Text preprocessing pipeline (Tasks 1 & 2).

Task 1: Tokenize friends.txt into sentences and words.
Task 2: Strip standard English stop words and punctuation.

Run:
    python assignment_1/tokenize_text.py

NOTE: Do not name this file tokenize.py — that shadows Python's built-in
tokenize module and breaks NLTK imports.

First run downloads small NLTK data files (~1 MB) automatically.
"""

from pathlib import Path

import nltk
from nltk.corpus import stopwords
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
    for resource in ("punkt_tab", "punkt", "stopwords"):
        try:
            if resource == "stopwords":
                nltk.data.find(f"corpora/{resource}")
            else:
                nltk.data.find(f"tokenizers/{resource}")
        except (LookupError, Exception):
            # Re-download if missing or corrupted (e.g. interrupted download)
            print(f"Downloading NLTK resource: {resource} ...")
            nltk.download(resource, quiet=True)


def get_english_stopwords() -> set[str]:
    """
    Return NLTK's built-in list of standard English stop words.

    Stop words are very common words (the, is, a, of, ...) that carry little
    unique meaning. Removing them reduces noise before stemming/lemmatization.

    Returns:
        Set of lowercase stop words, e.g. {'the', 'is', 'a', 'of', ...}
    """
    return set(stopwords.words("english"))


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


def clean_tokens(tokens: list[str], stop_words: set[str] | None = None) -> list[str]:
    """
    Task 2: Remove punctuation and standard English stop words from one token list.

    Filtering rules (applied in order):
        1. Drop tokens that are not purely alphabetic  -> removes punctuation,
           numbers, citation brackets like '[', '1', ']'
        2. Lowercase remaining words                   -> 'Friendship' -> 'friendship'
        3. Drop words in the English stop-word list    -> removes 'is', 'a', 'the', ...

    Args:
        tokens: Word tokens from word_tokenize() (may include punctuation).
        stop_words: Set of stop words to remove. Defaults to NLTK English list.

    Returns:
        Cleaned list of lowercase alphabetic words only.

    Example:
        >>> clean_tokens(['Friendship', 'is', 'a', 'relationship', '.'])
        ['friendship', 'relationship']
    """
    if stop_words is None:
        stop_words = get_english_stopwords()

    cleaned: list[str] = []
    for token in tokens:
        # isalpha() is True only for letters — filters out '.', ',', '[', '1', etc.
        if token.isalpha() and token.lower() not in stop_words:
            cleaned.append(token.lower())
    return cleaned


def clean_document(words_per_sentence: list[list[str]]) -> list[list[str]]:
    """
    Task 2: Apply stop-word and punctuation removal to every sentence.

    Args:
        words_per_sentence: Output of tokenize_document() from Task 1.

    Returns:
        Same nested structure, but each inner list contains cleaned words only.
    """
    return [clean_tokens(words) for words in words_per_sentence]


def flatten_tokens(words_per_sentence: list[list[str]]) -> list[str]:
    """Flatten nested token lists into one list (useful for counting)."""
    return [word for words in words_per_sentence for word in words]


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


def print_cleaning_sample(
    words_per_sentence: list[list[str]],
    cleaned_per_sentence: list[list[str]],
    n: int = 5,
) -> None:
    """Show before/after cleaning for the first n sentences."""
    print(f"\n{'=' * 70}")
    print(f" TASK 2 SAMPLE: stop words & punctuation removed (first {n} sentences)")
    print(f"{'=' * 70}\n")

    for i, (before, after) in enumerate(zip(words_per_sentence, cleaned_per_sentence)):
        if i >= n:
            break
        removed = len(before) - len(after)
        print(f"Sentence {i + 1}:")
        print(f"  Before ({len(before)} tokens): {before}")
        print(f"  After  ({len(after)} tokens): {after}")
        print(f"  Removed: {removed} tokens")
        print()


def print_cleaning_stats(
    words_per_sentence: list[list[str]],
    cleaned_per_sentence: list[list[str]],
) -> None:
    """Print how many tokens were removed by stop-word/punctuation filtering."""
    before_all = flatten_tokens(words_per_sentence)
    after_all = flatten_tokens(cleaned_per_sentence)
    stop_words = get_english_stopwords()

    # Count what got removed and why
    removed_punct_or_number = sum(
        1 for t in before_all if not t.isalpha()
    )
    removed_stopwords = sum(
        1 for t in before_all if t.isalpha() and t.lower() in stop_words
    )

    print(f"{'=' * 70}")
    print(" TASK 2 CLEANING STATISTICS")
    print(f"{'=' * 70}")
    print(f"  Tokens before cleaning     : {len(before_all):,}")
    print(f"  Tokens after cleaning      : {len(after_all):,}")
    print(f"  Total tokens removed       : {len(before_all) - len(after_all):,}")
    print(f"    - punctuation / numbers  : {removed_punct_or_number:,}")
    print(f"    - stop words             : {removed_stopwords:,}")
    print(f"  Unique words after cleaning: {len(set(after_all)):,}")
    print(f"  English stop words used    : {len(stop_words)}")
    print()


def print_stopword_examples(words_per_sentence: list[list[str]], n: int = 15) -> None:
    """Show a sample of stop words actually found in our corpus."""
    stop_words = get_english_stopwords()
    before_all = flatten_tokens(words_per_sentence)

    found = sorted({t.lower() for t in before_all if t.isalpha() and t.lower() in stop_words})
    sample = found[:n]

    print(f"{'=' * 70}")
    print(" STOP WORDS FOUND IN friends.txt (sample)")
    print(f"{'=' * 70}")
    print(f"  {', '.join(sample)}")
    if len(found) > n:
        print(f"  ... and {len(found) - n} more")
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
    print_sample(sentences, words_per_sentence, n=3)

    # --- Task 2: strip stop words and punctuation ---
    cleaned_per_sentence = clean_document(words_per_sentence)

    print_stopword_examples(words_per_sentence)
    print_cleaning_stats(words_per_sentence, cleaned_per_sentence)
    print_cleaning_sample(words_per_sentence, cleaned_per_sentence, n=3)

    print("Tasks 1 & 2 complete. Next: Porter Stemmer and WordNet Lemmatizer.")


if __name__ == "__main__":
    main()
