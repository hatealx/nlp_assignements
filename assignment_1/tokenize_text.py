"""
Assignment 1 — Text preprocessing pipeline (Tasks 1, 2 & 3).

Task 1: Tokenize friends.txt into sentences and words.
Task 2: Strip standard English stop words and punctuation.
Task 3: Run filtered words through Porter Stemmer and WordNet Lemmatizer.

Run:
    python assignment_1/tokenize_text.py

NOTE: Do not name this file tokenize.py — that shadows Python's built-in
tokenize module and breaks NLTK imports.

First run downloads small NLTK data files (~1 MB) automatically.
"""

from pathlib import Path

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tag import pos_tag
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
    resources = (
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    )
    for find_path, download_name in resources:
        try:
            nltk.data.find(find_path)
        except (LookupError, Exception):
            print(f"Downloading NLTK resource: {download_name} ...")
            nltk.download(download_name, quiet=True)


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


def get_wordnet_pos(treebank_tag: str) -> str:
    """
    Convert a Penn Treebank POS tag to a WordNet POS tag for lemmatization.

    WordNetLemmatizer needs to know whether a word is a noun, verb, adjective,
    or adverb — the same surface form can lemmatize differently:
        'running' as verb (VBG) -> 'run'
        'running' as noun (NN)  -> 'running'

    Args:
        treebank_tag: Tag from pos_tag(), e.g. 'NN', 'VBD', 'JJ'.

    Returns:
        WordNet POS constant: wordnet.NOUN, VERB, ADJ, or ADV.
    """
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("N"):
        return wordnet.NOUN
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN  # default when tag is unclear


def stem_and_lemmatize_word(
    word: str,
    stemmer: PorterStemmer,
    lemmatizer: WordNetLemmatizer,
    treebank_tag: str,
) -> tuple[str, str, str]:
    """
    Task 3: Apply Porter Stemmer and WordNet Lemmatizer to one cleaned word.

    Args:
        word: Lowercase alphabetic word (from Task 2).
        stemmer: PorterStemmer instance (reused for efficiency).
        lemmatizer: WordNetLemmatizer instance.
        treebank_tag: POS tag from pos_tag() for context-aware lemmatization.

    Returns:
        Tuple of (original, stem, lemma).
    """
    stem = stemmer.stem(word)
    lemma = lemmatizer.lemmatize(word, pos=get_wordnet_pos(treebank_tag))
    return word, stem, lemma


def build_stem_lemma_table(words: list[str]) -> list[tuple[str, str, str]]:
    """
    Task 3: Build stem/lemma comparisons for all unique cleaned words.

    Steps:
        1. Deduplicate and sort words alphabetically.
        2. POS-tag each unique word (helps lemmatizer pick the right dictionary entry).
        3. Run PorterStemmer and WordNetLemmatizer on every word.

    Args:
        words: Flat list of cleaned words from Task 2.

    Returns:
        List of (original, stem, lemma) tuples, sorted by original word.
    """
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    unique_words = sorted(set(words))
    # pos_tag needs a list of tokens; returns [(word, tag), ...]
    tagged_words = pos_tag(unique_words)

    rows: list[tuple[str, str, str]] = []
    for word, tag in tagged_words:
        rows.append(stem_and_lemmatize_word(word, stemmer, lemmatizer, tag))
    return rows


def print_stem_lemma_table(rows: list[tuple[str, str, str]]) -> None:
    """
    Print the assignment output table: [Original Word] -> [Stem] -> [Lemma].

    Shows every unique cleaned word from friends.txt.
    """
    print(f"\n{'=' * 70}")
    print(" TASK 3: STEM vs LEMMA COMPARISON TABLE")
    print(f"{'=' * 70}\n")

    header = f"{'Original Word':<22} {'Stem':<22} {'Lemma':<22}"
    divider = "-" * len(header)
    print(header)
    print(divider)

    for original, stem, lemma in rows:
        print(f"{original:<22} {stem:<22} {lemma:<22}")

    print(divider)
    print(f"Total unique words: {len(rows)}")
    print()


def print_stem_lemma_highlights(rows: list[tuple[str, str, str]], n: int = 20) -> None:
    """
    Show words where stem and lemma differ — best examples for learning.

    These cases illustrate why lemmatization often produces more readable,
    dictionary-valid roots than rule-based stemming.
    """
    # Words where at least stem or lemma differs from original
    interesting = [
        (orig, stem, lemma)
        for orig, stem, lemma in rows
        if stem != orig or lemma != orig
    ]
    # Prioritize rows where stem != lemma (stemmer and lemmatizer disagree)
    disagreements = [(o, s, l) for o, s, l in interesting if s != l]
    sample = disagreements[:n]

    print(f"{'=' * 70}")
    print(f" HIGHLIGHTS: words where Stem != Lemma (first {len(sample)})")
    print(f"{'=' * 70}\n")
    print(f"{'Original Word':<22} {'Stem':<22} {'Lemma':<22}")
    print("-" * 66)
    for original, stem, lemma in sample:
        print(f"{original:<22} {stem:<22} {lemma:<22}")
    print()
    print(f"  Words where stem != lemma: {len(disagreements)} of {len(rows)}")
    print()


def print_stem_lemma_stats(rows: list[tuple[str, str, str]]) -> None:
    """Summary counts for stem vs lemma transformations."""
    stem_changed = sum(1 for o, s, l in rows if s != o)
    lemma_changed = sum(1 for o, s, l in rows if l != o)
    stem_lemma_differ = sum(1 for o, s, l in rows if s != l)

    print(f"{'=' * 70}")
    print(" TASK 3 STATISTICS")
    print(f"{'=' * 70}")
    print(f"  Unique words analyzed      : {len(rows):,}")
    print(f"  Stem differs from original : {stem_changed:,}")
    print(f"  Lemma differs from original: {lemma_changed:,}")
    print(f"  Stem != Lemma              : {stem_lemma_differ:,}")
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

    # --- Task 3: Porter Stemmer and WordNet Lemmatizer ---
    cleaned_words = flatten_tokens(cleaned_per_sentence)
    stem_lemma_rows = build_stem_lemma_table(cleaned_words)

    print_stem_lemma_stats(stem_lemma_rows)
    print_stem_lemma_highlights(stem_lemma_rows)
    print_stem_lemma_table(stem_lemma_rows)

    print("Assignment 1 complete.")


if __name__ == "__main__":
    main()
