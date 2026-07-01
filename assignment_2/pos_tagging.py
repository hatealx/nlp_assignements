"""
Assignment 2: Syntactic Tagging with spaCy (using 2e.txt)

Reads the Twice Exceptional Wikipedia article and uses spaCy's English
model to tag every token with:
    - token.pos_  Universal POS tag  (NOUN, VERB, ADJ, ...)
    - token.tag_  Detailed Penn Treebank tag (NN, VBD, JJ, ...)

Also identifies words used in multiple grammatical roles (lexical ambiguity).

Run:
    python assignment_2/pos_tagging.py

First run downloads the spaCy English model (~15 MB).
"""

from collections import defaultdict
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Token

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# 2e.txt was scraped in Assignment 0 (Wikipedia: Twice exceptional)
TEXT_FILE = Path(__file__).resolve().parent.parent / "assignment_0" / "2e.txt"

# Small English pipeline — good balance of speed and accuracy for learning
SPACY_MODEL = "en_core_web_sm"


def load_spacy_model() -> Language:
    """
    Load spaCy's English model, downloading it on first run if needed.

    spaCy models are separate packages from the spacy library itself.
    en_core_web_sm includes tokenizer, POS tagger, parser, and NER.

    Returns:
        Loaded spaCy Language pipeline.
    """
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        print(f"Downloading spaCy model: {SPACY_MODEL} ...")
        from spacy.cli import download

        download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL)


def load_text(filepath: Path) -> str:
    """Read the raw corpus file as one string."""
    return filepath.read_text(encoding="utf-8")


def parse_text(nlp: Language, text: str) -> Doc:
    """
    Run the full spaCy pipeline on the text.

    A Doc object holds the processed tokens. Each token gets linguistic
    annotations including pos_ (universal) and tag_ (detailed).

    Args:
        nlp: Loaded spaCy model.
        text: Raw string from 2e.txt.

    Returns:
        spaCy Doc with tagged tokens.
    """
    return nlp(text)


def iter_content_tokens(doc: Doc):
    """
    Yield tokens that carry linguistic content.

    Skips pure whitespace. Keeps punctuation since assignment asks to
    loop through all tokens — but we mark punctuation clearly in output.
    """
    for token in doc:
        if token.is_space:
            continue
        yield token


def print_pos_table(doc: Doc) -> None:
    """
    Assignment output: map each token to pos_ and tag_.

    Universal POS (pos_)  — coarse category shared across languages (UD tagset)
    Detailed tag (tag_)   — fine-grained English-specific tag (Penn Treebank)
    """
    print(f"\n{'=' * 72}")
    print(" TOKEN POS TAGGING TABLE")
    print(f"{'=' * 72}\n")

    header = f"{'Token':<22} {'pos_ (Universal)':<18} {'tag_ (Detailed)':<18}"
    print(header)
    print("-" * len(header))

    for token in iter_content_tokens(doc):
        print(f"{token.text:<22} {token.pos_:<18} {token.tag_:<18}")

    token_count = sum(1 for _ in iter_content_tokens(doc))
    print("-" * len(header))
    print(f"Total tokens: {token_count}")
    print()


def pos_tag_reference() -> None:
    """Print a quick reference for common pos_ and tag_ values."""
    print(f"{'=' * 72}")
    print(" QUICK REFERENCE: pos_ vs tag_")
    print(f"{'=' * 72}")
    print("""
  pos_ (Universal)     tag_ (Detailed)     Meaning
  ----------------     ---------------     -------
  NOUN                 NN, NNS, NNP        noun (common, plural, proper)
  VERB                 VB, VBD, VBG, VBN   verb (base, past, -ing, past participle)
  ADJ                  JJ, JJR, JJS        adjective (base, comparative, superlative)
  ADV                  RB, RBR, RBS        adverb
  ADP                  IN                  preposition / subordinating conjunction
  DET                  DT                  determiner (the, a, this)
  PRON                 PRP, WP             pronoun
  CCONJ                CC                  coordinating conjunction (and, but)
  AUX                  MD, VBZ             auxiliary verb (is, have, will)
  PUNCT                . ,                 punctuation
""")


def collect_pos_variations(doc: Doc) -> dict[str, dict[str, list[str]]]:
    """
    Find lexically ambiguous words: same word form, different POS tags.

    Lexical ambiguity = one word spelling maps to multiple meanings/roles.
    Context (surrounding words) tells the tagger which role applies.

    Example: "like" can be VERB ("I like school") or ADP ("like those gifted").

    Returns:
        Dict mapping lowercase word -> {pos_tag -> [example contexts]}
    """
    # word -> pos_ -> list of short context snippets
    variations: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for token in doc:
        if not token.is_alpha:
            continue

        word = token.text.lower()
        pos = token.pos_

        # Grab a short window of surrounding words for context
        start = max(token.i - 4, 0)
        end = min(token.i + 5, len(doc))
        context = doc[start:end].text.replace("\n", " ")

        snippets = variations[word][pos]
        if len(snippets) < 2:  # keep up to 2 examples per POS
            snippets.append(context)

    # Keep only words tagged with more than one POS category
    ambiguous = {
        word: pos_map
        for word, pos_map in variations.items()
        if len(pos_map) > 1
    }
    return ambiguous


def print_ambiguity_report(doc: Doc, ambiguous: dict[str, dict[str, list[str]]]) -> None:
    """
    Identify contextual areas where lexical ambiguity matters.

    When the same word appears as NOUN in one sentence and VERB in another,
    the tagger uses context to disambiguate — or may struggle on borderline cases.
    """
    print(f"{'=' * 72}")
    print(" LEXICAL AMBIGUITY REPORT")
    print(f"{'=' * 72}\n")
    print(
        "These words appear with MORE THAN ONE pos_ tag in 2e.txt.\n"
        "Same spelling, different grammatical role — context decides the tag.\n"
    )

    if not ambiguous:
        print("  No ambiguous words found.")
        return

    # Sort by number of different POS tags (most ambiguous first)
    sorted_words = sorted(ambiguous.items(), key=lambda x: len(x[1]), reverse=True)

    for word, pos_map in sorted_words:
        tags = ", ".join(sorted(pos_map.keys()))
        print(f"  '{word}'  ->  POS tags used: {tags}")
        for pos, examples in sorted(pos_map.items()):
            for example in examples:
                print(f"      [{pos}]  ...{example}...")
        print()

    print(f"Total ambiguous word forms: {len(ambiguous)}")
    print()


def print_ambiguity_highlights() -> None:
    """
    Explain common ambiguity patterns relevant to this assignment.

    These are classic cases where POS taggers rely on sentence context.
    """
    print(f"{'=' * 72}")
    print(" COMMON AMBIGUITY PATTERNS TO WATCH FOR")
    print(f"{'=' * 72}")
    print("""
  Word      Possible roles              Why context matters
  --------  --------------------------  ---------------------------------
  like      VERB vs ADP                 "they like school" vs "like those"
  learning  NOUN vs VERB                "learning disabilities" vs "are learning"
  work      NOUN vs VERB                "hard work" vs "children work hard"
  present   ADJ vs VERB vs NOUN         "present difficulties" vs "may present"
  close     ADJ vs VERB vs NOUN         "close friends" vs "close the gap"
  gifted    ADJ vs VERB (past)          "gifted children" vs "has been gifted"

  When pos_ differs for the same word, the model used surrounding words
  (syntax + statistical patterns) to pick the most likely role.
""")


def print_pos_summary(doc: Doc) -> None:
    """Count how many tokens fall into each Universal POS category."""
    from collections import Counter

    counts = Counter(token.pos_ for token in iter_content_tokens(doc))

    print(f"{'=' * 72}")
    print(" POS CATEGORY SUMMARY")
    print(f"{'=' * 72}\n")
    for pos, count in counts.most_common():
        print(f"  {pos:<12} {count:>5} tokens")
    print()


def main() -> None:
    nlp = load_spacy_model()

    print(f"Loading: {TEXT_FILE}")
    text = load_text(TEXT_FILE)

    print("Parsing with spaCy ...")
    doc = parse_text(nlp, text)

    pos_tag_reference()
    print_pos_summary(doc)
    print_pos_table(doc)
    print_ambiguity_highlights()

    ambiguous = collect_pos_variations(doc)
    print_ambiguity_report(doc, ambiguous)

    print("Assignment 2 complete.")


if __name__ == "__main__":
    main()
