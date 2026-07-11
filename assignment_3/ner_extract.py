"""
Assignment 3: Named Entity Recognition (NER) with spaCy (using maha.txt)

Reads the Maharashtra Wikipedia article and extracts named entities using
spaCy's built-in NER component. Outputs:
    1. Counter dashboard of entity type frequencies (ORG, PERSON, GPE, ...)
    2. All unique entities labeled as PERSON

Run:
    python assignment_3/ner_extract.py

Requires: en_core_web_sm (same model as Assignment 2)
"""

from collections import Counter
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# maha.txt was scraped in Assignment 0 (Wikipedia: Maharashtra)
TEXT_FILE = Path(__file__).resolve().parent.parent / "assignment_0" / "maha.txt"

SPACY_MODEL = "en_core_web_sm"


def load_spacy_model() -> Language:
    """Load spaCy English model, downloading on first run if needed."""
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
    Run spaCy pipeline on the text.

    The NER component adds doc.ents — a tuple of Span objects, each
    representing one named entity (e.g. "Mumbai" as GPE).
    """
    return nlp(text)


def extract_entities(doc: Doc) -> list[Span]:
    """
    Return all named entities found in the document.

    Each Span has:
        .text     — entity string  ("Mumbai", "Bombay Stock Exchange")
        .label_   — entity type    ("GPE", "ORG", "PERSON", ...)
        .start    — token index where entity begins
        .end      — token index where entity ends (exclusive)
    """
    return list(doc.ents)


def count_entity_types(entities: list[Span]) -> Counter:
    """
    Build a Counter of entity type frequencies.

    Counts every entity mention (not unique names).
    Example: if "Mumbai" appears 15 times as GPE, GPE count += 15 each time.

    Returns:
        Counter like Counter({'GPE': 120, 'ORG': 45, 'PERSON': 30, ...})
    """
    return Counter(ent.label_ for ent in entities)


def get_unique_persons(entities: list[Span]) -> list[str]:
    """
    Return sorted unique entity texts labeled as PERSON.

    Uses case-insensitive deduplication but keeps the first-seen spelling.
    """
    seen: set[str] = set()
    unique: list[str] = []

    for ent in entities:
        if ent.label_ != "PERSON":
            continue
        key = ent.text.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(ent.text.strip())

    return sorted(unique, key=str.lower)


def print_entity_dashboard(type_counts: Counter) -> None:
    """
    Print assignment dashboard: ORG: X times, PERSON: Y times, GPE: Z times.

    Sorted by count (highest first) with a simple bar for visual tally.
    """
    total = sum(type_counts.values())

    print(f"\n{'=' * 60}")
    print(" NER DASHBOARD — Entity Type Frequency")
    print(f"{'=' * 60}\n")
    print(f"  Total entity mentions: {total}\n")

    if not type_counts:
        print("  No entities found.")
        return

    max_count = type_counts.most_common(1)[0][1]
    bar_width = 30

    for label, count in type_counts.most_common():
        # Scale bar length relative to the most frequent type
        bar_len = int((count / max_count) * bar_width) if max_count else 0
        bar = "#" * bar_len
        print(f"  {label:<12} {count:>5} times   {bar}")

    print()


def print_entity_type_reference() -> None:
    """Quick reference for common spaCy NER labels."""
    print(f"{'=' * 60}")
    print(" COMMON NER LABELS (spaCy en_core_web_sm)")
    print(f"{'=' * 60}")
    print("""
  Label     Meaning                          Example from maha.txt
  --------  -------------------------------  ---------------------
  PERSON    People                           Pulakeshin II, Harsha
  ORG       Organizations                    Bombay Stock Exchange
  GPE       Countries, cities, states        Mumbai, Maharashtra, India
  DATE      Dates                            1 May 1960
  MONEY     Monetary values                  US$440 billion
  PERCENT   Percentages                      16.47%
  LOC       Non-GPE locations                Western Ghats
  NORP      Nationalities, groups            Marathas, Buddhist
  EVENT     Named events                     (if found)
  FAC       Buildings, airports              Ajanta Caves
""")


def print_sample_entities(entities: list[Span], n: int = 15) -> None:
    """Show sample extracted entities for learning."""
    print(f"{'=' * 60}")
    print(f" SAMPLE ENTITIES (first {n})")
    print(f"{'=' * 60}\n")
    print(f"  {'Entity Text':<35} {'Label':<10}")
    print(f"  {'-' * 35} {'-' * 10}")

    for ent in entities[:n]:
        print(f"  {ent.text:<35} {ent.label_:<10}")
    print()


def print_unique_persons(persons: list[str]) -> None:
    """Print all unique PERSON entities as required by the assignment."""
    print(f"{'=' * 60}")
    print(" UNIQUE PERSON ENTITIES")
    print(f"{'=' * 60}\n")
    print(f"  Total unique persons: {len(persons)}\n")

    for i, name in enumerate(persons, start=1):
        print(f"  {i:>3}. {name}")
    print()


def main() -> None:
    nlp = load_spacy_model()

    print(f"Loading: {TEXT_FILE}")
    text = load_text(TEXT_FILE)

    print("Extracting named entities with spaCy NER ...")
    doc = parse_text(nlp, text)
    entities = extract_entities(doc)

    print_entity_type_reference()
    print_sample_entities(entities)

    type_counts = count_entity_types(entities)
    print_entity_dashboard(type_counts)

    unique_persons = get_unique_persons(entities)
    print_unique_persons(unique_persons)

    print("Assignment 3 complete.")


if __name__ == "__main__":
    main()
