# Assignment 1: Text Preprocessing Pipeline

Using **NLTK** to clean and analyze `friends.txt` (Wikipedia article on Friendship).

This README covers **Task 1: Tokenize into sentences and words** and **Task 2: Remove stop words and punctuation.**

---

## Setup

```bash
pip install -r requirements.txt
python assignment_1/tokenize_text.py
```

The first run downloads NLTK data files (`punkt`, `punkt_tab`, `stopwords`) — about 1 MB, cached locally.

---

## What is tokenization?

Before a computer can analyze language, raw text must be broken into **tokens** — smaller meaningful units.

| Level | Example input | Tokens |
|-------|---------------|--------|
| **Document** | entire `friends.txt` | one string |
| **Sentence** | `"Friendship is a relationship of mutual affection."` | one sentence |
| **Word** | same sentence | `["Friendship", "is", "a", "relationship", ...]` |

Tokenization is the **first step** in almost every NLP pipeline. Everything later (stop-word removal, stemming, tagging, NER) operates on tokens, not raw strings.

---

## Why not use Python's built-in `split()`?

### Problem 1: Sentence boundaries

Naive approach:

```python
text.split(". ")   # split on period + space
```

This fails because periods appear in many places that are **not** sentence endings:

| Text fragment | Naive split thinks… | Reality |
|---------------|---------------------|---------|
| `Dr. Smith` | end of sentence | abbreviation |
| `U.S.A.` | multiple breaks | country name |
| `[ 1 ]` after a citation | sometimes breaks oddly | footnote, not a sentence |
| `e.g.,` | fragment | Latin abbreviation mid-sentence |

NLTK's **`sent_tokenize()`** uses the **Punkt** algorithm — a statistical model trained on English. It learns patterns like “a period after a single capitalized letter followed by a space often means abbreviation, not end of sentence.”

### Problem 2: Word boundaries

Naive approach:

```python
sentence.split()   # split on whitespace
```

This keeps punctuation glued to words:

| Naive token | What we actually want |
|-------------|-------------------------|
| `"friendship,"` | `"friendship"` + `","` |
| `"don't"` | `"do"` + `"n't"` (or `"don't"` depending on task) |
| `"(see"` | `"("` + `"see"` |

NLTK's **`word_tokenize()`** uses rules + the Punkt lexicon to separate punctuation cleanly. That matters when you later remove punctuation or count word frequencies.

---

## How NLTK tokenization works (under the hood)

### Sentence tokenization — Punkt

```
Raw text
   │
   ▼
sent_tokenize(text)     ← Punkt model finds . ? ! boundaries
   │
   ▼
["Sentence one.", "Sentence two?", ...]
```

**Punkt** (Kiss & Strunk, 2006) does two things:

1. **Sentence boundary detection** — decides where sentences start and end.
2. **Word tokenization** (internal) — used as part of boundary decisions.

It was trained on large corpora of English, German, and other languages. You don't train it yourself; NLTK ships pre-trained models you download once.

### Word tokenization — `word_tokenize`

```
"Friendship is a relationship."
   │
   ▼
word_tokenize(sentence)
   │
   ▼
['Friendship', 'is', 'a', 'relationship', '.']
```

Steps (simplified):

1. Use Punkt's internal word tokenizer on the string.
2. Apply English-specific rules for contractions, quotes, and dashes.
3. Return a flat list of tokens (words **and** punctuation marks).

---

## Our Task 1 pipeline

```python
text = load_text("friends.txt")           # 1. Read raw corpus

sentences = sent_tokenize(text)           # 2. → list of sentences

words = [word_tokenize(s) for s in sentences]  # 3. → list of word lists
```

Visual flow:

```
friends.txt (raw paragraphs)
        │
        │  sent_tokenize()
        ▼
┌─────────────────────────────────────┐
│ Sentence 1: "Friendship is a ..."   │
│ Sentence 2: "Although there are ..."│
│ Sentence 3: "Sometimes friends ..."  │
│ ...                                 │
└─────────────────────────────────────┘
        │
        │  word_tokenize() on each sentence
        ▼
┌─────────────────────────────────────┐
│ ['Friendship', 'is', 'a', ...]      │
│ ['Although', 'there', 'are', ...]   │
│ ['Sometimes', 'friends', ...]       │
└─────────────────────────────────────┘
```

The function `tokenize_document()` in `tokenize_text.py` returns this nested structure: **sentences → words**.

---

## Key NLTK functions (Task 1)

| Function | Import | Purpose |
|----------|--------|---------|
| `sent_tokenize(text)` | `nltk.tokenize` | String → list of sentences |
| `word_tokenize(sentence)` | `nltk.tokenize` | Sentence → list of word/punct tokens |
| `nltk.download('punkt_tab')` | `nltk` | One-time download of sentence models |

---

## Example output (from `friends.txt`)

**Sentence 1 (raw):**
> Friendship is a relationship of mutual affection between people.

**Word tokens:**
```python
['Friendship', 'is', 'a', 'relationship', 'of', 'mutual', 'affection', 'between', 'people', '.']
```

Notice:

- `"Friendship"` keeps its capital letter (casing preserved for now).
- The period is its own token `' . '`.
- Citation markers like `[ 1 ]` in later sentences become separate tokens — useful when you clean them in Task 2.

---

## File layout

```
assignment_1/
├── README.md       ← this guide
└── tokenize_text.py ← Task 1 script (heavily commented)
```

Input file: `assignment_0/friends.txt`

---

## Task 2: Remove stop words and punctuation

After tokenization, many tokens carry little analytical value. Task 2 filters them out.

### What are stop words?

**Stop words** are extremely common words that appear in almost every sentence but rarely help distinguish *topics* or *meaning*:

| Stop word | Role in sentence |
|-----------|------------------|
| `the` | article |
| `is`, `are`, `was` | verbs (being) |
| `a`, `an` | articles |
| `of`, `in`, `to`, `with` | prepositions |

NLTK ships a standard list of **179 English stop words** via `nltk.corpus.stopwords`.

### How we remove punctuation

Task 1's `word_tokenize()` already separates punctuation into its own tokens:

```python
['Friendship', 'is', 'a', 'relationship', '.']
#                                            ^ punctuation token
```

We drop any token where `token.isalpha()` is `False`. That removes:

- Punctuation: `. , " ( ) [ ]`
- Numbers: `1`, `2` (Wikipedia citation markers)
- Non-word symbols: `` ` ``, `''`

### Our Task 2 pipeline

```python
stop_words = set(stopwords.words("english"))

def clean_tokens(tokens):
    cleaned = []
    for token in tokens:
        if token.isalpha() and token.lower() not in stop_words:
            cleaned.append(token.lower())
    return cleaned
```

Visual flow:

```
['Friendship', 'is', 'a', 'relationship', 'of', 'mutual', 'affection', '.']
        │
        │  drop non-alpha (punctuation, numbers)
        │  drop stop words (is, a, of)
        │  lowercase remaining words
        ▼
['friendship', 'relationship', 'mutual', 'affection']
```

### Example: Sentence 1 before and after

**Before (10 tokens):**
```python
['Friendship', 'is', 'a', 'relationship', 'of', 'mutual', 'affection', 'between', 'people', '.']
```

**After (5 tokens):**
```python
['friendship', 'relationship', 'mutual', 'affection', 'people']
```

Removed: `is`, `a`, `of`, `between`, `.` (stop words and punctuation)

### Key functions (Task 2)

| Function | Purpose |
|----------|---------|
| `get_english_stopwords()` | Load NLTK's 179-word English stop list |
| `clean_tokens(tokens)` | Filter one sentence's tokens |
| `clean_document(words_per_sentence)` | Filter every sentence |

---

## What's next (Task 3)

| Task | Goal | NLTK tools |
|------|------|------------|
| 3 | Stem vs lemma comparison | `PorterStemmer`, `WordNetLemmatizer` |

Task 2 output (cleaned word lists) feeds directly into Task 3.

---

## Glossary

| Term | Meaning |
|------|---------|
| **Token** | A single unit of text (word, punctuation mark, number) |
| **Corpus** | A collection of text (here: one Wikipedia article) |
| **Punkt** | NLTK's pre-trained sentence segmentation model |
| **Stop word** | High-frequency word with little meaning (`the`, `is`, `a`) |
| **Stem** | Crude word root by chopping suffixes — Task 3 |
| **Lemma** | Dictionary form of a word (`running` → `run`) — Task 3 |
