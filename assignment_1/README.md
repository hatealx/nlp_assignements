# Assignment 1: Text Preprocessing Pipeline

Using **NLTK** to clean and analyze `friends.txt` (Wikipedia article on Friendship).

This README covers the full Assignment 1 pipeline: **tokenization**, **stop-word removal**, and **stemming vs lemmatization**.

---

## Setup

```bash
pip install -r requirements.txt
python assignment_1/tokenize_text.py
```

The first run downloads NLTK data files (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`) — cached locally after download.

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

## Task 3: Porter Stemmer vs WordNet Lemmatizer

After cleaning, words still appear in different **inflected forms** — plurals, verb tenses, adjective comparatives. Task 3 normalizes them to a base form using two different approaches.

### Porter Stemmer (rule-based)

The **Porter Stemmer** applies a fixed list of suffix-stripping rules:

```
studies   -> studi      (chops -ies)
friendships -> friendship (chops -s)
university -> univers    (chops -ity)
```

It is **fast** and **simple**, but it blindly cuts suffixes without checking whether the result is a real English word. `studi` and `univers` are not valid dictionary entries.

### WordNet Lemmatizer (dictionary-based)

The **WordNet Lemmatizer** looks up words in the **WordNet** lexical database — a large English dictionary with morphological links between word forms.

```
studies   -> study       (verb/noun dictionary form)
friendships -> friendship
university -> university  (already a base form — no change)
```

It needs a **part-of-speech (POS) hint** because the same spelling can lemmatize differently:

| Word | POS | Lemma |
|------|-----|-------|
| `running` | verb | `run` |
| `running` | noun | `running` |

We use NLTK's `pos_tag()` to guess each word's POS before lemmatizing.

### Our Task 3 pipeline

```python
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

for word, tag in pos_tag(unique_words):
    stem  = stemmer.stem(word)
    lemma = lemmatizer.lemmatize(word, pos=get_wordnet_pos(tag))
```

### Output table format

```
Original Word          Stem                   Lemma
------------------------------------------------------------------
abilities              abil                   ability
academic               academ                 academic
studies                studi                  study
supportive             support                supportive
```

The script prints:

1. **Statistics** — how many words changed under each method
2. **Highlights** — words where stem and lemma disagree (best learning examples)
3. **Full table** — every unique cleaned word with `[Original] -> [Stem] -> [Lemma]`

### Why lemmas preserve morphological root integrity better than stems

**Morphological root integrity** means the normalized form is a **valid, meaningful base word** that humans and dictionaries recognize — not a truncated fragment.

| Criterion | Porter Stem | WordNet Lemma |
|-----------|-------------|---------------|
| Method | Rule-based suffix chopping | Dictionary lookup + morphology |
| Output validity | Often produces non-words (`studi`, `gener`, `capabl`) | Always a real dictionary word (`study`, `general`, `capable`) |
| POS awareness | No — treats every word the same | Yes — uses noun/verb/adjective/adverb context |
| Irregular forms | Fails on irregulars (`better` -> `better`) | Handles irregulars with POS (`better` adj -> `good`) |
| Over-stemming | Can merge unrelated words to same stem | Keeps distinct lemmas separate when meanings differ |

**Stems** optimize for **compression** — reducing token variety quickly for bag-of-words models, at the cost of readability and accuracy.

**Lemmas** optimize for **lexical accuracy** — each output maps to a WordNet synset (a meaning cluster). That makes lemmas better for search, question answering, and any task where the result must be a word a person would recognize.

**Example from `friends.txt`:**

| Original | Stem (Porter) | Lemma (WordNet) | Problem with stem |
|----------|---------------|-----------------|-------------------|
| `abilities` | `abil` | `ability` | `abil` is not a word |
| `studies` | `studi` | `study` | `studi` is not a word |
| `generally` | `gener` | `generally` | `gener` could wrongly match unrelated tokens |

For Assignment 1's comparative table, look at rows where **Stem != Lemma** — those are the clearest evidence that lemmatization preserves real morphological roots while stemming does not.

### Key functions (Task 3)

| Function | Purpose |
|----------|---------|
| `get_wordnet_pos(tag)` | Map POS tag to WordNet category |
| `stem_and_lemmatize_word(...)` | Stem + lemmatize one word |
| `build_stem_lemma_table(words)` | Process all unique cleaned words |
| `print_stem_lemma_table(rows)` | Print the assignment comparison table |

---

## Glossary

| Term | Meaning |
|------|---------|
| **Token** | A single unit of text (word, punctuation mark, number) |
| **Corpus** | A collection of text (here: one Wikipedia article) |
| **Punkt** | NLTK's pre-trained sentence segmentation model |
| **Stop word** | High-frequency word with little meaning (`the`, `is`, `a`) |
| **Stem** | Crude word root by chopping suffixes (Porter Stemmer) |
| **Lemma** | Dictionary form of a word (`studies` -> `study`) |
| **WordNet** | NLTK's lexical database linking words to meanings |
| **POS tag** | Grammatical category label (noun, verb, adjective, ...) |
