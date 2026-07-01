# Assignment 2: Syntactic Tagging (POS Tagging)

Use **spaCy** to tag grammatical categories in `2e.txt` (Wikipedia: Twice exceptional).

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python assignment_2/pos_tagging.py
```

The script auto-downloads the model on first run if missing.

---

## What is syntactic tagging?

**Syntactic tagging** (also called **POS tagging** — Part-of-Speech tagging) labels each word with its **grammatical role** in a sentence.

| Token | pos_ (Universal) | tag_ (Detailed) | Role |
|-------|------------------|-----------------|------|
| `gifted` | ADJ | JJ | adjective |
| `children` | NOUN | NNS | plural noun |
| `learn` | VERB | VBP | verb, present |
| `quickly` | ADV | RB | adverb |
| `the` | DET | DT | determiner |

This is a core step in NLP — search engines, parsers, and NER pipelines often depend on POS tags.

---

## pos_ vs tag_

spaCy gives **two** tag layers:

| Attribute | Name | Example | Purpose |
|-----------|------|---------|---------|
| `token.pos_` | **Universal POS** | NOUN, VERB, ADJ | Simple, cross-language categories |
| `token.tag_` | **Detailed tag** | NNS, VBD, JJ | Fine-grained English (Penn Treebank) |

**Example:** `studies`
- `pos_` = `VERB` or `NOUN` (depending on context)
- `tag_` = `NNS` (noun plural) or `VBZ` (verb 3rd person)

Universal tags are easier to learn; detailed tags give more precision.

---

## Pipeline diagram

```
2e.txt (raw text)
      |
      v
  spacy.load("en_core_web_sm")
      |
      v
  nlp(text)  -->  Doc object
      |
      v
  for token in doc:
      token.text    # the word
      token.pos_    # Universal POS
      token.tag_    # Detailed tag
      |
      v
  Ambiguity report (same word, different pos_ in context)
```

---

## Lexical ambiguity

**Lexical ambiguity** = one word spelling, multiple meanings/grammatical roles.

The tagger must use **context** (surrounding words) to decide:

| Word | Sentence A | Tag A | Sentence B | Tag B |
|------|------------|-------|------------|-------|
| `like` | "children **like** school" | VERB | "**like** those gifted" | ADP |
| `work` | "hard **work**" | NOUN | "students **work** hard" | VERB |
| `learning` | "**learning** disabilities" | NOUN | "are **learning**" | VERB |

When the model "trips up," it usually means:
1. The word is genuinely ambiguous and context is weak, or
2. The sentence structure is unusual (Wikipedia academic prose)

Our script finds words in `2e.txt` tagged with **more than one** `pos_` value and shows example contexts.

---

## Key spaCy objects

| Object | What it is |
|--------|------------|
| `nlp` | Loaded language pipeline (model) |
| `Doc` | Processed document — sequence of tokens |
| `Token` | One word/punctuation with `.text`, `.pos_`, `.tag_` |

---

## File layout

```
assignment_2/
├── README.md        <- this guide
└── pos_tagging.py   <- POS tagging script (commented)
```

Input: `assignment_0/2e.txt`

---

## Glossary

| Term | Meaning |
|------|---------|
| **POS tagging** | Labeling words with grammatical categories |
| **Universal POS (UPOS)** | Coarse tagset (`NOUN`, `VERB`, ...) |
| **Penn Treebank tag** | Detailed English tagset (`NN`, `VBD`, ...) |
| **Lexical ambiguity** | One word form, multiple possible roles/meanings |
| **Syntax** | Rules of sentence structure |
| **Token** | One unit in a spaCy Doc |
| **Doc** | spaCy's processed text container |
