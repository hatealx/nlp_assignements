# Assignment 3: Named Entity Recognition (NER)

Use **spaCy** to extract named entities from `maha.txt` (Wikipedia: Maharashtra) and analyze their distribution.

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python assignment_3/ner_extract.py
```

Uses the same spaCy model as Assignment 2.

---

## What is NER?

**Named Entity Recognition (NER)** finds and classifies **real-world names** in text:

| Text fragment | Entity | Label |
|---------------|--------|-------|
| "Mumbai is the capital" | Mumbai | GPE (geo-political entity) |
| "Bombay Stock Exchange" | Bombay Stock Exchange | ORG |
| "Pulakeshin II defeated Harsha" | Pulakeshin II, Harsha | PERSON |
| "1 May 1960" | 1 May 1960 | DATE |

Unlike POS tagging (Assignment 2) which labels **every word's grammar**, NER finds **multi-word names** and assigns them a **category**.

---

## Pipeline diagram

```
maha.txt (raw text)
      |
      v
  nlp(text)  -->  Doc with doc.ents
      |
      v
  for ent in doc.ents:
      ent.text    --> entity string ("Mumbai")
      ent.label_  --> entity type ("GPE")
      |
      v
  Counter(ent.label_ for ent in doc.ents)
      |
      v
  Dashboard:  GPE: 120 times, ORG: 45 times, PERSON: 30 times, ...
      |
      v
  Filter label_ == "PERSON"  -->  unique person names
```

---

## Key spaCy objects

| Object | Attribute | Example |
|--------|-----------|---------|
| `Span` (entity) | `.text` | `"Bombay Stock Exchange"` |
| `Span` | `.label_` | `"ORG"` |
| `doc.ents` | tuple of all entities | all NER results |

---

## Assignment output

1. **Dashboard** — `Counter` tally by entity type with bar chart
2. **Unique PERSON list** — every distinct person name found in `maha.txt`

---

## Common NER labels

| Label | Meaning | Examples in Maharashtra text |
|-------|---------|------------------------------|
| **GPE** | Geo-political entity (country, city, state) | Mumbai, India, Maharashtra |
| **ORG** | Organization | Bombay Stock Exchange, Mughals |
| **PERSON** | Person | Pulakeshin II, Harsha, Amoghavarsha |
| **DATE** | Date | 1 May 1960, 1947 |
| **MONEY** | Money | US$440 billion |
| **PERCENT** | Percentage | 16.47% |
| **LOC** | Location (non-GPE) | Western Ghats |
| **NORP** | Nationality / group | Marathas, Buddhist |
| **FAC** | Facility / building | Ajanta Caves |

---

## Assignment 2 vs Assignment 3

| | Assignment 2 | Assignment 3 |
|---|----------------|--------------|
| Task | POS tagging | Named Entity Recognition |
| Unit | Every token | Multi-word named spans |
| Output | NOUN, VERB, ADJ... | PERSON, ORG, GPE... |
| Question | "What grammar role?" | "What real-world thing is this name?" |

---

## File layout

```
assignment_3/
├── README.md       <- this guide
└── ner_extract.py  <- NER script (commented)
```

Input: `assignment_0/maha.txt`

---

## Glossary

| Term | Meaning |
|------|---------|
| **NER** | Named Entity Recognition |
| **Entity** | A named real-world object (person, place, org) |
| **Span** | spaCy object for a text span (start/end tokens) |
| **label_** | Entity category (GPE, ORG, PERSON, ...) |
| **Counter** | Python tool to count occurrences |
| **GPE** | Geo-Political Entity (countries, cities, states) |
