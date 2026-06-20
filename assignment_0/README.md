# Assignment 0: Web Scraping Engine

## Task 1 — Maharashtra (`maha.txt`)

**Goal:** Scrape full paragraph text from  
[https://en.wikipedia.org/wiki/Maharashtra](https://en.wikipedia.org/wiki/Maharashtra)  
and save it as `maha.txt`.

### Setup

From the project root:

```bash
pip install -r requirements.txt
```

### Run

```bash
python assignment_0/scrape_wikipedia.py
```

After a successful run, `assignment_0/maha.txt` contains the raw paragraph text.

---

## How the scraper works

| Step | What happens |
|------|----------------|
| 1. **HTTP GET** | `requests` downloads the page HTML. A `User-Agent` header is sent so Wikipedia accepts the request. |
| 2. **Parse HTML** | `BeautifulSoup` builds a parse tree from the HTML string. |
| 3. **Find paragraphs** | We search for all `<p>` tags inside `#mw-content-text` (Wikipedia’s main article body). |
| 4. **Extract text** | `get_text(separator=" ", strip=True)` pulls visible text and inserts spaces between inline tags (links, footnotes). Empty paragraphs are skipped. |
| 5. **Save** | Paragraphs are joined with blank lines and written to `maha.txt` as UTF-8 plain text. |

### Why paragraphs only?

The assignment asks for **full paragraph text**. Wikipedia also has infoboxes, tables, and lists (`<ul>`, `<table>`). Paragraphs (`<p>`) are the main prose content and match what later assignments expect as a text corpus.

### Why a User-Agent?

Many sites (including Wikipedia) reject anonymous or default bot requests. A short, honest User-Agent string identifies your script and reduces 403 Forbidden errors.

---

## File layout

```
assignment_0/
├── README.md              ← this documentation
├── scrape_wikipedia.py    ← scraper script (heavily commented)
└── maha.txt               ← output (created after you run the script)
```

---

## Next tasks (same pattern)

When you extend the script for Tasks 2 and 3, reuse `scrape_wikipedia_to_file()` with different URLs and output paths:

| Task | URL | Output file |
|------|-----|-------------|
| 1 | `/wiki/Maharashtra` | `maha.txt` |
| 2 | `/wiki/Friendship` | `friends.txt` |
| 3 | `/wiki/Twice_exceptional` | `2e.txt` |

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'requests'`** — Run `pip install -r requirements.txt`.
- **403 Forbidden** — Check that the `User-Agent` header is set in the script.
- **Empty `maha.txt`** — Wikipedia may have changed its HTML structure; inspect the page source and adjust the `#mw-content-text` selector if needed.
