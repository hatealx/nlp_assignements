# Assignment 0: Web Scraping Engine

Scrape full paragraph text from Wikipedia pages and save raw text to `.txt` files.

## Setup

From the project root:

```bash
pip install -r requirements.txt
```

## Usage

The main function takes **two arguments only**: a URL and an output file name.

### Scrape one page (command line)

```bash
python assignment_0/scrape_wikipedia.py <url> <filename>
```

Examples:

```bash
python assignment_0/scrape_wikipedia.py https://en.wikipedia.org/wiki/Maharashtra maha.txt
python assignment_0/scrape_wikipedia.py https://en.wikipedia.org/wiki/Friendship friends.txt
python assignment_0/scrape_wikipedia.py https://en.wikipedia.org/wiki/Twice_exceptional 2e.txt
```

### Scrape all three Assignment 0 pages at once

```bash
python assignment_0/scrape_wikipedia.py
```

This creates `maha.txt`, `friends.txt`, and `2e.txt` in the `assignment_0/` folder.

### Call from Python code

```python
from scrape_wikipedia import scrape_wikipedia_to_file

scrape_wikipedia_to_file("https://en.wikipedia.org/wiki/Maharashtra", "maha.txt")
scrape_wikipedia_to_file("https://en.wikipedia.org/wiki/Friendship", "friends.txt")
scrape_wikipedia_to_file("https://en.wikipedia.org/wiki/Twice_exceptional", "2e.txt")
```

---

## How the scraper works

| Step | What happens |
|------|----------------|
| 1. **HTTP GET** | `requests` downloads the page HTML. A `User-Agent` header is sent so Wikipedia accepts the request. |
| 2. **Parse HTML** | `BeautifulSoup` builds a parse tree from the HTML string. |
| 3. **Find paragraphs** | We search for all `<p>` tags inside `#mw-content-text` (Wikipedia’s main article body). |
| 4. **Extract text** | `get_text(separator=" ", strip=True)` pulls visible text and inserts spaces between inline tags (links, footnotes). Empty paragraphs are skipped. |
| 5. **Save** | Paragraphs are joined with blank lines and written to the given filename as UTF-8 plain text. |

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
├── maha.txt               ← Maharashtra output
├── friends.txt            ← Friendship output
└── 2e.txt                 ← Twice exceptional output
```

---

## Assignment 0 pages

| Task | URL | Output file |
|------|-----|-------------|
| 1 | [Maharashtra](https://en.wikipedia.org/wiki/Maharashtra) | `maha.txt` |
| 2 | [Friendship](https://en.wikipedia.org/wiki/Friendship) | `friends.txt` |
| 3 | [Twice exceptional](https://en.wikipedia.org/wiki/Twice_exceptional) | `2e.txt` |

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'requests'`** — Run `pip install -r requirements.txt`.
- **403 Forbidden** — Check that the `User-Agent` header is set in the script.
- **Empty output file** — Wikipedia may have changed its HTML structure; inspect the page source and adjust the `#mw-content-text` selector if needed.
