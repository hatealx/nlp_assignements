"""
Assignment 0 — Task 1: Scrape Wikipedia paragraph text.

This script downloads the Maharashtra Wikipedia page, extracts all
paragraph (<p>) text, and saves the raw text to maha.txt.

Dependencies:
    - requests   → HTTP client to fetch the web page
    - BeautifulSoup (bs4) → HTML parser to locate paragraph tags
"""

from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Wikipedia URL for Maharashtra (Assignment 0, Task 1)
MAHARASHTRA_URL = "https://en.wikipedia.org/wiki/Maharashtra"

# Output file lives next to this script so paths stay predictable
OUTPUT_FILE = Path(__file__).resolve().parent / "maha.txt"

# Wikipedia blocks requests without a descriptive User-Agent header.
# Always identify your bot politely when scraping.
HEADERS = {
    "User-Agent": (
        "NLP-Assignments-Bot/1.0 "
        "(Educational project; contact: student@example.com)"
    )
}


def fetch_html(url: str) -> str:
    """
    Download a web page and return its HTML as a string.

    Args:
        url: Full URL to fetch (e.g. a Wikipedia article).

    Returns:
        Raw HTML content of the page.

    Raises:
        requests.HTTPError: If the server returns 4xx/5xx status.
    """
    # timeout=30 prevents the script from hanging on slow networks
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()  # raise an error for bad status codes
    return response.text


def extract_paragraphs(html: str) -> list[str]:
    """
    Parse HTML and collect text from every <p> (paragraph) tag.

    Wikipedia articles are structured with many <p> tags inside a
    <div id="mw-content-text"> container. We skip empty paragraphs
    and navigation boilerplate that sometimes appears in <p> tags.

    Args:
        html: Raw HTML string from the fetched page.

    Returns:
        List of non-empty paragraph strings, in document order.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Optional: limit search to the main article body (avoids footer/nav noise)
    content_div = soup.find("div", id="mw-content-text")
    search_root = content_div if content_div else soup

    paragraphs: list[str] = []
    for p_tag in search_root.find_all("p"):
        # separator=" " inserts a space between inline tags (<a>, <sup>, etc.)
        # so "Maharashtra[a]is a <a>state</a>" becomes readable plain text
        text = p_tag.get_text(separator=" ", strip=True)
        # Collapse any double spaces left after joining inline elements
        text = " ".join(text.split())
        if text:
            paragraphs.append(text)

    return paragraphs


def save_paragraphs(paragraphs: list[str], output_path: Path) -> None:
    """
    Write paragraphs to a plain-text file, one paragraph per block
    separated by a blank line (readable raw corpus for later NLP tasks).

    Args:
        paragraphs: List of paragraph strings to save.
        output_path: Destination .txt file path.
    """
    # Join with double newline so each paragraph is visually distinct
    body = "\n\n".join(paragraphs)
    output_path.write_text(body, encoding="utf-8")


def scrape_wikipedia_to_file(url: str, output_path: Path) -> int:
    """
    End-to-end pipeline: fetch → parse paragraphs → save to disk.

    Args:
        url: Wikipedia (or similar) page URL.
        output_path: Where to write the extracted text.

    Returns:
        Number of paragraphs written.
    """
    print(f"Fetching: {url}")
    html = fetch_html(url)

    print("Extracting paragraph text...")
    paragraphs = extract_paragraphs(html)

    print(f"Saving {len(paragraphs)} paragraphs to {output_path}")
    save_paragraphs(paragraphs, output_path)

    return len(paragraphs)


def main() -> None:
    """Run Task 1: Maharashtra → maha.txt"""
    count = scrape_wikipedia_to_file(MAHARASHTRA_URL, OUTPUT_FILE)
    print(f"Done. Wrote {count} paragraphs to {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
