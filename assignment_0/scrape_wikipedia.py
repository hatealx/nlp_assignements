"""
Assignment 0: Scrape Wikipedia paragraph text to a plain-text file.

Usage (command line):
    python scrape_wikipedia.py <url> <filename>

Examples:
    python scrape_wikipedia.py https://en.wikipedia.org/wiki/Maharashtra maha.txt
    python scrape_wikipedia.py https://en.wikipedia.org/wiki/Friendship friends.txt

Usage (from another Python script):
    from scrape_wikipedia import scrape_wikipedia_to_file
    scrape_wikipedia_to_file("https://en.wikipedia.org/wiki/Maharashtra", "maha.txt")

Dependencies:
    - requests   → HTTP client to fetch the web page
    - BeautifulSoup (bs4) → HTML parser to locate paragraph tags
"""

import argparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# Folder where this script lives; output .txt files are saved here by default
SCRIPT_DIR = Path(__file__).resolve().parent

# Wikipedia blocks requests without a descriptive User-Agent header.
# Always identify your bot politely when scraping.
HEADERS = {
    "User-Agent": (
        "NLP-Assignments-Bot/1.0 "
        "(Educational project; contact: student@example.com)"
    )
}

# All three pages required for Assignment 0 (used when you run with no arguments)
ASSIGNMENT_PAGES = [
    ("https://en.wikipedia.org/wiki/Maharashtra", "maha.txt"),
    ("https://en.wikipedia.org/wiki/Friendship", "friends.txt"),
    ("https://en.wikipedia.org/wiki/Twice_exceptional", "2e.txt"),
]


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

    # Limit search to the main article body (avoids footer/nav noise)
    content_div = soup.find("div", id="mw-content-text")
    search_root = content_div if content_div else soup

    paragraphs: list[str] = []
    for p_tag in search_root.find_all("p"):
        # separator=" " inserts a space between inline tags (<a>, <sup>, etc.)
        # so linked words do not get glued together when tags are removed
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


def scrape_wikipedia_to_file(url: str, filename: str) -> int:
    """
    Scrape paragraph text from any Wikipedia page and save it to a .txt file.

    This is the main entry point you call with exactly two arguments:
        1. url      — full Wikipedia URL
        2. filename — output file name (e.g. "maha.txt", "friends.txt")

    The file is written next to this script in assignment_0/.

    Args:
        url: Wikipedia (or similar) page URL.
        filename: Name of the output text file (e.g. "maha.txt").

    Returns:
        Number of paragraphs written.

    Example:
        scrape_wikipedia_to_file(
            "https://en.wikipedia.org/wiki/Friendship",
            "friends.txt",
        )
    """
    output_path = SCRIPT_DIR / filename

    print(f"Fetching: {url}")
    html = fetch_html(url)

    print("Extracting paragraph text...")
    paragraphs = extract_paragraphs(html)

    print(f"Saving {len(paragraphs)} paragraphs to {output_path}")
    save_paragraphs(paragraphs, output_path)

    return len(paragraphs)


def main() -> None:
    """
    Command-line interface.

    With two arguments  → scrape that one page:
        python scrape_wikipedia.py <url> <filename>

    With no arguments   → scrape all three Assignment 0 pages.
    """
    parser = argparse.ArgumentParser(
        description="Scrape Wikipedia paragraph text to a .txt file.",
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="Full Wikipedia URL (e.g. https://en.wikipedia.org/wiki/Friendship)",
    )
    parser.add_argument(
        "filename",
        nargs="?",
        help='Output file name (e.g. "friends.txt")',
    )
    args = parser.parse_args()

    if args.url and args.filename:
        # Single page: user supplied url + filename
        count = scrape_wikipedia_to_file(args.url, args.filename)
        print(f"Done. Wrote {count} paragraphs to {args.filename}")
    elif args.url or args.filename:
        # Only one argument given — that's incomplete
        parser.error("Provide both url and filename, or run with no arguments.")
    else:
        # No arguments — scrape all Assignment 0 pages
        print("No arguments given; scraping all Assignment 0 pages...\n")
        for url, filename in ASSIGNMENT_PAGES:
            count = scrape_wikipedia_to_file(url, filename)
            print(f"Done. Wrote {count} paragraphs to {filename}\n")


if __name__ == "__main__":
    main()
