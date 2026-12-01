"""Sample human-written English news (2017-2018) from the CC-News dataset.

Why 2017-2018?  GPT-2 (the first widely available text-generating AI) came out
in February 2019, so articles from before then are almost certainly written by
humans. They form the "human" side of our human-vs-AI comparison.

Install:  pip install datasets
Run:      python fetch_news.py --n 200
Output:   human_articles.jsonl  (one article per line, including the full text)
          human_articles.csv    (overview table without the text, opens in Excel)

The first run downloads the dataset (large!); later runs reuse the local cache.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter

from datasets import load_dataset


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Phrases that indicate an article is NOT normal journalism, e.g. a press
# release, a paywall message or leftover website junk from scraping.
# re.IGNORECASE makes the match case-insensitive; " ?" means "optional space".
JUNK_PATTERN = re.compile(
    r"pr ?newswire|globe ?newswire|business ?wire|accesswire|press release|"
    r"subscribe to continue|enable javascript|cookie policy|all rights reserved to",
    re.IGNORECASE,
)

# Columns for the CSV overview (the full text is left out to keep it readable).
CSV_COLUMNS = ["id", "date", "domain", "title", "word_count", "url"]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def clean_text(text):
    """Tidy up whitespace without changing a single word.

    - collapses runs of spaces/tabs into one space
    - strips spaces at the start and end of each line
    - removes empty lines
    """
    cleaned_lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def fingerprint(text):
    """Return a short ID based on the first 60 words of an article.

    News agencies (e.g. Reuters, AP) sell the same story to many websites.
    Those copies start with the same words, so they get the same fingerprint,
    which lets us spot and skip duplicates.
    """
    first_words = re.findall(r"\w+", text.lower())[:60]
    return hashlib.sha1(" ".join(first_words).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Step 1: choose which articles to keep
# ---------------------------------------------------------------------------

def select_articles(rows, args):
    """Go through the (shuffled) dataset and keep articles that pass every filter.

    Stops as soon as we have args.n articles.
    """
    keyword = re.compile(args.keyword, re.IGNORECASE) if args.keyword else None

    seen = set()                     # fingerprints + titles we've already kept
    articles_per_site = Counter()    # how many articles we took from each website
    picked = []                      # the final list of articles

    for row in rows:
        # --- Filter 1: published within the date range -----------------------
        # Dates look like "2017-05-14 08:30:00"; we keep only "2017-05-14".
        # Dates in this format can be compared as plain text.
        # An empty date ("") is smaller than any start date, so it gets dropped.
        date = (row["date"] or "")[:10]
        if not (args.start <= date <= args.end):
            continue

        title = (row["title"] or "").strip()
        text = clean_text(row["text"] or "")
        word_count = len(text.split())

        # --- Filter 2: has a title and a reasonable length -------------------
        if not title:
            continue
        if not (args.min_words <= word_count <= args.max_words):
            continue

        # --- Filter 3: not a press release / paywall / junk ------------------
        if JUNK_PATTERN.search(title + " " + text):
            continue

        # --- Filter 4: matches the topic keyword (only if one was given) -----
        if keyword and not keyword.search(title + " " + text):
            continue

        # --- Filter 5: not too many from the same website --------------------
        # This keeps one big site from dominating the sample.
        site = row["domain"]
        if articles_per_site[site] >= args.max_per_domain:
            continue

        # --- Filter 6: not a duplicate of an article we already kept ---------
        # We count it as a duplicate if either the opening words OR the title
        # match an article we already kept.
        keys = {fingerprint(text), title.lower()}
        if keys & seen:              # "&" = do the two sets share anything?
            continue

        # --- Passed every filter: keep it! ------------------------------------
        seen.update(keys)
        articles_per_site[site] += 1
        picked.append({
            "id": f"human_{len(picked) + 1:04d}",   # human_0001, human_0002, ...
            "date": date,
            "domain": site,
            "title": title,
            "word_count": word_count,
            "url": row["url"],
            "text": text,
        })

        if len(picked) == args.n:
            break

    return picked


# ---------------------------------------------------------------------------
# Step 2: save the results
# ---------------------------------------------------------------------------

def save_articles(articles, prefix):
    """Write the articles to <prefix>.jsonl (full data) and <prefix>.csv (overview)."""
    # JSONL = one JSON object per line. Handy for loading later in Python.
    # ensure_ascii=False keeps characters like é and “ ” readable in the file.
    with open(f"{prefix}.jsonl", "w", encoding="utf-8") as f:
        for article in articles:
            f.write(json.dumps(article, ensure_ascii=False) + "\n")

    # CSV overview without the "text" field (extrasaction="ignore" skips it).
    with open(f"{prefix}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(articles)


# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------

def parse_arguments():
    """Read the options given on the command line (all of them have defaults)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=200,
                        help="how many articles to collect")
    parser.add_argument("--start", default="2017-01-01",
                        help="earliest publication date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2018-12-31",
                        help="latest publication date; keep before GPT-2 (Feb 2019)")
    parser.add_argument("--min-words", type=int, default=300,
                        help="skip articles shorter than this")
    parser.add_argument("--max-words", type=int, default=900,
                        help="skip articles longer than this")
    parser.add_argument("--max-per-domain", type=int, default=5,
                        help="max articles taken from one website")
    parser.add_argument("--keyword",
                        help="optional topic filter (regex), e.g. 'physics|quantum'")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed: same seed gives the same sample")
    parser.add_argument("--out", default="human_articles",
                        help="output file name, without extension")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    args = parse_arguments()

    # Load CC-News: ~700,000 English news articles scraped from the web.
    dataset = load_dataset("vblagoje/cc_news", split="train")

    # Shuffle so we get a random sample instead of the first N in the file.
    # A fixed seed makes the shuffle repeatable (important for a fair study).
    shuffled = dataset.shuffle(seed=args.seed)

    articles = select_articles(shuffled, args)
    save_articles(articles, args.out)

    print(f"Saved {len(articles)} articles to {args.out}.jsonl and {args.out}.csv")
    if len(articles) < args.n:
        print("Fewer than requested: try loosening the filters.")


# Only run main() when this file is run directly (not when it is imported).
if __name__ == "__main__":
    main()
