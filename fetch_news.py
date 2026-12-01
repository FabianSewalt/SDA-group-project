"""Sample human-written English news (2017-2018) from the CC-News dataset.

Why 2017-2018?  GPT-2 (the first widely available text-generating AI) came out
in February 2019, so articles from before then are almost certainly written by
humans. They form the "human" side of our human-vs-AI comparison.

Install:  pip install datasets

Use it from Python:
    from fetch_news import fetch

    fetch.random_seed(42)
    numbers, texts, info = fetch.fetch_news(200)

    numbers  -> [1, 2, 3, ...]              article numbers
    texts    -> ["full text...", ...]       the article texts
    info     -> [{"title": ..., "date": ..., "domain": ..., "url": ...,
                  "word_count": ...}, ...]  extra details per article

    The three lists line up: numbers[i], texts[i] and info[i] are the same article.

Or run it from the terminal (saves human_articles.jsonl and .csv):
    python fetch_news.py --n 200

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

DATASET_NAME = "vblagoje/cc_news"   # ~700,000 English news articles from the web

# Phrases that indicate an article is NOT normal journalism, e.g. a press
# release, a paywall message or leftover website junk from scraping.
# re.IGNORECASE makes the match case-insensitive; " ?" means "optional space".
JUNK_PATTERN = re.compile(
    r"pr ?newswire|globe ?newswire|business ?wire|accesswire|press release|"
    r"subscribe to continue|enable javascript|cookie policy|all rights reserved to",
    re.IGNORECASE,
)

# Columns for the CSV overview (the full text is left out to keep it readable).
CSV_COLUMNS = ["number", "date", "domain", "title", "word_count", "url"]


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
# Choosing which articles to keep
# ---------------------------------------------------------------------------

def select_articles(rows, amount, start, end, min_words, max_words,
                    max_per_domain, keyword):
    """Go through the (shuffled) dataset and keep articles that pass every filter.

    Stops as soon as we have `amount` articles.
    """
    keyword_pattern = re.compile(keyword, re.IGNORECASE) if keyword else None

    seen = set()                     # fingerprints + titles we've already kept
    articles_per_site = Counter()    # how many articles we took from each website
    picked = []                      # the final list of articles

    for row in rows:
        # --- Filter 1: published within the date range -----------------------
        # Dates look like "2017-05-14 08:30:00"; we keep only "2017-05-14".
        # Dates in this format can be compared as plain text.
        # An empty date ("") is smaller than any start date, so it gets dropped.
        date = (row["date"] or "")[:10]
        if not (start <= date <= end):
            continue

        title = (row["title"] or "").strip()
        text = clean_text(row["text"] or "")
        word_count = len(text.split())

        # --- Filter 2: has a title and a reasonable length -------------------
        if not title:
            continue
        if not (min_words <= word_count <= max_words):
            continue

        # --- Filter 3: not a press release / paywall / junk ------------------
        if JUNK_PATTERN.search(title + " " + text):
            continue

        # --- Filter 4: matches the topic keyword (only if one was given) -----
        if keyword_pattern and not keyword_pattern.search(title + " " + text):
            continue

        # --- Filter 5: not too many from the same website --------------------
        # This keeps one big site from dominating the sample.
        site = row["domain"]
        if articles_per_site[site] >= max_per_domain:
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
            "number": len(picked) + 1,             # 1, 2, 3, ...
            "date": date,
            "domain": site,
            "title": title,
            "word_count": word_count,
            "url": row["url"],
            "text": text,
        })

        if len(picked) == amount:
            break

    return picked


# ---------------------------------------------------------------------------
# Saving to files (optional)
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
# The `fetch` object you import:  from fetch_news import fetch
# ---------------------------------------------------------------------------

class NewsFetcher:
    """Remembers the random seed and keeps the dataset loaded between calls."""

    def __init__(self):
        self.seed = 42             # default seed if random_seed() is never called
        self._dataset = None       # loaded the first time it's needed
        self._shuffled = None      # shuffled copy of the dataset
        self._shuffled_seed = None # which seed _shuffled was made with

    def random_seed(self, seed):
        """Set the seed. The same seed always gives the same articles."""
        self.seed = seed

    def _get_shuffled(self):
        """Load + shuffle the dataset, but only redo work that is needed."""
        if self._dataset is None:
            print("Loading the CC-News dataset (first time can take a while)...")
            self._dataset = load_dataset(DATASET_NAME, split="train")
        if self._shuffled_seed != self.seed:
            self._shuffled = self._dataset.shuffle(seed=self.seed)
            self._shuffled_seed = self.seed
        return self._shuffled

    def fetch_news(self, amount, keyword=None, start="2017-01-01",
                   end="2018-12-31", min_words=300, max_words=900,
                   max_per_domain=5, save_as=None):
        """Get `amount` human-written news articles.

        Returns three lists of equal length:
            numbers -- article numbers 1, 2, 3, ...
            texts   -- the full article texts
            info    -- one dict per article: title, date, domain, url, word_count

        Optional settings:
            keyword        -- only articles matching this regex, e.g. "fusion|plasma"
            start, end     -- date range "YYYY-MM-DD" (keep end before Feb 2019)
            min_words      -- skip shorter articles
            max_words      -- skip longer articles
            max_per_domain -- max articles from one website
            save_as        -- e.g. "human_articles" to also save .jsonl and .csv
        """
        articles = select_articles(
            self._get_shuffled(), amount, start, end,
            min_words, max_words, max_per_domain, keyword,
        )

        if len(articles) < amount:
            print(f"Warning: only found {len(articles)} of {amount} articles. "
                  "Try loosening the filters.")
        if save_as:
            save_articles(articles, save_as)

        numbers = [a["number"] for a in articles]
        texts = [a["text"] for a in articles]
        info = [{key: a[key] for key in ("title", "date", "domain", "url", "word_count")}
                for a in articles]
        return numbers, texts, info


# The ready-made object to import.
fetch = NewsFetcher()


# ---------------------------------------------------------------------------
# Running from the terminal:  python fetch_news.py --n 200
# ---------------------------------------------------------------------------

def main():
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
    args = parser.parse_args()

    fetch.random_seed(args.seed)
    numbers, _, _ = fetch.fetch_news(
        args.n, keyword=args.keyword, start=args.start, end=args.end,
        min_words=args.min_words, max_words=args.max_words,
        max_per_domain=args.max_per_domain, save_as=args.out,
    )
    print(f"Saved {len(numbers)} articles to {args.out}.jsonl and {args.out}.csv")


# Only run main() when this file is run directly (not when it is imported).
if __name__ == "__main__":
    main()
