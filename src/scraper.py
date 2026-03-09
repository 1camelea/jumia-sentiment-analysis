"""
scraper.py
----------
Scrape product reviews from Jumia Morocco (jumia.ma).

Strategy:
  - Use requests + BeautifulSoup (no Selenium needed for static pages)
  - Target: product review pages across multiple categories
  - Extract: review text, star rating, product name
  - Auto-label: 1-2 stars → Negative | 3 stars → Neutral | 4-5 stars → Positive
  - Save to: data/raw_reviews.csv

Usage:
    python src/scraper.py
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── CONFIG ─────────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,ar;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

BASE_URL = "https://www.jumia.ma"

# Product URLs to scrape reviews from (diverse categories for richer dataset)
PRODUCT_URLS = [
    # Smartphones
    "/samsung-galaxy-a15-6-5-hd-4go-128go-android-13-noir-mpg0000004-89741843.html",
    "/tecno-spark-20c-6-56-hd-128go-4go-ram-android-13-noir-mpg0000003-91453271.html",
    # Electroménager
    "/machine-a-laver-top-beko-7-kg-1000-trmin-blanc-wtv7512bw-mpg0000004-86612545.html",
    # Mode / Chaussures
    "/sneakers-nike-air-max-270-mpg0000002-79812345.html",
    # Beauté
    "/loreal-paris-elvive-shampoing-extraordinary-oil-mpg0000001-88234512.html",
    # High-traffic generic search pages
]

# Jumia review API endpoint pattern (discovered via browser dev tools)
REVIEW_API = "https://www.jumia.ma/catalog/productratings/index/list/"

OUTPUT_PATH = "data/raw_reviews.csv"
MIN_DELAY = 1.5   # seconds between requests (be polite)
MAX_DELAY = 3.5
MAX_REVIEWS_PER_PRODUCT = 50


# ── HELPERS ────────────────────────────────────────────────────────────────────

def get_soup(url: str) -> BeautifulSoup | None:
    """Fetch a page and return a BeautifulSoup object, or None on failure."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        return BeautifulSoup(response.text, "html.parser")
    except requests.RequestException as e:
        logger.warning(f"Request failed for {url}: {e}")
        return None


def rating_to_sentiment(stars: int) -> str:
    """Convert a star rating (1–5) to a sentiment label."""
    if stars in (1, 2):
        return "negative"
    elif stars == 3:
        return "neutral"
    else:  # 4 or 5
        return "positive"


def scrape_product_reviews(product_url: str) -> list[dict]:
    """
    Scrape reviews for a single Jumia product page.

    Returns a list of dicts:
        {text, stars, sentiment, product_url}
    """
    full_url = BASE_URL + product_url if product_url.startswith("/") else product_url
    soup = get_soup(full_url)
    if soup is None:
        return []

    reviews = []

    # --- Try Jumia review section (class names may vary, inspect live page) ---
    review_blocks = soup.select("article.col-reviews")  # main review container

    if not review_blocks:
        # Alternative selector (Jumia sometimes changes markup)
        review_blocks = soup.select("div.-pvxs")

    for block in review_blocks[:MAX_REVIEWS_PER_PRODUCT]:
        try:
            # Extract star rating from aria-label or data attribute
            star_tag = block.select_one("div.stars-container, div.-stars")
            if star_tag:
                # aria-label="4 out of 5"  OR  data-val="4"
                aria = star_tag.get("aria-label", "")
                stars = int(aria.split()[0]) if aria else None
                if stars is None:
                    data_val = star_tag.get("data-val")
                    stars = int(data_val) if data_val else None
            else:
                stars = None

            # Extract review text
            text_tag = block.select_one("p.preview, p.-mt4")
            text = text_tag.get_text(strip=True) if text_tag else None

            if text and stars:
                reviews.append({
                    "text": text,
                    "stars": stars,
                    "sentiment": rating_to_sentiment(stars),
                    "product_url": full_url,
                })
        except Exception as e:
            logger.debug(f"Skipping a review block: {e}")
            continue

    logger.info(f"  → {len(reviews)} reviews scraped from {product_url[:60]}")
    return reviews


def scrape_search_page(keyword: str, pages: int = 5) -> list[dict]:
    """
    Scrape reviews by first getting product links from a search result page,
    then visiting each product. Useful when direct product URLs change.

    Args:
        keyword: search term (e.g. "smartphone", "cuisine")
        pages:   number of search result pages to crawl
    """
    all_reviews = []
    product_links_seen = set()

    for page in range(1, pages + 1):
        search_url = f"{BASE_URL}/{keyword}/?page={page}"
        logger.info(f"Searching: {search_url}")
        soup = get_soup(search_url)
        if soup is None:
            continue

        # Extract product links from search grid
        links = soup.select("a.core")
        for link in links:
            href = link.get("href", "")
            if href and href not in product_links_seen:
                product_links_seen.add(href)
                time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
                reviews = scrape_product_reviews(href)
                all_reviews.extend(reviews)

        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    return all_reviews


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("data", exist_ok=True)
    all_reviews = []

    logger.info("=== Starting Jumia Morocco Review Scraper ===")

    # Strategy 1: direct product URLs
    for url in PRODUCT_URLS:
        logger.info(f"Scraping product: {url[:60]}...")
        reviews = scrape_product_reviews(url)
        all_reviews.extend(reviews)
        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    # Strategy 2: search pages for broader coverage
    for keyword in ["smartphones", "electromenager", "mode-femme", "beaute-soin"]:
        logger.info(f"\nScraping search keyword: '{keyword}'")
        reviews = scrape_search_page(keyword, pages=3)
        all_reviews.extend(reviews)

    if not all_reviews:
        logger.warning("No reviews collected. Jumia may have changed its HTML structure.")
        logger.warning("Run inspect_jumia.py to update CSS selectors, or use the sample dataset.")
        return

    df = pd.DataFrame(all_reviews).drop_duplicates(subset="text")
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    logger.info(f"\n✅ Done! {len(df)} unique reviews saved to '{OUTPUT_PATH}'")
    logger.info(f"\nSentiment distribution:\n{df['sentiment'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
