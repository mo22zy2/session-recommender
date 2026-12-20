"""Download illustrative product thumbnails and map catalog items to them.

YooChoose is anonymized, so the images are decorative. Items are grouped by
their YooChoose category so items that co-occur in sessions look coherent.
"""

import json
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "assets/items"
MANIFEST = ROOT / "artifacts/item_images.json"
API = "https://dummyjson.com/products?limit=0&select=title,category,thumbnail"


def fetch(url):
    request = urllib.request.Request(
        url, headers={"User-Agent": "session-recommender/1.0"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def slug(value):
    return "-".join("".join(c if c.isalnum() else " " for c in value.lower()).split())


def download(products):
    FOLDER.mkdir(parents=True, exist_ok=True)
    saved = []
    for number, product in enumerate(products, 1):
        name = f"{number:03d}-{slug(product['title'])}.webp"
        path = FOLDER / name
        if not path.exists():
            path.write_bytes(fetch(product["thumbnail"]))
            time.sleep(0.1)
        saved.append(
            {
                "title": product["title"],
                "category": product["category"],
                "source": product["thumbnail"],
                "file": f"items/{name}",
                "license": "DummyJSON demo content",
            }
        )
    return saved


def item_categories(item_map):
    """Encoded item ID -> YooChoose category string."""
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    train = train.assign(Category=train["Category"].astype(str))
    common = train.groupby("ItemID")["Category"].agg(
        lambda values: values.mode().iloc[0]
    )
    return {
        int(item_map[raw]): category
        for raw, category in common.items()
        if raw in item_map
    }


def item_products(products, categories, n_items):
    """Map every encoded item to a product index from a matching category.

    Larger YooChoose categories are paired with larger product buckets so the
    images spread out, and items inside one category share a bucket.
    """
    buckets = defaultdict(list)
    for index, product in enumerate(products):
        buckets[product["category"]].append(index)
    sizes = Counter(categories.values())
    ordered_categories = sorted(sizes, key=lambda name: (-sizes[name], name))
    ordered_buckets = sorted(buckets, key=lambda name: (-len(buckets[name]), name))
    by_category = {
        category: buckets[ordered_buckets[i % len(ordered_buckets)]]
        for i, category in enumerate(ordered_categories)
    }
    mapping = {}
    for item in range(1, n_items + 1):
        choices = by_category.get(categories.get(item))
        if choices:
            mapping[str(item)] = choices[(item - 1) % len(choices)]
        else:
            mapping[str(item)] = (item - 1) % len(products)
    return mapping


def main():
    products = download(json.loads(fetch(API))["products"])
    item_map = joblib.load(ROOT / "artifacts/encoders.joblib")["item_map"]
    categories = item_categories(item_map)
    manifest = {
        "products": products,
        "item_products": item_products(products, categories, len(item_map)),
    }
    MANIFEST.write_text(json.dumps(manifest, separators=(",", ":")))
    print(f"Stored {len(products)} illustrative images for {len(item_map)} items")


if __name__ == "__main__":
    main()
