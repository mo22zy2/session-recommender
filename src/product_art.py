"""Illustrative catalog artwork for anonymized YooChoose items."""

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRODUCTS = [
    (
        "Headphones",
        '<path d="M50 110V88a50 50 0 0 1 100 0v22" fill="none" stroke="currentColor" stroke-width="13"/><rect x="38" y="100" width="28" height="52" rx="12"/><rect x="134" y="100" width="28" height="52" rx="12"/>',
    ),
    (
        "Sneakers",
        '<path d="M28 112l30-38 30 25 23 8 35 9 23 18v17H28z"/><path d="M30 140h138M79 96l-13 17m25-11-13 17m26-10-12 15" fill="none" stroke="white" stroke-width="5"/>',
    ),
    (
        "Backpack",
        '<path d="M77 56v-9q23-20 46 0v9" fill="none" stroke="currentColor" stroke-width="9"/><rect x="48" y="55" width="104" height="108" rx="30"/><rect x="63" y="112" width="74" height="38" rx="10" fill="white" opacity=".35"/>',
    ),
    (
        "Camera",
        '<rect x="30" y="75" width="140" height="78" rx="15"/><path d="M60 75l12-18h44l12 18z"/><circle cx="104" cy="112" r="27" fill="white" opacity=".55"/><circle cx="104" cy="112" r="17"/>',
    ),
    (
        "Watch",
        '<rect x="82" y="28" width="36" height="142" rx="12"/><rect x="62" y="63" width="76" height="76" rx="20"/><circle cx="100" cy="101" r="25" fill="white" opacity=".6"/><path d="M100 84v18l12 8" fill="none" stroke="currentColor" stroke-width="5"/>',
    ),
    (
        "Desk lamp",
        '<path d="M55 151h93v12H55zM97 145l17-52 9 4-15 48zM105 91L75 61l8-8 34 35z"/><path d="M42 65q17-34 49-18l12 16-53 22z"/>',
    ),
    (
        "Speaker",
        '<rect x="57" y="40" width="86" height="120" rx="18"/><circle cx="100" cy="77" r="15" fill="white" opacity=".55"/><circle cx="100" cy="123" r="26" fill="white" opacity=".55"/>',
    ),
    (
        "Coffee mug",
        '<path d="M42 74h92v63q0 22-23 22H65q-23 0-23-22z"/><path d="M134 85h13q24 0 24 24t-24 24h-13" fill="none" stroke="currentColor" stroke-width="10"/>',
    ),
    (
        "Keyboard",
        '<rect x="23" y="75" width="154" height="67" rx="12"/><path d="M38 94h124M38 107h124M60 122h80" stroke="white" stroke-width="7" stroke-dasharray="9 4"/>',
    ),
    (
        "Book",
        '<path d="M48 45h98v112H58q-15 0-15-15V59q0-14 5-14z"/><path d="M57 140h89M68 64h56" stroke="white" stroke-width="6" opacity=".7"/>',
    ),
]

PALETTES = [
    ("#e3eaff", "#425caa"),
    ("#ffeadc", "#b65c39"),
    ("#dff4ed", "#28836e"),
    ("#f0e5ff", "#7851a8"),
    ("#fce8ef", "#aa5278"),
    ("#fff1d5", "#a77526"),
]


def product_art(number):
    name, shape = PRODUCTS[(number - 1) % len(PRODUCTS)]
    background, foreground = PALETTES[(number - 1) % len(PALETTES)]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 190">'
        f'<rect width="200" height="190" rx="18" fill="{background}"/>'
        f'<ellipse cx="100" cy="165" rx="56" ry="7" fill="{foreground}" opacity=".12"/>'
        f'<g fill="{foreground}" color="{foreground}">{shape}</g></svg>'
    )
    return f"{name} illustration {number:04d}", svg


@lru_cache(maxsize=1)
def item_images():
    path = ROOT / "artifacts/item_images.json"
    return json.loads(path.read_text()) if path.exists() else {}


def item_product(item):
    data = item_images()
    products = data.get("products", [])
    if not products:
        return None
    index = data.get("item_products", {}).get(str(item))
    return products[index if index is not None else (item - 1) % len(products)]


def item_image(item):
    """Cached photo path for an encoded item, or None when unavailable."""
    product = item_product(item)
    if product is None:
        return None
    path = ROOT / "assets" / product["file"]
    return str(path) if path.exists() else None


def item_label(item):
    """Display name for an item: its cached product title, or the SVG art name."""
    product = item_product(item)
    return product["title"] if product else product_art(item)[0]
