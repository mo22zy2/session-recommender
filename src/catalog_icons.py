"""Illustrative product labels and local SVG icons for the catalog."""
import hashlib

# These are demo labels. YooChoose does not provide verified product names.
PRODUCTS = (
    ("Wireless Headphones", '<path d="M12 34v-8a20 20 0 0 1 40 0v8"/><rect x="9" y="30" width="10" height="18" rx="4"/><rect x="45" y="30" width="10" height="18" rx="4"/>'),
    ("Gaming Keyboard", '<rect x="6" y="19" width="52" height="29" rx="5"/><path d="M13 27h3m5 0h3m5 0h3m5 0h3m5 0h5M13 34h3m5 0h3m5 0h3m5 0h3m5 0h5M21 41h22"/>'),
    ("Leather Backpack", '<path d="M23 16v-3a9 9 0 0 1 18 0v3"/><rect x="14" y="16" width="36" height="42" rx="10"/><rect x="20" y="36" width="24" height="15" rx="4"/><path d="M25 41h14"/>'),
    ("Smart Watch", '<path d="M25 15l2-10h10l2 10M25 49l2 10h10l2-10"/><rect x="17" y="15" width="30" height="34" rx="9"/><path d="M32 22v10l6 4"/>'),
    ("Digital Camera", '<path d="M9 21h10l4-7h18l4 7h10v30H9z"/><circle cx="32" cy="36" r="9"/><path d="M46 27h4"/>'),
    ("Desk Lamp", '<path d="M13 54h38M32 53V39l-9-14 14-12M32 12l10-5 13 16-21 5z"/>'),
    ("Reading Book", '<path d="M32 20c-7-7-17-9-25-6v32c9-3 18-1 25 6 7-7 16-9 25-6V14c-8-3-18-1-25 6zM32 20v32"/>'),
    ("Wireless Mouse", '<rect x="17" y="7" width="30" height="50" rx="15"/><path d="M32 8v17M18 27h28"/>'),
    ("Smart Phone", '<rect x="19" y="5" width="26" height="54" rx="5"/><path d="M27 11h10m-8 42h6"/>'),
    ("Laptop", '<rect x="12" y="12" width="40" height="30" rx="3"/><path d="M12 42L5 51h54l-7-9M25 47h14"/>'),
    ("Travel Bag", '<rect x="8" y="22" width="48" height="31" rx="7"/><path d="M23 22v-7h18v7M17 23v29m30-29v29"/>'),
    ("Portable Speaker", '<rect x="17" y="7" width="30" height="50" rx="7"/><circle cx="32" cy="21" r="5"/><circle cx="32" cy="41" r="9"/>'),
    ("Game Controller", '<path d="M20 20h24c9 0 13 22 13 27 0 5-6 7-10 3l-8-8H25l-8 8c-4 4-10 2-10-3 0-5 4-27 13-27zM18 29v10m-5-5h10m19-3h1m5 6h1"/>'),
    ("Travel Mug", '<path d="M15 17h32l-4 37H19zM13 17h36M19 11h24l4 6"/>'),
    ("Running Shoes", '<path d="M9 36l12-12 10 9 8 2 13 7c5 2 6 8 2 10H12c-5 0-7-4-3-16zM9 45h45M27 31l-5 6m12-3-5 6"/>'),
    ("Portable Charger", '<rect x="17" y="9" width="30" height="46" rx="6"/><path d="M34 17l-9 17h8l-3 13 10-20h-9z"/>'),
)


def item_product(encoded_item, inverse_ids):
    """Return a unique demo label and stable SVG for an item."""
    raw_id = inverse_ids.get(str(encoded_item))
    if raw_id is None:
        name, drawing = "Unknown item", '<rect x="12" y="12" width="40" height="40" rx="8"/><path d="M26 25a6 6 0 1 1 10 5l-4 4m0 7h0"/>'
    else:
        digest = hashlib.sha256(str(raw_id).encode("utf-8")).digest()
        name, drawing = PRODUCTS[int.from_bytes(digest[:8], "big") % len(PRODUCTS)]
        initials = "".join(word[0] for word in name.split())
        name = f"{name} · {initials}-{raw_id}"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#e7f1ff"/>'
        '<g fill="none" stroke="#24548a" stroke-width="2.5" stroke-linecap="round" '
        'stroke-linejoin="round">' + drawing + '</g></svg>'
    )
    return name, svg
