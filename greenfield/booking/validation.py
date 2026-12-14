"""
Validation of customer details (name, phone, car make/model).

Each validator returns a cleaned value or raises ValueError with a message
that is safe to show to the customer (the model passes it on).
"""

from __future__ import annotations

import re


def validate_name(name: str) -> str:
    """Return a cleaned name or raise ValueError."""
    cleaned = re.sub(r"\s+", " ", name).strip()   # "  asha   rao " -> "asha rao"
    if not 2 <= len(cleaned) <= 60:
        raise ValueError("Name should be between 2 and 60 characters.")
    # Must start with a letter; then letters, spaces, . ' - only (rejects "R2D2").
    if not re.fullmatch(r"[A-Za-z][A-Za-z .'\-]*", cleaned):
        raise ValueError("Name should contain only letters, spaces, dots, hyphens or apostrophes.")
    # Capitalise all-lowercase input ("asha rao" -> "Asha Rao"); otherwise keep
    # the customer's own capitalisation (e.g. "McDonald").
    return cleaned.title() if cleaned.islower() else cleaned


def validate_phone(phone: str) -> str:
    """Return a 10-digit Indian phone number or raise ValueError.

    Accepts '+91 98765 43210', '098765-43210', '9876543210', etc.
    """
    digits = re.sub(r"\D", "", phone)   # keep digits only ("\D" = any non-digit)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]             # drop the +91 country code
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]             # drop the leading trunk 0
    if len(digits) != 10:
        raise ValueError("Phone number should have 10 digits (e.g. 98765 43210).")
    if len(set(digits)) == 1:
        raise ValueError("That doesn't look like a real phone number.")   # e.g. 0000000000
    return digits


def validate_vehicle_text(value: str, label: str) -> str:
    """Car make or model: short free text (we don't keep a list of car brands)."""
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not 1 <= len(cleaned) <= 40:
        raise ValueError(f"{label} should be between 1 and 40 characters.")
    # Letters, digits, spaces, dots and hyphens ("i20", "Grand i10 Nios", "C-Class").
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .\-]*", cleaned):
        raise ValueError(f"{label} contains unexpected characters.")
    return cleaned
