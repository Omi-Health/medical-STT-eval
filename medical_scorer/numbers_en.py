from decimal import Decimal
import re
import unicodedata
from typing import Iterable

WORD = re.compile(r"[^\W_]+", re.UNICODE)


def fold(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in value if not unicodedata.combining(ch))


ONES = {
    "en": {
        "eight": 8,
        "eighteen": 18,
        "eleven": 11,
        "fifteen": 15,
        "five": 5,
        "four": 4,
        "fourteen": 14,
        "nine": 9,
        "nineteen": 19,
        "oh": 0,
        "one": 1,
        "seven": 7,
        "seventeen": 17,
        "six": 6,
        "sixteen": 16,
        "ten": 10,
        "thirteen": 13,
        "three": 3,
        "twelve": 12,
        "two": 2,
        "zero": 0,
    }
}
TENS = {
    "en": {
        "eighty": 80,
        "fifty": 50,
        "forty": 40,
        "ninety": 90,
        "seventy": 70,
        "sixty": 60,
        "thirty": 30,
        "twenty": 20,
    }
}
HUNDREDS = {"en": {}}
HUNDRED_WORDS = {"en": set(["hundred"])}
THOUSANDS = {"en": set(["thousand"])}
CONNECTORS = {"en": set(["and"])}
DECIMALS = {"en": set(["point"])}


def _token_values(words: Iterable[str], language: str) -> list[str]:
    return [fold(word) for word in words]


def parse_number_words(words: Iterable[str], language: str) -> Decimal | None:
    """Parse one cardinal/decimal phrase, or return ``None`` if it is unsafe."""
    if language not in ONES:
        return None
    tokens = _token_values(words, language)
    while tokens and tokens[0] in CONNECTORS[language]:
        tokens.pop(0)
    while tokens and tokens[-1] in CONNECTORS[language]:
        tokens.pop()
    if not tokens:
        return None

    decimal_at = next(
        (i for i, token in enumerate(tokens) if token in DECIMALS[language]), None
    )
    if decimal_at is not None:
        left = parse_number_words(tokens[:decimal_at], language)
        right_tokens = tokens[decimal_at + 1 :]
        if left is None or not right_tokens:
            return None
        digits: list[str] = []
        for token in right_tokens:
            if token in CONNECTORS[language]:
                continue
            value = ONES[language].get(token)
            if value is None or value > 9:
                return None
            digits.append(str(value))
        return Decimal(f"{int(left)}.{''.join(digits)}") if digits else None

    total = 0
    current = 0
    seen = False
    for token in tokens:
        if token in CONNECTORS[language]:
            continue
        if token in ONES[language]:
            current += ONES[language][token]
            seen = True
        elif token in TENS[language]:
            current += TENS[language][token]
            seen = True
        elif token in HUNDREDS[language]:
            current += HUNDREDS[language][token]
            seen = True
        elif token in HUNDRED_WORDS[language]:
            current = max(1, current) * 100
            seen = True
        elif token in THOUSANDS[language]:
            total += max(1, current) * 1000
            current = 0
            seen = True
        else:
            return None
    return Decimal(total + current) if seen else None


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral():
        return str(int(value))
    return format(value.normalize(), "f")


def number_vocabulary(language: str) -> set[str]:
    return (
        set(ONES[language])
        | set(TENS[language])
        | set(HUNDREDS[language])
        | CONNECTORS[language]
        | DECIMALS[language]
        | THOUSANDS[language]
        | HUNDRED_WORDS[language]
    )


def _unit_key(value: str) -> str:
    return fold(re.sub(r"\s*/\s*", "/", re.sub(r"\s+", " ", value.strip())))
