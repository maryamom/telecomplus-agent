"""Language of the customer's message, and the fixed messages the graph writes itself.

Only French and English are served. A message is French when it holds an accented letter or
enough common French words; anything else is answered in English.
"""

import re
from typing import Literal

Language = Literal["fr", "en"]

FRENCH_WORDS = frozenset(
    [
        "le",
        "la",
        "les",
        "une",
        "des",
        "du",
        "de",
        "mon",
        "ma",
        "mes",
        "je",
        "tu",
        "vous",
        "nous",
        "est",
        "sont",
        "suis",
        "ai",
        "as",
        "avez",
        "et",
        "ou",
        "pour",
        "que",
        "qui",
        "quoi",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "pas",
        "ne",
        "ce",
        "cette",
        "ces",
        "dans",
        "sur",
        "avec",
        "sans",
        "combien",
        "comment",
        "pourquoi",
        "quand",
        "où",
        "puis-je",
        "peux-tu",
        "pouvez-vous",
        "veux",
        "voudrais",
        "ouvre",
        "créez",
        "bonjour",
        "merci",
        "svp",
        "forfait",
        "facture",
        "il",
        "ils",
        "elle",
        "au",
        "aux",
        "par",
        "mois",
        "dernier",
    ]
)
MIN_FRENCH_WORDS = 2
ACCENTS = re.compile(r"[àâçéèêëîïôùûœ]", re.IGNORECASE)
WORD = re.compile(r"[\w'-]+", re.UNICODE)

MESSAGES: dict[str, dict[Language, str]] = {
    "refusal": {
        "en": "Sorry, I can only help with TelecomPlus questions about your account and services.",
        "fr": (
            "Désolé, je peux seulement répondre aux questions sur votre compte et "
            "les services TelecomPlus."
        ),
    },
    "blocked": {
        "en": "Sorry, I cannot help with this request.",
        "fr": "Désolé, je ne peux pas traiter cette demande.",
    },
    "no_data": {
        "en": "Sorry, I could not find the information needed to answer.",
        "fr": "Désolé, je n'ai pas trouvé les informations nécessaires pour répondre.",
    },
    "confirm": {
        "en": "Please confirm this action: {action}.",
        "fr": "Merci de confirmer cette action : {action}.",
    },
}


def detect_language(text: str) -> Language:
    """`fr` when the text looks French, else `en`."""
    if ACCENTS.search(text):
        return "fr"
    words = [w.lower() for w in WORD.findall(text)]
    return "fr" if sum(w in FRENCH_WORDS for w in words) >= MIN_FRENCH_WORDS else "en"


def message(key: str, text: str) -> str:
    """Fixed message `key` in the language of the customer's `text`."""
    return MESSAGES[key][detect_language(text)]
