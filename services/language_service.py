"""
Multilingual Understanding Service for FoodieHelp AI
Supports English, Hindi (Devanagari), and Hinglish (Romanized Hindi-English mix),
handling spelling mistakes, informal phrasing, emojis, and language consistency.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_HINGLISH_MARKERS = {
    "mera", "meri", "mere", "kaha", "kahan", "kidhar", "kab", "aaya", "aayi", "aya", "ayega", "aayega",
    "nahi", "nhi", "abhi", "tak", "tk", "chahiye", "milega", "milegi", "karna", "krna", "kardo",
    "karu", "karun", "karein", "kiya", "tha", "thi", "lekin", "paise", "paisa", "wapas", "khana", "kharab", "bura",
    "bhool", "ho", "gaya", "gayi", "kya", "hai", "hain", "batao", "madad", "baat",
    "insaan", "ordr", "radd", "cancel kar", "karni", "samasya", "shikayat", "galat",
    "veg order", "bheja", "bhejo", "late ho", "deri", "kitna", "time lagega",
    "tuti", "tooti", "tuta", "toota", "khula", "khuli", "ek", "mila", "kitne", "paisa kab",
    "cheez", "kam", "kal", "nikal", "nikla", "mangwayi", "hua",
    "toh", "agar", "kripya", "krpya", "apna", "apni", "apne", "bhejein", "batayein",
    "bataiye", "rakhein", "khayein", "khaye", "khaiye", "khao", "bilkul", "turant",
    "sambhal", "hoga", "hogi", "honge", "saktein", "sakte",
}

# Canonical semantic normalization rules (applied to lowercase copy strictly for NLU/retrieval)
_NORMALIZATION_RULES = [
    # Spelling mistakes & SMS shorthand
    (r"\bordr+\b", "order"),
    (r"\bodrer\b", "order"),
    (r"\brefnd\b|\brefun\b|\brefunds\b", "refund"),
    (r"\bcancl\b|\bcancle\b|\bcncl\b|\bcancelation\b", "cancel"),
    (r"\bdelivry\b|\bdelivary\b|\bdlivery\b|\bdlvry\b", "delivery"),
    (r"\bwhr\b|\bwere\b", "where"),
    (r"\bnhi\b|\bnai\b", "nahi"),
    (r"\btk\b", "tak"),
    (r"\bmsg\b", "message"),
    (r"\bpls\b|\bplz\b", "please"),
    (r"\btkt\b|\btikcet\b", "ticket"),
    (r"\bveg\s*food\b", "vegetarian food"),
    (r"\bnon[\s-]*veg\b", "non-veg"),
    # Devanagari Hindi phrases -> canonical English NLU intent anchors
    (r"ऑर्डर\s*में", "in order"),
    (r"ऑर्डर", "order"),
    (r"कहाँ|कहां|किधर", "where is status"),
    (r"अभी\s*तक\s*नहीं\s*आया|नहीं\s*आया|नहीं\s*पहुंचा|देर|देरी", "late delivery not arrived status"),
    (r"डिलीवरी\s*में\s*कितना\s*समय|कितना\s*समय\s*लगेगा|कितना\s*टाइम\s*लगेगा", "how long does standard delivery take"),
    (r"कब\s*आएगा", "when will arrive delivery eta"),
    (r"कितना\s*समय", "how long standard delivery time"),
    (r"डिलीवरी", "delivery"),
    (r"रिफंड|पैसे\s*वापस|पैसा\s*वापस", "refund"),
    (r"कब\s*मिलेगा", "when refund status timeline"),
    (r"रद्द|कैंसल", "cancel"),
    (r"गलत\s*खाना|गलत\s*ऑर्डर|गलत", "wrong item wrong food"),
    (r"(?:एक\s+)?आइटम\s*नहीं\s*मिला|सामान\s*नहीं\s*मिला|कम\s*आइटम|गायब|मिसिंग|छूट|नहीं\s*मिला", "missing item"),
    (r"खराब|बासी|गंदा|ठंडा|कच्चा|जला", "food quality stale cold spoiled"),
    (r"गिरा|फैला|बिखरा|क्षतिग्रस्त", "damaged food spilled"),
    (r"नॉन[\s-]*वेज|मांसाहारी|मीट|चिकन|मटन|अंडा", "non-veg meat dietary violation"),
    (r"वेज|शाकाहारी", "veg vegetarian"),
    (r"सील\s*टूटी|टूटी\s*हुई|टूटा|सील|पैकेजिंग|पैकिंग|सुरक्षा|हाइजीन", "broken tamper seal packaging hygiene food safety"),
    (r"पेमेंट|भुगतान|दो बार|कट गए", "duplicate payment debited twice"),
    (r"पॉलिसी|नियम|शर्तें", "policy rules"),
    (r"इंसान|एजेंट|सपोर्ट\s*टीम|बात\s*करनी", "speak to human agent"),
    (r"टिकट|शिकायत", "ticket complaint status"),
    (r"खाना|भोजन", "food"),
    (r"मदद|सहायता", "help"),
    (r"क्या\s*करूं|क्या\s*करूँ|क्या\s*करें", "what should i do"),
    # Hinglish & English phrase normalization -> canonical NLU anchors
    (r"\b(?:sold|ran)\s+out\b", "out of stock sold out"),
    (r"\b(?:seal)\s+(?:tuti|tooti|tuta|toota|khuli|khula)\b|\b(?:tuti|tooti|tuta|toota)\s+(?:seal)\b|\b(?:packet|parcel|bag|box|package)\s+(?:khula|khuli)(?:\s+hua)?\s*(?:mila|hai)?\b", "broken tamper seal opened package"),
    (r"\bparcel\b|\bpacket\b", "package bag"),
    (r"\b(?:ek\s+)?(?:cheez|item)\s+kam\s*(?:aayi|aaya)?\b|\bnahi\s+mila\b", "missing item"),
    (r"\bkya\s+karu\b|\bkya\s+karun\b|\bkya\s+karein\b", "what should i do"),
    (r"\b(?:kal|parso)\s+order\s+(?:kiya|kara)\b", "ordered yesterday"),
    (r"\b(?:abhi\s+tak\s+)?(?:paise|paisa)\s+wapas\s+nahi\s+(?:aaye|aaya|mila|mile)\b", "refund status pending not credited"),
    (r"\b(?:mera|meri)\s+order\s+(?:kaha|kahan|kidhar)\s+(?:hai|h)\b", "where is my order status"),
    (r"\babhi\s+tak\s+nahi\s+(?:aaya|aya|pohcha)\b", "late delivery not arrived order status"),
    (r"\b(?:refund|paise|paisa)\s+(?:kab|wapas)\s*(?:milega|milegi|aayega)?\b", "refund status timeline"),
    (r"\bpaise\s+wapas\b|\bpaisa\s+wapas\b", "refund"),
    (r"\border\s+cancel\s+(?:karna|krna|kardo|karo)\b", "cancel my order"),
    (r"\bmaine\s+vegetarian food\s+order\s+kiya\s+tha\b|\bmaine\s+veg\s+order\s+kiya\s+tha\b|\bveg\s+\w+\s+(?:mangwayi|order\s+ki)\b", "ordered veg vegetarian"),
    (r"\b(?:chicken|mutton|meat|non[\s-]*veg)\s+(?:nikal|nikla|aaya|aya|bheja|mila)\b", "received non-veg meat dietary violation wrong food"),
    (r"\bnon-veg\s+(?:aaya|aya|bheja|mila)\b", "received non-veg dietary violation wrong food"),
    (r"\bgalat\s+(?:khana|item|order)\b", "wrong item wrong food"),
    (r"\b(?:item|khana)\s+(?:kam|nahi\s+aaya|missing)\b", "missing item"),
    (r"\bkhana\s+(?:kharab|basi|thanda)\b", "food quality stale cold"),
    (r"\b(?:insaan|human|agent)\s+(?:se|ko)\s+(?:baat|connect)\b|\bbaat\s+karna\s+hai\b", "speak to human agent"),
    (r"\bshikayat\b", "complaint ticket"),
    (r"\brestaurant\s+ne\s+(?:order\s+)?cancel\b", "restaurant cancelled"),
]


class LanguageService:
    """Detects user language preference and normalizes noisy / multilingual inputs for NLU."""

    @staticmethod
    def detect_language(text: str) -> str:
        """Detect 'hi' (Hindi script), 'hinglish' (mixed Roman Hindi-English), or 'en' (English)."""
        if not text:
            return "en"
        if _DEVANAGARI_RE.search(text):
            return "hi"
        lower = text.lower()
        tokens = set(re.findall(r"[a-z-]+", lower))
        if tokens.intersection(_HINGLISH_MARKERS) or any(m in lower for m in ("kaha hai", "abhi tak", "kab milega", "nahi aya", "nahi aaya")):
            return "hinglish"
        return "en"

    @staticmethod
    def normalize_for_nlu(text: str) -> str:
        """Produce a clean English-augmented normalized string while leaving original text intact for display/LLM."""
        if not text:
            return ""
        # Strip emojis for clean matching while keeping alphanumeric/Devanagari/punctuation
        norm = text.lower()
        for pattern, replacement in _NORMALIZATION_RULES:
            norm = re.sub(pattern, replacement, norm, flags=re.IGNORECASE)
        norm = re.sub(r"\s+", " ", norm).strip()
        return norm

    @staticmethod
    def language_instruction(lang: str) -> str:
        """Instruction telling Gemini which language to respond in."""
        if lang == "hi":
            return (
                "HINDI ONLY (Devanagari script, e.g., 'कृपया खाना न खाएं और अपना Order ID साझा करें'). "
                "Translate guidance into natural Hindi while keeping Order IDs, Ticket IDs, amounts (₹), and timestamps exact."
            )
        if lang == "hinglish":
            return (
                "HINGLISH ONLY (Roman Hindi + English mix matching the customer, e.g., 'Agar seal tuti hai toh khana bilkul na khayein aur apna Order ID share karein'). "
                "Do NOT reply in pure English — use natural Roman Hindi phrasing (hai, karein, apna, kripya, agar, toh, na/mat) while keeping Order IDs, Ticket IDs, amounts (₹), and timestamps exact."
            )
        return "Reply in clear, friendly English."

    @staticmethod
    def localize_template(en_text: str, hi_text: str, hinglish_text: str, lang: str) -> str:
        """Pick localized text strictly preserving verified facts."""
        if lang == "hi":
            return hi_text
        if lang == "hinglish":
            return hinglish_text
        return en_text


language_service = LanguageService()
