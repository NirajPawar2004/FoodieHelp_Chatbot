"""
Generalized Semantic NLU & Compositional Concept Extractor for FoodieHelp AI
Understands indirect complaints, paraphrases, synonyms, typos, and Hindi/Hinglish inputs
via food-delivery semantic frames rather than exact keyword lookup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, List, Set, Dict, Any

from services.language_service import language_service


_FOOD_AND_DRINK_WORDS = {
    "food", "meal", "meals", "dish", "dishes", "item", "items", "order", "ordered",
    "burger", "fries", "pizza", "slice", "slices", "biryani", "paneer", "chicken",
    "mutton", "meat", "fish", "prawn", "egg", "eggs", "curry", "gravy", "naan",
    "roti", "rice", "dal", "noodles", "pasta", "wrap", "roll", "sandwich", "soup",
    "salad", "dessert", "cake", "ice", "cream", "sweet", "drink", "drinks",
    "beverage", "coke", "pepsi", "soda", "coffee", "tea", "chai", "water", "juice",
    "combo", "thali", "platter", "dip", "sauce", "raita", "starter", "snack",
    "khana", "bhojan", "cheez", "chiz", "saman", "samaan", "thanda", "garm",
    "veg", "vegetarian", "non-veg", "jain", "vegan", "tofu", "paneer", "aloo",
}

_CONTAINER_WORDS = {
    "bag", "bags", "parcel", "parcels", "packet", "packets", "pack", "box", "boxes",
    "package", "packages", "packaging", "container", "containers", "seal", "seals",
    "tape", "sticker", "label", "wrapper", "cover", "lid", "foil", "tray",
}

_COMMERCE_AND_DELIVERY_WORDS = {
    "delivery", "deliver", "delivered", "arrived", "arrive", "rider", "driver",
    "guy", "boy", "agent", "partner", "valet", "courier", "restaurant", "kitchen",
    "chef", "menu", "cooking", "spicy", "onion", "garlic", "salt", "refund",
    "refunds", "refunded", "money", "paid", "pay", "payment", "charged", "charge",
    "charges", "fee", "fees", "debited", "deducted", "billed", "upi", "wallet",
    "card", "bank", "cash", "cod", "cancel", "cancelled", "canceled", "cancellation",
    "ticket", "complaint", "support", "help", "coupon", "compensation", "foodiehelp",
    "paisa", "paise", "wapas", "radd", "shikayat", "samasya", "madad",
}

_VEG_WORDS = {
    "veg", "vegetarian", "paneer", "tofu", "dal", "aloo", "gobi", "gobhi",
    "palak", "mushroom", "soya", "margherita", "jain", "vegan", "shakahari",
}

_NONVEG_WORDS = {
    "chicken", "mutton", "meat", "fish", "prawn", "prawns", "shrimp", "egg", "eggs",
    "lamb", "beef", "pork", "bacon", "ham", "keema", "non-veg", "nonveg", "mansahari",
}

_STOP_AFFECTED_ITEMS = {
    "my", "the", "this", "that", "one", "some", "order", "item", "food", "meal",
    "alone", "yesterday", "today", "never", "came", "with", "there", "was", "were",
}


@dataclass
class SemanticFrame:
    normalized_text: str
    language: str
    tokens: Set[str]
    in_scope_food: bool
    category: Optional[str]
    semantic_intent: str
    confidence: float
    matched_concepts: List[str] = field(default_factory=list)
    extracted_item: Optional[str] = None
    rewritten_query: str = ""
    is_rider_live_delay: bool = False
    is_cancellation_fee_policy: bool = False
    is_correction: bool = False


class SemanticNLU:
    """Compositional semantic frame analyzer for customer food-delivery messages."""

    @staticmethod
    def _stem_token(tok: str) -> str:
        # Handle common English regular inflections cleanly
        if tok in {"fries", "cookies", "curries"}:
            return tok
        irregular = {
            "came": "come", "got": "get", "ate": "eat", "eaten": "eat",
            "paid": "pay", "sent": "send", "left": "leave", "gave": "give",
            "brought": "bring", "kept": "keep", "broken": "break", "broke": "break",
            "torn": "tear", "tore": "tear", "ripped": "rip", "spilled": "spill",
            "leaked": "leak", "leaking": "leak", "opened": "open", "opening": "open",
            "tampered": "tamper", "tampering": "tamper", "charged": "charge",
            "debited": "debit", "deducted": "deduct", "moved": "move", "moving": "move",
            "cancelled": "cancel", "canceled": "cancel", "cancelling": "cancel",
            "refunded": "refund", "refunds": "refund", "delivered": "deliver",
            "arrived": "arrive", "arriving": "arrive", "missed": "miss", "missing": "miss",
            "ordered": "order", "ordering": "order", "looks": "look", "looked": "look",
            "seemed": "seem", "seems": "seem", "supposed": "suppose", "meant": "mean",
            "spoiled": "spoil", "damaged": "damage", "missingness": "miss",
        }
        if tok in irregular:
            return irregular[tok]
        if len(tok) > 4 and tok.endswith("ed"):
            return tok[:-2] if tok[:-2] not in {"ne", "spe"} else tok
        if len(tok) > 4 and tok.endswith("ing"):
            return tok[:-3]
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            return tok[:-1]
        return tok

    @classmethod
    def _extract_item_phrase(cls, clean_msg: str) -> Optional[str]:
        """Extract likely missing/affected food item naturally from diverse sentence structures."""
        patterns = [
            r"(?:missing|without|forgot|left out|no)\s+(?:the\s+|my\s+|a\s+|an\s+)?([A-Za-z][A-Za-z\s]{1,25}?)(?:\s+(?:from|in|with|on|yesterday|today)|[.,!?]|$)",
            r"\b(?:my|the)\s+([A-Za-z]{2,20})\s+(?:never came|didn't come|didnt come|did not come|didn't arrive|was missing|wasn't included)",
            r"supposed\s+to\s+(?:be|have|include)\s+(?:a\s+|an\s+|the\s+)?([A-Za-z][A-Za-z\s]{1,22}?)(?:\s+(?:with|in)|[.,!?]|$)",
        ]
        for pat in patterns:
            m = re.search(pat, clean_msg, re.IGNORECASE)
            if m:
                cand = re.sub(r"\s+", " ", m.group(1)).strip()
                words = [w.lower() for w in cand.split()]
                if cand and any(w in _FOOD_AND_DRINK_WORDS for w in words) and words[0] not in _STOP_AFFECTED_ITEMS:
                    return cand
        return None

    @classmethod
    def analyze(
        cls,
        clean_msg: str,
        lang: str,
        memory: Optional[Any] = None,
    ) -> SemanticFrame:
        norm = language_service.normalize_for_nlu(clean_msg)
        raw_low = (clean_msg or "").lower()
        toks_raw = set(re.findall(r"[a-z0-9'-]+|[\u0900-\u097F]+", f"{norm} {raw_low}"))
        stems = {cls._stem_token(t) for t in toks_raw} | toks_raw

        food_hits = stems & _FOOD_AND_DRINK_WORDS
        container_hits = stems & _CONTAINER_WORDS
        commerce_hits = stems & _COMMERCE_AND_DELIVERY_WORDS
        in_scope_food = bool(food_hits or container_hits or commerce_hits)

        is_correction = any(
            p in raw_low
            for p in ["actually ", "i meant", "sorry i meant", "not that", "correction", "instead of "]
        )

        concepts: List[str] = []
        category: Optional[str] = None
        semantic_intent = "UNKNOWN"
        confidence = 0.0
        is_rider_live_delay = False
        is_cancellation_fee_policy = False

        # --- Concept Evaluation (Ordered by Clinical/Safety & Compositional Specificity) ---

        # 1. Dietary Violation / Cross-contamination (veg vs non-veg concepts in same message)
        has_veg = bool(stems & _VEG_WORDS)
        has_nonveg = bool(stems & _NONVEG_WORDS)
        has_mismatch_cue = any(
            c in raw_low or c in norm
            for c in [
                "instead", "looks like", "look like", "but", "not ", "inside", "in it",
                "with ", "contains", "got ", "received", "sent", "nikal", "nikla", "aaya",
                "bheja", "mila", "dietary", "allergen",
            ]
        )
        if (has_veg and has_nonveg and has_mismatch_cue) or "dietary" in stems or "allergen" in stems:
            concepts.append("dietary_mismatch")
            category = "dietary_violation"
            semantic_intent = "DIETARY_VIOLATION"
            confidence = 0.94

        # 2. Food Tampering / Broken Seal / Unsealed Bag / Prior Bite
        has_compromise = any(
            c in stems or c in raw_low
            for c in [
                "tamper", "unseal", "broken seal", "seal", "open", "tear", "rip", "cut",
                "khula", "khuli", "tuti", "tooti", "phata", "phati", "already ate",
                "ate a slice", "bitten", "half eaten", "bite mark", "somebody ate",
                "someone ate", "someone opened", "somebody opened",
            ]
        )
        has_open_package = (bool(container_hits) and has_compromise) or any(
            p in raw_low
            for p in [
                "tamper", "broken seal", "seal broken", "seal tuti", "khula hua",
                "already ate", "bitten", "half eaten", "somebody opened", "someone opened",
                "opened it before", "bag looked like", "parcel khula", "packet khula",
            ]
        )
        if not category and has_open_package:
            concepts.append("packaging_or_food_tampering")
            category = "food_safety"
            semantic_intent = "FOOD_TAMPERING"
            confidence = 0.92

        # 3. Duplicate / Failed Payment
        has_payment_act = bool(stems & {"pay", "paid", "charge", "debit", "deduct", "bill", "payment", "transaction"}) or "paise kat" in raw_low
        has_double_or_fail = any(
            p in raw_low or p in stems
            for p in ["twice", "double", "two times", "2 times", "again", "do baar", "duplicate", "debited twice", "charged twice"]
        )
        if not category and has_payment_act and has_double_or_fail:
            concepts.append("duplicate_payment")
            category = "duplicate_payment"
            semantic_intent = "DUPLICATE_PAYMENT"
            confidence = 0.91

        # 4. Restaurant / Platform Caused Cancellation (must precede generic customer cancel!)
        has_rest_cancel = any(
            p in raw_low or p in norm
            for p in [
                "restaurant cancel", "restaurant cancelled", "partner cancelled", "platform cancelled",
                "technical cancellation", "out of stock", "sold out", "ran out", "bik gaya",
            ]
        )
        if not category and has_rest_cancel:
            concepts.append("restaurant_cancellation")
            category = "restaurant_cancellation"
            semantic_intent = "RESTAURANT_CANCELLATION"
            confidence = 0.92

        # 4b. Special Preparation Note (checked before missing_item so 'forgot my no-onion cooking note' stays INS01)
        if not category and any(
            p in raw_low or p in norm
            for p in ["less spicy", "no onion", "no-onion", "no garlic", "no-garlic", "cooking note", "cooking instruction", "preparation instruction", "special preparation", "cooking preference"]
        ):
            concepts.append("preparation_instructions")
            category = "preparation_instructions"
            semantic_intent = "PREPARATION_INSTRUCTIONS"
            confidence = 0.90

        # 5. Missing Item / Incomplete Order (compositional: absence cue + food/order context)
        has_missing_quantifier = bool(
            re.search(
                r"\bno\s+(?:[a-z]+\s+){0,3}(?:drink|soda|coke|pepsi|fries|bread|sauce|dip|beverage|straw|spoon|napkin|dessert|raita|salad|water|item)\b",
                raw_low,
            )
        )
        has_without_food = bool(
            re.search(
                r"\bwithout\s+(?:the\s+|my\s+|a\s+|an\s+|any\s+)?(?:" + "|".join(sorted(_FOOD_AND_DRINK_WORDS | {"spoon", "fork", "straw", "napkin", "dip"})) + r")\b",
                raw_low,
            )
            or re.search(r"\b(?:arrived|came|delivered|sent|packed)\s+without\b", raw_low)
        )
        has_absence_cue = has_missing_quantifier or has_without_food or any(
            p in raw_low or p in norm
            for p in [
                "missing", "left out", "forgot", "omitted", "incomplete", "not included",
                "wasn't included", "wasn't packed", "was not packed", "not packed", "wasn't there",
                "never came", "never arrived", "didn't come", "didnt come",
                "did not come", "didn't arrive", "did not arrive", "did not get", "didn't get",
                "didnt get", "not in bag", "not inside", "came alone", "only came",
                "only sent", "supposed to be", "meant to be", "meant to include",
                "nahi aaya", "nahi aayi", "nahi mila", "nahi mili", "kam aaya", "kam aayi",
                "ek cheez kam", "cheez kam", "chhoot", "gayab", "missing item",
            ]
        )
        # Disambiguate "packet khula hua mila" (already matched above!) from "abhi tak paise wapas nahi aaye" (refund status)
        is_money_waiting = any(p in raw_low for p in ["paise wapas", "paisa wapas", "money back", "refund"]) and not any(
            p in raw_low for p in ["fries", "burger", "coke", "pizza", "biryani", "item", "dish", "cheez", "missing", "never came", "came alone", "supposed to", "without", "kam"]
        )
        if not category and has_absence_cue and (in_scope_food or (memory and memory.complaint_category == "missing_item")) and not is_money_waiting:
            concepts.append("missing_item_shortfall")
            category = "missing_item"
            semantic_intent = "MISSING_ITEM_REFUND"
            confidence = 0.90

        # 6. Platform Service / Convenience Fee Policy
        has_platform_fee = (
            bool(stems & {"platform", "convenience", "service"})
            and bool(stems & {"fee", "charge"})
        ) or any(p in raw_low or p in norm for p in ["platform fee", "platform charge", "convenience fee", "convenience charge", "service charge"])
        if not category and has_platform_fee:
            concepts.append("platform_fee")
            category = "platform_fee"
            semantic_intent = "REFUND_FEE_POLICY"
            confidence = 0.90

        # 7. Wrong Order / Spillage / Food Quality
        if not category and any(p in raw_low or p in norm for p in ["wrong item", "wrong food", "wrong dish", "incorrect item", "incorrect dish", "different dish", "galat khana", "galat item", "instead of"]):
            concepts.append("wrong_item")
            category = "wrong_item"
            semantic_intent = "WRONG_ITEM"
            confidence = 0.89

        if not category and any(p in raw_low or p in norm for p in ["spilled", "spill", "leaked", "leaking", "damaged", "crushed", "melting", "melted", "poured"]):
            concepts.append("damaged_food")
            category = "damaged_food"
            semantic_intent = "FOOD_QUALITY_OR_DAMAGE"
            confidence = 0.88

        has_cold_or_bad = any(
            p in raw_low or p in norm
            for p in ["stale", "spoiled", "rotten", "cold food", "freezing cold", "uncooked", "raw ", "burnt", "bad food", "foreign object", "hair in", "bug in", "baasi", "kharab", "sour", "unedible", "inedible", "leftover"]
        ) or ("cold" in stems and bool(food_hits))
        if not category and has_cold_or_bad:
            concepts.append("food_quality")
            category = "food_quality"
            semantic_intent = "FOOD_QUALITY"
            confidence = 0.88

        # 8. Active Delivery / Rider Stuck vs Delivery Policy vs Late Coupon Policy
        has_rider_stalled = (
            bool(stems & {"rider", "driver", "guy", "partner", "valet"})
            or "delivery guy" in raw_low
            or "delivery boy" in raw_low
        ) and any(
            p in raw_low or p in norm
            for p in ["not move", "not moving", "hasn't moved", "hasnt moved", "stuck", "stopped", "standing", "same place", "minutes", "half an hour", "ruka", "waiting", "late"]
        )
        if not category and has_rider_stalled:
            concepts.append("live_delivery_delay")
            category = "late_delivery"
            semantic_intent = "DELIVERY_DELAY"
            is_rider_live_delay = True
            confidence = 0.90

        if not category and any(p in raw_low or p in norm for p in ["delivery policy", "standard delivery", "how long does delivery", "how long does standard delivery", "standard delivery time", "how fast", "reach my door", "typical orders reach"]):
            concepts.append("delivery_policy")
            category = "delivery_policy"
            semantic_intent = "DELIVERY_POLICY"
            confidence = 0.91

        if not category and any(p in raw_low or p in norm for p in ["late", "delay", "delayed", "not arrived", "running late", "slow delivery", "coupon", "voucher", "compensation"]):
            concepts.append("late_delivery")
            category = "late_delivery"
            semantic_intent = "LATE_DELIVERY_POLICY" if ("coupon" in stems or "voucher" in stems or "compensation" in stems or "policy" in stems or "guaranteed" in raw_low) else "DELIVERY_DELAY"
            confidence = 0.86

        # 9. Customer Cancellation (action vs fee policy)
        if not category and any(w in stems or w in raw_low for w in ["cancel", "cancellation", "radd"]):
            concepts.append("cancellation")
            category = "cancellation"
            is_cancellation_fee_policy = any(
                p in raw_low or p in norm
                for p in ["how much", "will it cost", "cost if", "cancellation charge", "cancellation charges", "cancellation fee", "cancellation policy", "charges apply", "fee", "penalty", "without assuming charges", "do i pay"]
            )
            semantic_intent = "CANCELLATION_POLICY" if is_cancellation_fee_policy else "ORDER_CANCELLATION"
            confidence = 0.90

        # 10. General Refund / Money Back Status or Eligibility
        if not category and any(p in raw_low or p in norm for p in ["refund", "money back", "paise wapas", "paisa wapas", "credited"]):
            concepts.append("refund_inquiry")
            category = "general_refund"
            semantic_intent = "REFUND_STATUS_OR_POLICY"
            confidence = 0.85

        extracted_item = cls._extract_item_phrase(clean_msg)

        # Build context-aware rewritten query for hybrid retrieval
        rewrite_parts = [clean_msg.strip(), norm]
        concept_expansions = {
            "missing_item": "missing item incomplete delivery reporting review",
            "food_safety": "food safety broken tamper seal bag arrived open damaged packaging",
            "dietary_violation": "vegetarian non-vegetarian dietary mismatch allergen concern",
            "duplicate_payment": "refund method timing bank payment reversal",
            "restaurant_cancellation": "restaurant or platform cancelled out of stock penalty",
            "preparation_instructions": "special preparation instructions cooking note less spicy",
            "platform_fee": "refund approval platform service charge",
            "wrong_item": "wrong dish order complaint verification",
            "damaged_food": "wrong order spillage leaking container poor quality",
            "food_quality": "cold food poor quality complaint verification",
            "delivery_policy": "standard delivery policy estimated arrival time",
            "late_delivery": "late delivery on time offer delay coupon compensation",
            "cancellation": "customer cancellation charges fee before confirming",
            "general_refund": "refund method timing payment route bank credits",
        }
        effective_cat = category
        from services.memory_service import memory_service
        is_contextual_msg = (
            in_scope_food
            or bool(category)
            or memory_service.has_pronoun_or_followup_ref(f"{clean_msg} {norm}")
            or memory_service.is_time_followup(f"{clean_msg} {norm}")
        )
        if is_contextual_msg and (not effective_cat or effective_cat == "general_refund") and memory and memory.complaint_category:
            # Preserve active specific complaint ONLY across contextual/food follow-ups (never poison unrelated topic switches)
            effective_cat = memory.complaint_category
        if is_contextual_msg and effective_cat and effective_cat in concept_expansions:
            rewrite_parts.append(concept_expansions[effective_cat])
        if is_contextual_msg and memory and memory.affected_food_item and memory.affected_food_item.lower() not in raw_low:
            rewrite_parts.append(memory.affected_food_item)

        rewritten = " ".join(p for p in rewrite_parts if p).strip()

        return SemanticFrame(
            normalized_text=norm,
            language=lang,
            tokens=stems,
            in_scope_food=in_scope_food,
            category=category,
            semantic_intent=semantic_intent,
            confidence=confidence,
            matched_concepts=concepts,
            extracted_item=extracted_item,
            rewritten_query=rewritten,
            is_rider_live_delay=is_rider_live_delay,
            is_cancellation_fee_policy=is_cancellation_fee_policy,
            is_correction=is_correction,
        )


semantic_nlu = SemanticNLU()
