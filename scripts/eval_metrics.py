"""Evaluation metric utilities for D&D fine-tuning quality assessment.

Provides token-level, format-level, and category-level metrics used by
the evaluation pipeline (04_evaluate.py).  All functions are pure and
rely only on the Python standard library (re, collections).
"""

import re
from collections import Counter, defaultdict


def calc_keyword_match_rate(
    reference: str, generated: str, keywords: list[str],
) -> float:
    """Return the fraction of reference-relevant keywords found in generated."""
    ref_low = reference.lower()
    relevant = [kw for kw in keywords if kw.lower() in ref_low]
    if not relevant:
        return 1.0
    gen_low = generated.lower()
    matched = sum(1 for kw in relevant if kw.lower() in gen_low)
    return matched / len(relevant)


def calc_response_completeness(generated: str) -> dict:
    """Assess emptiness and repetitiveness of a generated response."""
    result = {"is_empty": False, "is_repetitive": False, "word_count": 0}
    stripped = generated.strip()
    if len(stripped) < 10:
        result["is_empty"] = True
        return result
    words = stripped.split()
    result["word_count"] = len(words)
    if len(words) > 10:
        unique_ratio = len(set(w.lower() for w in words)) / len(words)
        if unique_ratio < 0.2:
            result["is_repetitive"] = True
    if len(words) > 15:
        trigrams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
        if len(set(trigrams)) / len(trigrams) < 0.5:
            result["is_repetitive"] = True
    return result


_DND_PATTERNS = [
    r"\bd\d+\b", r"\b\d+d\d+\b", r"\bAC\b", r"\bDC\b", r"\bHP\b",
    r"\bhit points?\b", r"\bsaving throws?\b", r"\battack rolls?\b",
    r"\bspell(?:s|casting)?\b", r"\b(?:str|dex|con|int|wis|cha)\b",
    r"\bstrength\b", r"\bdexterity\b", r"\bconstitution\b",
    r"\bintelligence\b", r"\bwisdom\b", r"\bcharisma\b",
    r"\bfeat\b", r"\bmodifier\b", r"\bbonus\b", r"\bdamage\b",
    r"\blevel\b", r"\bclass\b", r"\brace\b", r"\bskill check\b",
    r"\binitiative\b", r"\bflanking\b", r"\bgrapple\b",
    r"\bcritical hit\b", r"\bnatural \d+\b",
]


def calc_dnd_term_density(generated: str) -> float:
    """Return the density of D&D terminology in *generated* (matches / words)."""
    words = generated.split()
    if not words:
        return 0.0
    text_lower = generated.lower()
    total = sum(len(re.findall(p, text_lower, re.IGNORECASE)) for p in _DND_PATTERNS)
    return total / len(words)


def calc_token_f1(reference: str, generated: str) -> float:
    """Compute token-level F1 between reference and generated texts."""
    ref_tokens = reference.lower().split()
    gen_tokens = generated.lower().split()
    if not ref_tokens or not gen_tokens:
        return 0.0
    common = sum((Counter(ref_tokens) & Counter(gen_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(gen_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def calc_response_length_ratio(reference: str, generated: str) -> float:
    """Return word-count ratio of generated to reference (1.0 is ideal)."""
    return len(generated.split()) / max(len(reference.split()), 1)


def detect_format(text: str) -> dict:
    """Detect D&D-specific formatting features in *text*."""
    low = text.lower()
    has_dice = bool(re.search(r"\d*d\d+", low))
    has_roll = bool(re.search(r"\[.*?d\d+.*?\]\s*=\s*\d+", low))
    has_dc_ac = bool(re.search(r"vs\.?\s*ac|dc\s*\d+", low))
    rule_kw = ["level", "spell", "feat", "class", "bonus", "modifier"]
    has_rules = any(re.search(rf"\b{t}\b", low) for t in rule_kw)
    stat_kw = ["str", "dex", "con", "int", "wis", "cha"]
    has_stats = any(re.search(rf"\b{t}\b", low) for t in stat_kw)
    if has_dice or has_roll:
        fmt = "dice_roll"
    elif has_dc_ac or has_rules:
        fmt = "rule_citation"
    else:
        fmt = "general"
    return {
        "has_dice_notation": has_dice, "has_roll_result": has_roll,
        "has_dc_ac_ref": has_dc_ac, "has_rule_terms": has_rules,
        "has_stat_block": has_stats, "format_type": fmt,
    }


def calc_exact_match(reference: str, generated: str) -> bool:
    """Return True if reference and generated match after normalisation."""
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()
    return _norm(reference) == _norm(generated)


def classify_question_category(instruction: str) -> str:
    """Classify a D&D question into a broad category."""
    low = instruction.lower().strip()
    action_re = r"^i\s+(attack|cast|try|attempt|use|charge|shoot|throw|grapple|disarm)"
    if re.search(action_re, low):
        return "action_resolution"
    if re.search(r"\bspell\b|\bmagic\b|\bcantrip\b|\bslot\b", low):
        return "spell_magic"
    if re.search(r"\battack\b|\bdamage\b|\binitiative\b|\bcombat\b|\bac\b|\bhit\b", low):
        return "combat_rules"
    if re.search(r"\bcharacter\b|\brace\b|\bclass\b|\blevel\b|\bfeat\b|\bability\b", low):
        return "character"
    if re.search(r"\bweapons?\b|\barmou?r\b|\bshields?\b|\bequipment\b|\bitems?\b|\bgold\b", low):
        return "equipment"
    if re.search(r"\bmonsters?\b|\bcreatures?\b|\bdragons?\b|\bundead\b|\bbeasts?\b", low):
        return "monster"
    return "general_rules"


def calc_category_metrics(results: list[dict]) -> dict:
    """Aggregate per-category avg_token_f1, avg_length_ratio, format_match_rate.

    Each element of *results* must contain keys: instruction, reference, generated.
    """
    buckets: dict[str, list] = defaultdict(list)
    for r in results:
        cat = classify_question_category(r.get("instruction", ""))
        ref, gen = r.get("reference", ""), r.get("generated", "")
        ref_fmt = detect_format(ref)["format_type"]
        gen_fmt = detect_format(gen)["format_type"]
        buckets[cat].append({
            "token_f1": calc_token_f1(ref, gen),
            "length_ratio": calc_response_length_ratio(ref, gen),
            "format_match": 1.0 if ref_fmt == gen_fmt else 0.0,
        })
    out: dict[str, dict] = {}
    for cat, items in buckets.items():
        n = len(items)
        out[cat] = {
            "count": n,
            "avg_token_f1": sum(i["token_f1"] for i in items) / n,
            "avg_length_ratio": sum(i["length_ratio"] for i in items) / n,
            "format_match_rate": sum(i["format_match"] for i in items) / n,
        }
    return out
