"""Emergency keyword check: a safety net that runs before the router.

It never speaks. It only sends the call to the `emergency` node, where the LLM writes
the reply. It's there so an emergency still gets the right answer if the router is
slow, down, or misreads the sentence.

It prefers false alarms to misses: "chest pain ke liye kaunsa doctor hai?" also matches,
and that caller is told to call 108 / 112. For a clinic, that's the safer mistake.
"""

import re

_PATTERNS = [
    # breathing
    r"saa?ns\s+(nahi|nahin|nhi|nai|na)\b",
    r"saa?ns\s+(lene|le)\s+(me|mein|main|mai)\s+(dikkat|takleef|taklif|problem|pareshani)",
    r"\b(can'?t|cannot|not)\s+breath",
    r"सा(ं|ँ)स\s*(नहीं|नही|लेने)",
    # chest / heart
    r"(seene|sine|chhati|chhaati|chest)\s*(me|mein|main|mai)?\s*(dard|pain)",
    r"heart\s*attack",
    r"dil\s+ka\s+daura",
    r"(सीने|छाती)\s*में\s*दर्द",
    r"हार्ट\s*अटैक|दिल\s*का\s*दौरा",
    # unconscious / seizure / stroke
    r"\bbehosh",
    r"\bunconscious\b",
    r"\bfaint(ed)?\b",
    r"बेहोश",
    r"\bseizure\b|\bmirgi\b|daura\s+pa?d",
    r"दौरा\s*पड़",
    r"\bstroke\b|\blakwa\b",
    # bleeding / accident / poison
    r"khoon\s+(beh|bah|nikal|ruk\s+nahi)",
    r"(heavy|a\s+lot\s+of)\s+bleeding|bleeding\s+(a\s+lot|heavily|won'?t\s+stop)",
    r"खून\s*(बह|निकल)",
    r"\baccident\b",
    r"एक्सीडेंट|दुर्घटना",
    r"\bzeh?e?r\b|\bpoison",
    r"ज़हर|जहर",
    # self-harm
    r"suicid|khudkushi|khud\s*kushi|\bmar\s+jaana\s+chahta|overdose",
    r"आत्महत्या|खुदकुशी",
]

_EMERGENCY = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def sounds_like_emergency(text: str) -> bool:
    return bool(_EMERGENCY.search(" ".join(text.split())))
