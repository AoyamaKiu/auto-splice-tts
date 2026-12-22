"""Rough English Phonics -> Mandarin Pinyin homophone converter (3-tier)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..aligner.pinyin_utils import SyllableTable

_TABLE = SyllableTable()
_LEGAL_SYLS = set(_TABLE.entries.keys())

_HOTWORDS: dict[str, list[str]] = {
    "hello": ["ha1", "lou2"],
    "hi": ["hai1"],
    "world": ["wo4", "er3", "de5"],
    "minecraft": ["mai4", "ke4", "la1", "fu1", "te4"],
    "nice": ["nai4", "si1"],
    "good": ["gu3", "de5"],
    "very": ["wei1", "li4"],
    "yes": ["ye1", "si1"],
    "no": ["nou4"],
    "ok": ["ou1", "kei1"],
    "okay": ["ou1", "kei1"],
    "boss": ["bo4", "si1"],
    "bug": ["ba1", "ge5"],
    "mod": ["mo2", "de5"],
    "creeper": ["ku3", "li4", "pa4"],
    "zombie": ["zang1", "bi4"],
    "steve": ["si1", "ti2", "fu1"],
    "diamond": ["dai4", "meng4", "de5"],
    "super": ["su1", "po4"],
    "power": ["pao1", "er5"],
    "game": ["gei1", "mu3"],
    "play": ["pu3", "lei4"],
    "sorry": ["suo1", "li4"],
    "thank": ["san1", "ke4"],
    "thanks": ["san1", "ke4", "si5"],
    "you": ["you4"],
    "what": ["wo4", "te4"],
    "wow": ["wa1", "o5"],
    "oh": ["ou1"],
    "yeah": ["ye4"],
    "bye": ["bai4"],
    "holy": ["hou1", "li4"],
    "water": ["wo1", "te4"],
    "fire": ["fei1", "er5"],
    "ice": ["ai4", "si1"],
    "dragon": ["zhua1", "gen1"],
    "king": ["qing1"],
    "start": ["si1", "da4", "te5"],
    "stop": ["si1", "tao4", "pu5"],
    "go": ["gou4"],
    "cool": ["ku4", "er5"],
    "love": ["la1", "fu5"],
    "stupid": ["si1", "tu1", "bi4", "de5"],
    "things": ["xin1", "si5"],
    "auto": ["ao4", "tou5"],
    "stone": ["si1", "dong1"],
    "rlcraft": ["a4", "er5", "ke4", "la1", "fu1", "te4"],
}

_LETTER_PINYIN: dict[str, list[str]] = {
    "A": ["ei1"],
    "B": ["bi4"],
    "C": ["xi1"],
    "D": ["di4"],
    "E": ["yi4"],
    "F": ["ai1", "fu5"],
    "G": ["ji4"],
    "H": ["ai1", "chi5"],
    "I": ["ai4"],
    "J": ["zhei4"],
    "K": ["kei1"],
    "L": ["ai1", "er5"],
    "M": ["ai1", "mu3"],
    "N": ["en1"],
    "O": ["ou1"],
    "P": ["pi4"],
    "Q": ["qiu1"],
    "R": ["a4", "er5"],
    "S": ["ai1", "si5"],
    "T": ["ti4"],
    "U": ["you1"],
    "V": ["wei1"],
    "W": ["da2", "bu5", "liu1"],
    "X": ["ai1", "ke4", "si5"],
    "Y": ["wai4"],
    "Z": ["zei4"],
}

_PHONICS_CHUNKS: list[tuple[str, list[str]]] = [
    ("tion", ["shen4"]),
    ("sion", ["shen4"]),
    ("ight", ["ai4", "te5"]),
    ("igh", ["ai4"]),
    ("ing", ["ying1"]),
    ("ang", ["ang1"]),
    ("ong", ["weng1"]),
    ("ung", ["ang1"]),
    ("tch", ["chi1"]),
    ("oo", ["wu1"]),
    ("ee", ["yi1"]),
    ("ea", ["yi1"]),
    ("ou", ["ao1"]),
    ("ow", ["ao1"]),
    ("ai", ["ai1"]),
    ("ay", ["ai1"]),
    ("ei", ["ei1"]),
    ("ey", ["ei1"]),
    ("au", ["ao4"]),
    ("aw", ["ao4"]),
    ("oi", ["o1", "yi5"]),
    ("oy", ["o1", "yi5"]),
    ("ar", ["a1", "er5"]),
    ("er", ["er5"]),
    ("ir", ["er5"]),
    ("ur", ["er5"]),
    ("or", ["o1", "er5"]),
    ("qu", ["kua1"]),
    ("ph", ["fu1"]),
    ("sh", ["shi1"]),
    ("ch", ["chi1"]),
    ("th", ["si1"]),
    ("wh", ["wu1"]),
    ("ck", ["ke4"]),
]

_ONSET_MAP = {
    "b": "b", "p": "p", "m": "m", "f": "f", "d": "d", "t": "t",
    "n": "n", "l": "l", "g": "g", "k": "k", "h": "h", "j": "j",
    "r": "r", "s": "s", "z": "z", "c": "k", "w": "w", "y": "y",
    "v": "w", "q": "k",
}

_VOWEL_MAP = {
    "a": "a", "e": "ei", "i": "i", "o": "ou", "u": "u", "y": "i",
}

_CODA_SYL = {
    "b": "bu5", "c": "ke5", "d": "de5", "f": "fu5", "g": "ge5",
    "h": "", "j": "ji5", "k": "ke5", "l": "er5", "m": "mu5",
    "n": "en5", "p": "pu5", "q": "ke5", "r": "er5", "s": "si5",
    "t": "te5", "v": "fu5", "w": "wu5", "x": "ke5", "z": "zi5",
}


def _repair_syllable(base: str, tone: str = "1") -> str:
    """Guarantee a valid Mandarin syllable from zh_syllables.json."""
    if base in _LEGAL_SYLS:
        return f"{base}{tone}"

    repairs = {
        "bi": "bi", "pi": "pi", "mi": "mi", "fi": "fei", "vi": "wei",
        "wi": "wei", "yi": "yi", "ki": "qi", "gi": "ji", "hi": "hei",
        "ji": "ji", "si": "si", "zi": "zi", "ci": "ci", "ri": "ri",
        "fai": "fei", "vai": "wai", "wai": "wai", "yai": "ya",
        "bou": "bo", "pou": "pou", "mou": "mou", "fou": "fou",
        "vou": "wo", "wou": "wo", "you": "you", "jou": "jiu",
        "kou": "kou", "gou": "gou", "hou": "hou", "dou": "dou",
        "tou": "tou", "nou": "nou", "lou": "lou", "sou": "sou",
        "zou": "zou", "cou": "cou", "rou": "rou",
        "bu": "bu", "pu": "pu", "mu": "mu", "fu": "fu", "vu": "wu",
        "wu": "wu", "yu": "yu", "ju": "ju", "qu": "qu", "xu": "xu",
        "ku": "ku", "gu": "gu", "hu": "hu", "du": "du", "tu": "tu",
        "nu": "nu", "lu": "lu", "su": "su", "zu": "zu", "cu": "cu",
        "ru": "ru", "be": "bo", "pe": "po", "me": "me", "fe": "fo",
        "ve": "wei", "we": "wei", "ye": "ye", "je": "jie", "ke": "ke",
        "ge": "ge", "he": "he", "de": "de", "te": "te", "ne": "ne",
        "le": "le", "se": "se", "ze": "ze", "ce": "ce", "re": "re",
        "bei": "bei", "pei": "pei", "mei": "mei", "fei": "fei",
        "vei": "wei", "wei": "wei", "yei": "ye", "jei": "jie",
        "kei": "kei", "gei": "gei", "hei": "hei", "dei": "dei",
        "tei": "tei", "nei": "nei", "lei": "lei", "sei": "sei",
        "zei": "zei", "cei": "cei", "rei": "rui",
        "va": "wa", "ja": "jia", "qa": "qia", "xa": "xia",
        "ti": "ti", "di": "di", "ni": "ni", "li": "li",
    }
    if base in repairs and repairs[base] in _LEGAL_SYLS:
        return f"{repairs[base]}{tone}"

    # Strip leading consonant if combination is invalid (e.g. "kua" valid, "jua" -> "gua" or "a")
    for k in range(1, len(base)):
        sub = base[k:]
        if sub in _LEGAL_SYLS:
            return f"{sub}{tone}"
    if base and base[0] in _CODA_SYL and _CODA_SYL[base[0]]:
        return _CODA_SYL[base[0]]
    return f"yi{tone}"


def _phonics_fallback(word: str) -> list[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return []
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]

    out: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # 1. Greedy multi-letter phonics chunks
        matched_chunk = False
        for chunk, syls in _PHONICS_CHUNKS:
            if w.startswith(chunk, i):
                for s in syls:
                    base, tone = s[:-1], s[-1]
                    out.append(_repair_syllable(base, tone))
                i += len(chunk)
                matched_chunk = True
                break
        if matched_chunk:
            continue

        ch = w[i]
        # 2. Consonant + Vowel pair
        if ch in _ONSET_MAP and i + 1 < n and w[i + 1] in _VOWEL_MAP:
            onset = _ONSET_MAP[ch]
            vow = _VOWEL_MAP[w[i + 1]]
            cand = f"{onset}{vow}"
            i += 2
            # Absorb trailing n/ng if legal
            if i + 1 < n and w[i : i + 2] == "ng" and f"{cand}ng" in _LEGAL_SYLS:
                cand = f"{cand}ng"
                i += 2
            elif i < n and w[i] == "n" and (i + 1 == n or w[i + 1] not in _VOWEL_MAP) and f"{cand}n" in _LEGAL_SYLS:
                cand = f"{cand}n"
                i += 1
            out.append(_repair_syllable(cand, "1"))
            continue

        # 3. Standalone vowel
        if ch in _VOWEL_MAP:
            vow = _VOWEL_MAP[ch]
            if vow == "i":
                vow = "yi"
            elif vow == "u":
                vow = "wu"
            out.append(_repair_syllable(vow, "1"))
            i += 1
            continue

        # 4. Standalone coda consonant
        coda = _CODA_SYL.get(ch, "")
        if coda:
            out.append(coda)
        i += 1

    return out


def english_to_pinyin(word: str) -> list[str]:
    """Convert an English word or acronym into legal tonal Mandarin pinyin syllables."""
    clean = re.sub(r"[^A-Za-z]", "", word)
    if not clean:
        return []

    low = clean.lower()
    if low in _HOTWORDS:
        return list(_HOTWORDS[low])

    # All-caps 2-5 letter acronym -> letter-by-letter spelling
    if clean.isupper() and 2 <= len(clean) <= 5:
        res: list[str] = []
        for ch in clean:
            res.extend(_LETTER_PINYIN.get(ch, []))
        return res

    return _phonics_fallback(low)
