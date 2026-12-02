"""
Hinglish Romanizer for HyperClip Subtitles.
Converts Devanagari Hindi text into high-impact, natural Roman Hinglish as typed
by creators and viewers across YouTube Shorts, Instagram Reels, and gaming livestreams.

Preserves English words, numbers, and punctuation.
"""

import re
import unicodedata
from typing import Dict, List, Optional

# Comprehensive colloquial dictionary of the most common spoken Hindi/Hinglish words
# (Matches the exact spelling conventions used by Indian creators and audiences)
COLLOQUIAL_HINGLISH: Dict[str, str] = {
    # Pronouns & Demonstratives
    "मैं": "main", "मुझे": "mujhe", "मुझको": "mujhko", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere",
    "तू": "tu", "तुझे": "tujhe", "तुझको": "tujhko", "तेरा": "tera", "तेरी": "teri", "तेरे": "tere",
    "तुम": "tum", "तुम्हें": "tumhe", "तुम्हारे": "tumhare", "तुम्हारा": "tumhara", "तुम्हारी": "tumhari",
    "आप": "aap", "आपको": "aapko", "आपका": "aapka", "आपकी": "aapki", "आपके": "aapke",
    "हम": "hum", "हमें": "humein", "हमको": "humko", "हमारा": "hamara", "हमारी": "hamari", "हमारे": "hamare", "हमने": "humne",
    "यह": "ye", "ये": "ye", "वह": "wo", "वो": "wo",
    "इस": "is", "इसे": "ise", "इसको": "isko", "इसका": "iska", "इसकी": "iski", "इसके": "iske", "इसमें": "ismein",
    "उस": "us", "उसे": "use", "उसको": "usko", "उसका": "uska", "उसकी": "uski", "उसके": "uske", "उसमें": "usmein",
    "इन": "in", "इन्हें": "inhein", "इनको": "inko", "इनका": "inka", "इनकी": "inki", "इनके": "inke", "इनमें": "inmein",
    "उन": "un", "उन्हें": "unhein", "उनको": "unko", "उनका": "unka", "उनकी": "unki", "उनके": "unke", "उनमें": "unmein",
    "अपना": "apna", "अपनी": "apni", "अपने": "apne", "सब": "sab", "सभी": "sabhi",
    "कोई": "koi", "कुछ": "kuch", "कौन": "kaun", "किस": "kis", "किसे": "kise", "किसका": "kiska", "किसकी": "kiski",

    # Conjunctions & Particles
    "है": "hai", "हैं": "hain", "हो": "ho", "हूँ": "hoon", "था": "tha", "थी": "thi", "थे": "the",
    "नहीं": "nahi", "ना": "na", "मत": "mat",
    "और": "aur", "या": "ya", "लेकिन": "lekin", "मगर": "magar", "पर": "par",
    "भी": "bhi", "तो": "to", "ही": "hi", "तक": "tak", "से": "se", "में": "mein", "पे": "pe",
    "का": "ka", "के": "ke", "की": "ki", "को": "ko", "ने": "ne",
    "क्योंकि": "kyunki", "क्यों": "kyun", "इसलिए": "isliye", "अगर": "agar", "जब": "jab", "तब": "tab",
    "कब": "kab", "अब": "ab", "यहाँ": "yahan", "वहाँ": "wahan", "कहाँ": "kahan", "जहाँ": "jahan",
    "इधर": "idhar", "उधर": "udhar", "किधर": "kidhar", "जिधर": "jidhar",
    "कैसे": "kaise", "कैसा": "kaisa", "कैसी": "kaisi",
    "वैसे": "waise", "वैसा": "waisa", "वैसी": "waisi",
    "जैसे": "jaise", "जैसा": "jaisa", "जैसी": "jaisi",
    "ऐसे": "aise", "ऐसा": "aisa", "ऐसी": "aisi",

    # Common Streamer & Conversational Vocab
    "भाई": "bhai", "भैया": "bhaiya", "अरे": "are", "यार": "yaar", "अबे": "abe", "ओए": "oye",
    "बहुत": "bahut", "बढ़िया": "badhiya", "अच्छा": "accha", "अच्छी": "acchi", "अच्छे": "acche",
    "मजा": "maza", "मजे": "maze", "पागल": "pagal", "खतरनाक": "khatarnak", "जबरदस्त": "zabardast",
    "बिल्कुल": "bilkul", "एकदम": "ekdum", "शायद": "shayad", "हमेशा": "hamesha", "कभी": "kabhi",
    "पहले": "pehle", "पहला": "pehla", "पहली": "pehli", "बाद": "baad", "जल्दी": "jaldi", "धीरे": "dheere",
    "ऊपर": "upar", "नीचे": "neeche", "अंदर": "andar", "बाहर": "bahar", "सामने": "saamne", "पीछे": "peeche",
    "थोड़ा": "thoda", "थोड़ी": "thodi", "थोड़े": "thode", "ज्यादा": "zyada", "कम": "kam",
    "पूरा": "poora", "पूरी": "poori", "पूरे": "poore", "सही": "sahi", "गलत": "galat",
    "बात": "baat", "बातें": "baatein", "काम": "kaam", "नाम": "naam", "लोग": "log", "लोगो": "logo", "हाल": "haal",
    "बंदा": "banda", "बंदे": "bande", "बंदों": "bandon", "लड़का": "ladka", "लड़के": "ladke",
    "गेम": "game", "गेमप्ले": "gameplay", "प्लेयर": "player", "शॉट": "shot", "किल": "kill",
    "गन": "gun", "बंदूक": "bandook", "गोली": "goli", "गाड़ी": "gaadi", "गाड़ी": "gaadi", "घर": "ghar",
    "रश": "rush", "प्लीज": "please", "ओपी": "OP", "नूब": "noob", "हैकर": "hacker", "जोन": "zone",
    "रिवाइव": "revive", "डैमेज": "damage", "हेल्थ": "health", "लूट": "loot", "ड्रॉप": "drop",
    "स्कोप": "scope", "हेडशॉट": "headshot", "क्लच": "clutch", "कैंपर": "camper", "टीम": "team",
    "मैच": "match", "लाइव": "live", "स्ट्रीम": "stream", "वीडियो": "video", "चैनल": "channel",
    "दोस्त": "dost", "सर": "sir", "मैडम": "madam",

    # Verbs - Common forms
    "कर": "kar", "करना": "karna", "करते": "karte", "करता": "karta", "करती": "karti", "करो": "karo", "करें": "karein", "करेगा": "karega", "करेंगे": "karenge", "किया": "kiya", "किए": "kiye", "की": "ki",
    "रहा": "raha", "रही": "rahi", "रहे": "rahe",
    "होना": "hona", "होता": "hota", "होती": "hoti", "होते": "hote", "हुआ": "hua", "हुई": "hui", "हुए": "hue", "होगा": "hoga", "होगी": "hogi", "होंगे": "honge",
    "जा": "ja", "जाना": "jana", "जाता": "jata", "जाती": "jati", "जाते": "jate", "जाओ": "jao", "जाएं": "jaayein", "जाइए": "jaiye", "जाएगा": "jayega", "जाएंगे": "jayenge", "गया": "gaya", "गई": "gayi", "गए": "gaye",
    "आ": "aa", "आना": "aana", "आता": "aata", "आती": "aati", "आते": "aate", "आओ": "aao", "आइए": "aaiye", "आएगा": "aayega", "आएंगे": "aayenge", "आया": "aaya", "आयी": "aayi", "आए": "aaye",
    "देख": "dekh", "देखना": "dekhna", "देखता": "dekhta", "देखती": "dekhti", "देखते": "dekhte", "देखो": "dekho", "देखिए": "dekhiye", "देखा": "dekha", "देखे": "dekhe",
    "बोल": "bol", "बोलना": "bolna", "बोलता": "bolta", "बोलती": "bolti", "बोलते": "bolte", "बोलो": "bolo", "बोलिए": "boliye", "बोला": "bola", "बोले": "bole",
    "सुन": "sun", "सुनना": "sunna", "सुनता": "sunta", "सुनती": "sunti", "सुनते": "sunte", "सुनो": "suno", "सुनिए": "suniye", "सुना": "suna", "सुने": "sune",
    "ले": "le", "लेना": "lena", "लेता": "leta", "लेती": "leti", "लेते": "lete", "लो": "lo", "लीजिए": "lijiye", "लिया": "liya", "लिए": "liye", "ली": "lee",
    "दे": "de", "देना": "dena", "देता": "deta", "देती": "deti", "देते": "dete", "दो": "do", "दीजिए": "dijiye", "दिया": "diya", "दिए": "diye", "दी": "dee",
    "मार": "maar", "मारना": "maarna", "मारो": "maaro", "मारा": "maara", "मारे": "maare", "मारेंगे": "maarenge",
    "रुक": "ruk", "रुकना": "rukna", "रुको": "ruko", "रुका": "ruka", "रुके": "ruke",
    "चल": "chal", "चलना": "chalna", "चलो": "chalo", "चला": "chala", "चले": "chale",
    "भाग": "bhaag", "भागना": "bhaagna", "भागो": "bhaago", "भागा": "bhaaga", "भागे": "bhaage",
    "बैठ": "baith", "बैठना": "baithna", "बैठो": "baitho", "बैठा": "baitha", "बैठे": "baithe",
    "उठ": "uth", "उठना": "uthna", "उठो": "utho", "उठा": "utha", "उठे": "uthe",
    "समझ": "samajh", "समझना": "samajhna", "समझो": "samajho", "समझा": "samjha", "समझे": "samjhe",
    "पता": "pata", "मालूम": "maloom", "चाहिए": "chahiye", "लग": "lag", "लगा": "laga", "लगी": "lagi", "लगे": "lage"
}

# Devanagari Unicode character maps
VOWELS = {
    '\u0905': 'a', '\u0906': 'aa', '\u0907': 'i', '\u0908': 'ee', '\u0909': 'u', '\u090A': 'oo',
    '\u090B': 'ri', '\u090F': 'e', '\u0910': 'ai', '\u0913': 'o', '\u0914': 'au'
}

MATRAS = {
    '\u093E': 'a',   # ा
    '\u093F': 'i',   # ि
    '\u0940': 'ee',  # ी
    '\u0941': 'u',   # ु
    '\u0942': 'oo',  # ू
    '\u0943': 'ri',  # ृ
    '\u0947': 'e',   # े
    '\u0948': 'ai',  # ै
    '\u094B': 'o',   # ो
    '\u094C': 'au',  # ौ
}

CONSONANTS = {
    '\u0915': 'k', '\u0916': 'kh', '\u0917': 'g', '\u0918': 'gh', '\u0919': 'ng',
    '\u091A': 'ch', '\u091B': 'chh', '\u091C': 'j', '\u091D': 'jh', '\u091E': 'ny',
    '\u091F': 't', '\u0920': 'th', '\u0921': 'd', '\u0922': 'dh', '\u0923': 'n',
    '\u0924': 't', '\u0925': 'th', '\u0926': 'd', '\u0927': 'dh', '\u0928': 'n',
    '\u092A': 'p', '\u092B': 'ph', '\u092C': 'b', '\u092D': 'bh', '\u092E': 'm',
    '\u092F': 'y', '\u0930': 'r', '\u0932': 'l', '\u0935': 'v',
    '\u0936': 'sh', '\u0937': 'sh', '\u0938': 's', '\u0939': 'h',
    # Nukta forms
    '\u0958': 'q', '\u0959': 'kh', '\u095A': 'g', '\u095B': 'z',
    '\u095C': 'd', '\u095D': 'dh', '\u095E': 'f', '\u095F': 'y'
}

MODIFIERS = {
    '\u0902': 'n',  # Anusvara (ं)
    '\u0901': 'n',  # Chandrabindu (ँ)
    '\u0903': 'h',  # Visarga (ः)
}

VIRAMA = '\u094D'  # Halant (्)
NUKTA = '\u093C'   # Nukta (़)

def has_devanagari(text: str) -> bool:
    """Returns True if string contains any Devanagari character (U+0900 to U+097F)."""
    return any('\u0900' <= ch <= '\u097F' for ch in text)

def _transliterate_devanagari_word(word: str) -> str:
    """
    Phonetically transliterates a Devanagari word into Roman script
    applying natural Hindi schwa deletion.
    """
    # Normalize NFC and replace nukta combos
    norm = unicodedata.normalize('NFC', word)
    norm = norm.replace('क़', '\u0958').replace('ख़', '\u0959').replace('ग़', '\u095A') \
               .replace('ज़', '\u095B').replace('ड़', '\u095C').replace('ढ़', '\u095D') \
               .replace('फ़', '\u095E').replace('य़', '\u095F').replace(NUKTA, '')

    result = []
    n = len(norm)
    i = 0

    while i < n:
        ch = norm[i]

        if ch in VOWELS:
            result.append(VOWELS[ch])
            i += 1
        elif ch in CONSONANTS:
            cons = CONSONANTS[ch]
            # Check what follows this consonant
            nxt = norm[i + 1] if i + 1 < n else None

            if nxt == VIRAMA:
                # Halant: no vowel after consonant
                result.append(cons)
                i += 2
            elif nxt in MATRAS:
                # Followed by matra: matra vowel replaces inherent 'a'
                matra_val = MATRAS[nxt]
                result.append(cons + matra_val)
                i += 2
            elif nxt in MODIFIERS:
                # Followed by modifier (anusvara/chandrabindu)
                result.append(cons + 'a' + MODIFIERS[nxt])
                i += 2
            else:
                # Consonant with inherent vowel:
                # Apply Hindi schwa-deletion: if at the end of word, omit trailing 'a'
                # Unless it's a single-letter word or special case
                is_end_of_word = (i + 1 == n) or (i + 2 == n and norm[i + 1] in MODIFIERS)
                if is_end_of_word and len(norm) > 1:
                    result.append(cons)
                else:
                    result.append(cons + 'a')
                i += 1
        elif ch in MODIFIERS:
            result.append(MODIFIERS[ch])
            i += 1
        elif ch in MATRAS:
            result.append(MATRAS[ch])
            i += 1
        else:
            # Punctuation or non-Devanagari characters (e.g. English letters, digits)
            result.append(ch)
            i += 1

    roman = "".join(result)
    # Clean up double 'a's at word boundaries (e.g. 'kaa' -> 'ka' if colloquial)
    roman = re.sub(r'([bcdfghjklmnpqrstvwxyz])aa$', r'\1a', roman)
    return roman

def to_hinglish(text: str) -> str:
    """
    Translates or transliterates Devanagari text into natural Roman Hinglish.
    Preserves English words, numbers, and symbols.
    Example:
        'नमस्ते भाई' -> 'namaste bhai'
        'क्या बात है' -> 'kya baat hai'
        'shot' -> 'shot'
    """
    if not text or not has_devanagari(text):
        return text

    # Split punctuation and tokens
    tokens = re.findall(r"[\w\u0900-\u097F]+|[^\w\s\u0900-\u097F]+|\s+", text, re.UNICODE)
    out_tokens = []

    for token in tokens:
        if not has_devanagari(token):
            out_tokens.append(token)
            continue

        # Check colloquial dictionary first
        norm_key = unicodedata.normalize('NFC', token.strip()).replace(NUKTA, '')
        if norm_key in COLLOQUIAL_HINGLISH:
            out_tokens.append(COLLOQUIAL_HINGLISH[norm_key])
        else:
            # Fall back to phonetic transliterator
            romanized = _transliterate_devanagari_word(token)
            out_tokens.append(romanized)

    return "".join(out_tokens)
