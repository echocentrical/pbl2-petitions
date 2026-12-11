"""Lexicon check for the narrowed offensive_language rule: swearing, vulgar or crude words, and slurs.

Plain insults (idiot, useless, clown, scum, liar) do not count; words like these appear in
petitions Parliament published (see offensive_language_review.json). Masked and leet spellings
(f***, sh1t, b*stard, tw@t, w*nker) are resolved to the base word.

    from vulgar import vulgar_terms
    vulgar_terms("this is a f***ing joke")  # -> {'fuck'}
"""
import itertools
import re

TERMS = {
    'fuck': r"(f+u*c*k+|fuk|fck|fcuk|fook)(ing|in|n|ed|er|ers|s|wit|wits|head|heads|face|tard|tards|ery|ingly|up|ups)?|motherfuck(er|ers|ing)?|clusterfuck",
    'ffs/wtf': r"ffs|wtf|stfu",
    'shit': r"shat|shit(s|ty|tier|ting|ted|ter|ters|show|shows|hole|holes|house|houses|bag|bags|head|heads|load|loads|storm|stain|stains)?|apeshit|batshit|chickenshit|horseshit|bullshit(ting|ter|ters|s)?",
    'shite': r"shites?|gobshites?|shitey",
    'piss': r"piss(ed|ing|es|take|takes|taking|poor|head|heads|er)?|pisstake",
    'bollocks': r"bollocks?|bollox|bollocking",
    'bastard': r"bastards?|bastids?|barstewards?",
    'cunt': r"cunts?|cunting",
    'wanker': r"wank(er|ers|ing|s|ed|stain|stains)?",
    'twat': r"twats?|twatting",
    'arse': r"arse[sd]?|arsing|(arse|ass|a)holes?",
    'dickhead': r"dickheads?",
    'prick': r"pricks?",
    'tosser': r"tossers?",
    'knobhead': r"knobs?|knobheads?|knobends?|bellends?",
    'slag': r"slags?",
    'crap': r"crap(py|s|pier|ping|ped)?",
    'bitch': r"bitch(es|ing|y)?",
    'bugger': r"bugger(s|ed|ing|y)?",
}
TRX = {k: re.compile(r'(?:%s)\Z' % v) for k, v in TERMS.items()}
TOKEN = re.compile(r"[a-z0-9*@!#$]+")
LEET = str.maketrans({'1': 'i', '!': 'i', '0': 'o', '3': 'e', '@': 'a', '$': 's'})
# false positives: "finger prick", "sod 1", "Wang Fuk Court"
EXCL = re.compile(r"\b(finger|pin|heel|skin|needle)[- ]?pricks?\b|\bwang fuk\b|\bfuk court\b")
LEX = ['fuck', 'fucking', 'fuckin', 'fucked', 'fucker', 'fuckers', 'fuckwit', 'fucks', 'shit', 'shits',
       'shitty', 'shite', 'shithole', 'shitshow', 'bullshit', 'piss', 'pissed', 'pissing', 'pisstake',
       'bollocks', 'bastard', 'bastards', 'cunt', 'cunts', 'wanker', 'wankers', 'wank', 'twat', 'twats',
       'arse', 'arsehole', 'arseholes', 'asshole', 'dickhead', 'dickheads', 'prick', 'pricks', 'tosser',
       'tossers', 'knobhead', 'bellend', 'bugger', 'bitch', 'crap', 'slag']
_cache = {}


def _term(tok):
    if tok in _cache:
        return _cache[tok]
    t = tok.strip('!#$@.')
    cand = [t]
    if re.search(r"[*#!@$0-9]", t):
        lt = t.translate(LEET)
        cand.append(lt)
        if re.search(r"[*#]", lt) and re.match(r"[a-z]", lt):
            rx = re.compile(re.sub(r"[*#]", '[a-z]', re.escape(lt).replace(r'\*', '*').replace(r'\#', '#')) + r'\Z')
            cand += [w for w in LEX if rx.match(w)]
            n = len(re.findall(r"[*#]", lt))
            if n <= 2:
                for combo in itertools.product('abcdefghijklmnopqrstuvwxyz', repeat=n):
                    it = iter(combo)
                    cand.append(re.sub(r"[*#]", lambda m: next(it), lt))
    res = None
    if re.search('[a-z]', t):
        for c in cand:
            res = next((k for k, r in TRX.items() if r.match(c)), None)
            if res:
                break
    _cache[tok] = res
    return res


def vulgar_terms(text):
    return {x for x in map(_term, TOKEN.findall(EXCL.sub(' ', (text or '').lower()))) if x}
