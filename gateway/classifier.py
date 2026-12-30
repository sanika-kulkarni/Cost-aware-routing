"""Complexity classifier: cheap, deterministic, explainable (no LLM call on the hot path).

Score = weighted sum of signals, clipped to [0,1]. Route to large if score >= threshold (0.35; see docs/ROUTING.md for how it was chosen).
Trade-off: a heuristic costs ~0 ms/$0 but misclassifies edge cases; the router's
quality-escalation path (empty/refusal -> retry on large) is the safety net.
"""
from __future__ import annotations

import re

from .models import ChatRequest, Classification, Tier

REASONING = re.compile(
    r"\b(why|explain|analy[sz]e|compare|trade-?offs?|design|architect|prove|derive|"
    r"step[- ]by[- ]step|optimi[sz]e|evaluate|critique|strategy|root cause)\b", re.I)
CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|\bSELECT\b[^;]{1,500}?\bFROM\b|=>|#include|\bimport \w+", re.I | re.S)
MATH = re.compile(r"[∑∫√]|\b(integral|derivative|theorem|probability|matrix|equation|eigen\w*|gradient|"
                  r"determinant|convergen\w*|logarithm)\b", re.I)
# Verbs that demand a *worked argument*, not a lookup. Length-independent: "Prove X." is 5 words and still hard.
STRONG = re.compile(r"\b(prove|derive|root cause|pros and cons|justification)\b", re.I)
# Ambiguous in everyday speech ("recommend a book", "should I use affect or effect"): weak alone, decisive only with other signals.
SOFT_STRONG = re.compile(r"\b(justify|recommend|argue|walk me through|which would you (pick|choose)|should (i|we))\b", re.I)
# Engineering-work verbs. Add weight on their own and stack with CODE when a snippet is attached.
CODE_TASK = re.compile(r"\b(implement|refactor|debug|find the bug|rewrite|thread-?safe|lock-?free|concurren\w*)\b", re.I)
MULTI = re.compile(r"\b(first|then|finally|additionally|and also|step \d)\b", re.I)
SIMPLE = re.compile(r"^(what is|who is|when (is|was)|define|translate|summari[sz]e|capital of|hi\b|hello\b)", re.I)

# Indian-language signals. Plain substrings (no \b word boundaries misbehave around Indic combining marks).
# Starter lists covering Hindi/Marathi, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi, Urdu, Odia;
# worth a native-speaker review before relying on them.
REASONING_IN = re.compile("|".join([
    "समझाओ|समझाइए|तुलना|विश्लेषण|क्यों|चरण दर चरण|स्पष्ट करा|टप्प्याटप्प्याने",   # hi, mr
    "ব্যাখ্যা|তুলনা|বিশ্লেষণ|কেন|ধাপে ধাপে",                                   # bn
    "விளக்கு|ஒப்பிடு|பகுப்பாய்வு|ஏன்|படிப்படியாக",                              # ta
    "వివరించు|పోల్చండి|విశ్లేషించు|ఎందుకు|దశలవారీగా",                          # te
    "ವಿವರಿಸಿ|ಹೋಲಿಸಿ|ವಿಶ್ಲೇಷಿಸಿ|ಏಕೆ|ಹಂತ ಹಂತವಾಗಿ",                              # kn
    "വിശദീകരിക്കുക|താരതമ്യം|വിശകലനം|എന്തുകൊണ്ട്|ഘട്ടം ഘട്ടമായി",             # ml
    "સમજાવો|સરખામણી|વિશ્લેષણ|શા માટે|પગલું દ્વારા પગલું",                       # gu
    "ਸਮਝਾਓ|ਤੁਲਨਾ|ਵਿਸ਼ਲੇਸ਼ਣ|ਕਿਉਂ|ਕਦਮ ਦਰ ਕਦਮ",                                    # pa
    "وضاحت|موازنہ|تجزیہ|کیوں|مرحلہ وار",                                        # ur
    "ବୁଝାଇ|ତୁଳନା|ବିଶ୍ଳେଷଣ|କାହିଁକି",                                              # or
]))
SIMPLE_IN = re.compile("|".join([
    "क्या है|कौन है|राजधानी|अनुवाद|काय आहे",   # hi, mr
    "কী|রাজধানী",                                # bn
    "என்ன|தலைநகரம்",                              # ta
    "ఏమిటి|రాజధాని",                              # te
    "ಏನು|ರಾಜಧಾನಿ",                                 # kn
    "എന്താണ്|തലസ്ഥാനം",                            # ml
    "શું છે|રાજધાની",                              # gu
    "ਕੀ ਹੈ|ਰਾਜਧਾਨੀ",                               # pa
    "کیا ہے|دارالحکومت",                           # ur
    "କ'ଣ|ରାଜଧାନୀ",                                 # or
]))


MAX_SCAN_CHARS = 20_000   # regex signals look at the start and end of a longer prompt, bounding time on the event loop


class ComplexityClassifier:
    def __init__(self, threshold: float = 0.35):
        self.threshold = threshold

    def classify(self, req: ChatRequest) -> Classification:
        # Explicit caller override wins (useful for evals and for sensitive workloads).
        if req.model == "frontier":
            req.model = "large"  # accept the old alias
        if req.model in ("small", "large"):
            tier = Tier(req.model)
            return Classification(1.0 if tier is Tier.LARGE else 0.0, tier, ["forced by caller"])

        text = req.last_user_text()
        words = len(text.split())
        if len(text) > MAX_SCAN_CHARS:
            text = text[:MAX_SCAN_CHARS // 2] + "\n" + text[-MAX_SCAN_CHARS // 2:]
        score, why = 0.0, []

        if words > 150:
            score += 0.30; why.append(f"long prompt ({words} words)")
        elif words > 50:
            score += 0.15; why.append(f"medium prompt ({words} words)")
        if CODE.search(text):
            score += 0.30; why.append("contains code")
        if MATH.search(text):
            score += 0.25; why.append("math content")
        if STRONG.search(text):
            score += 0.35; why.append("demands a worked argument (prove/derive/justify/...)")
        if SOFT_STRONG.search(text):
            score += 0.20; why.append("advice/argument phrasing")
        if CODE_TASK.search(text):
            score += 0.20; why.append("engineering task verb")
        n = len(REASONING.findall(text)) + len(REASONING_IN.findall(text))
        if n:
            score += min(0.2 * n, 0.5); why.append(f"{n} reasoning keyword(s)")
        if MULTI.search(text) or (text.count("?") + text.count("？") + text.count("؟")) > 1:
            score += 0.15; why.append("multi-part request")
        if len(req.messages) > 8:
            score += 0.10; why.append("long conversation")
        if (SIMPLE.search(text.strip()) or SIMPLE_IN.search(text)) and words < 25:
            score -= 0.25; why.append("simple lookup pattern")

        score = max(0.0, min(1.0, score))
        tier = Tier.LARGE if score >= self.threshold else Tier.SMALL
        return Classification(round(score, 2), tier, why or ["no complexity signals"])
