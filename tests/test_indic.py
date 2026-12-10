"""Indian-language behaviour: cache tokenisation, native digits, and classifier keywords."""
import pytest

from gateway.cache import SemanticCache, _TOK, normalize
from gateway.classifier import ComplexityClassifier
from gateway.models import ChatMessage, ChatRequest


def _tier(text):
    return ComplexityClassifier().classify(ChatRequest(messages=[ChatMessage(role="user", content=text)])).tier


def test_matras_do_not_split_words():
    assert _TOK.findall("नमस्ते दुनिया") == ["नमस्ते", "दुनिया"]
    assert _TOK.findall("தமிழ்நாடு") == ["தமிழ்நாடு"]


def test_native_digits_normalise_to_ascii():
    assert normalize("२ + ३") == "2 + 3"
    assert normalize("১২৩") == "123"


QUESTIONS = [
    "भारत की राजधानी क्या है?",
    "ভারতের রাজধানী কী?",
    "இந்தியாவின் தலைநகரம் என்ன?",
    "భారతదేశ రాజధాని ఏమిటి?",
    "ಭಾರತದ ರಾಜಧಾನಿ ಏನು?",
    "ഇന്ത്യയുടെ തലസ്ഥാനം എന്താണ്?",
    "ભારતની રાજધાની શું છે?",
    "ਭਾਰਤ ਦੀ ਰਾਜਧਾਨੀ ਕੀ ਹੈ?",
    "بھارت کا دارالحکومت کیا ہے؟",
]


@pytest.mark.parametrize("q", QUESTIONS)
def test_exact_repeat_hits_cache_in_every_script(q):
    c = SemanticCache()
    c.store("", q, {"a": 1})
    assert c.lookup("", q)[0] == {"a": 1}
    assert c.lookup("", q)[1] > 0.99


@pytest.mark.parametrize("q", QUESTIONS)
def test_simple_lookup_routes_small(q):
    assert _tier(q) == "small"


def test_native_and_ascii_digits_are_the_same_question_but_different_numbers_miss():
    c = SemanticCache()
    c.store("", "२ + २ कितना होता है", {"a": 4})
    assert c.lookup("", "2 + 2 कितना होता है")[0] == {"a": 4}
    assert c.lookup("", "२ + ३ कितना होता है")[0] is None


@pytest.mark.parametrize("q", [
    "B-trees और LSM-trees की तुलना करो और चरण दर चरण समझाओ कि डेटाबेस कौन सा क्यों चुनते हैं",
    "ಬೆಂಗಳೂರು ಮತ್ತು ಮೈಸೂರು ಹೋಲಿಸಿ ಮತ್ತು ಏಕೆ ಎಂದು ವಿವರಿಸಿ",
])
def test_reasoning_prompts_route_large(q):
    assert _tier(q) == "large"
