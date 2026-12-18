import pytest

from gateway.config import build_deployments
from gateway.models import Attempt, GatewayResult, Outcome, Tier
from gateway.router import Deployment
from gateway.providers import MockProvider
from gateway.settings import Settings


def test_settings_defaults_and_cleaning():
    s = Settings.from_env({"PRIVATE_TOKEN": "  tok \n", "LOG_FORMAT": "TEXT", "GROQ_API_KEY": " k1 ", "GROQ_API_KEY_3": "k3"})
    assert s.private_token == "tok" and s.log_format == "text" and s.log_level == "INFO"
    assert s.groq_keys == ("k1", "k3") and s.groq_small_model == "openai/gpt-oss-20b"
    assert not Settings.from_env({}).real_providers_configured


def test_build_deployments_from_settings_without_touching_os_environ():
    assert {d.name for d in build_deployments(Settings.from_env({}))} == {"small-a", "small-b", "large-a", "large-b"}
    mock = build_deployments(Settings.from_env({"GROQ_API_KEY": "k", "GATEWAY_PROVIDER": "mock"}))
    assert [d.name for d in mock][0] == "small-a"
    live = build_deployments(Settings.from_env({"GROQ_API_KEY": "k", "AZURE_OPENAI_API_KEY": "a",
                                                "AZURE_OPENAI_ENDPOINT": "https://x", "AZURE_OPENAI_DEPLOYMENT": "d"}))
    assert [d.name for d in live] == ["groq-small-k1", "groq-large-k1", "azure-large"]


def test_attempt_to_dict_omits_unset_fields_and_outcomes_are_plain_strings():
    a = Attempt("s1", Outcome.RATE_LIMITED, retry_after_s=5.0)
    assert a.to_dict() == {"deployment": "s1", "outcome": "rate_limited", "retry_after_s": 5.0}
    assert Outcome.OK == "ok" and Tier.LARGE == "large" and Tier.SMALL.other is Tier.LARGE


def test_deployment_coerces_tier_and_names_its_breaker():
    d = Deployment("x", "small", MockProvider("p", 0), "m", 1, 1)
    assert d.tier is Tier.SMALL and d.breaker.name == "x"


def test_gateway_result_is_keyword_only():
    with pytest.raises(TypeError):
        GatewayResult("text", "cache", Tier.SMALL)  # type: ignore[misc]
