"""Build one model client per role from the experiment settings."""

import os

import openai

from trustsim.config import MOCK_PROVIDER, LLMSettings
from trustsim.llm.client import LLMClient, LLMSetupError, OpenAICompatibleClient, UsageMeter
from trustsim.llm.mock import MockLLMClient


def build_clients(settings: LLMSettings, meter: UsageMeter) -> dict[str, LLMClient]:
    """A client for every role, each on its own provider (see LLMSettings.provider_for). Every
    provider in use needs its API key before any call is made. The mock provider needs no key
    and makes no network calls."""
    by_provider: dict[str, list[str]] = {}
    for role in settings.roles:
        by_provider.setdefault(settings.provider_for(role), []).append(role)
    clients: dict[str, LLMClient] = {}
    for name, roles in by_provider.items():
        if name == MOCK_PROVIDER:
            mock = MockLLMClient(meter)
            clients.update({role: mock for role in roles})
            continue
        provider = settings.providers[name]
        api_key = os.environ.get(provider.api_key_env, "").strip()
        if not api_key:
            raise LLMSetupError(
                f"{provider.api_key_env} is not set; export it before a live run that uses "
                f"{name} (for {', '.join(roles)}), or use --mock"
            )
        sdk = openai.OpenAI(
            api_key=api_key,
            base_url=provider.base_url,
            max_retries=settings.max_retries,
            timeout=settings.timeout_seconds,
        )
        for role in roles:
            clients[role] = OpenAICompatibleClient(
                sdk, settings.roles[role], provider.token_limit_param, meter
            )
    return {role: clients[role] for role in settings.roles}
