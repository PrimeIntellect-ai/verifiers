"""Pi and Prime Agent share the models.json format and CLI prompt options."""

import json
import shlex

from verifiers.v1.configs.harness import skill_destination
from verifiers.v1.dialects.base import OPENAI_REASONING_PREFIXES
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.types import Messages


async def prepare_pi_args(
    harness: Harness,
    env: ExecutionEnv,
    *,
    api_key: str,
    base_url: str,
    api: str | None,
    compat: dict | None = None,
    provider_override: str | None = None,
) -> tuple[list[str], str | Messages | None]:
    provider, separator, model = env.ctx.model.partition("/")
    if provider_override or not separator:
        provider, model = provider_override or "openai", env.ctx.model
    entry = {
        "id": model,
        "input": ["text", "image"],
        "reasoning": env.ctx.sampling.reasoning_effort not in (None, "none")
        or model.rsplit("/", 1)[-1].startswith(OPENAI_REASONING_PREFIXES),
        **({"compat": compat} if compat else {}),
    }
    settings = {"baseUrl": base_url, "apiKey": api_key, "models": [entry]}
    if api:
        settings["api"] = api
    models = {"providers": {provider: settings}}
    await env.harness.write(f"{env.agent_dir}/models.json", json.dumps(models).encode())

    # Both agents include skill paths verbatim in the model prompt.
    skills_dir = f"{env.agent_dir}/skills"
    await harness.install_skills(env, skills_dir, mirror=True)
    args = ["--provider", provider, "--model", model]
    for skill in harness.config.skills:
        args += ["--skill", skill_destination(skill, skills_dir)]
    system, prompt = harness.resolve_prompt(env.data)
    if system:
        path = f"{env.agent_dir}/system-prompt.md"
        await env.harness.write(path, system.encode())
        args += ["--append-system-prompt", path]
    return args, prompt


async def install_wrapper(env: ExecutionEnv, name: str, command: list[str]) -> str:
    """Expose a fixed command as an executable for a supervisor that accepts a path."""
    path = f"{env.agent_dir}/{name}"
    source = f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n'
    await env.harness.write(path, source.encode())
    if (await env.harness.run(["chmod", "700", path], {})).exit_code:
        raise HarnessError(f"could not install {name} wrapper")
    return path
