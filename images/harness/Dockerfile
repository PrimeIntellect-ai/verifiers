# syntax=docker/dockerfile:1
FROM docker.io/library/python:3.14-slim-bookworm AS dependencies
COPY --from=docker.io/library/node:24.24.0-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=docker.io/library/node:24.24.0-bookworm-slim /usr/local/lib/node_modules /usr/local/lib/node_modules
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /usr/local/bin/
# Keep the image compatible with the evaluator's wheel, including offline MCP
# installs. Each session uploads its own code so images only ship dependencies.
RUN --mount=type=bind,source=pyproject.toml,target=/vf/pyproject.toml \
    ln -sf /usr/local/bin/node /usr/local/bin/nodejs \
 && ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends curl ca-certificates git libfuse2 \
 && rm -rf /var/lib/apt/lists/* \
 && uv pip install --system --no-cache -r /vf/pyproject.toml \
      "agent-client-protocol==1.1.0" "fusepy==3.0.1"
RUN useradd --uid 10001 --user-group --create-home --home-dir /var/tmp/vf-home --shell /bin/bash vf-harness

FROM dependencies AS base
USER 10001

FROM dependencies AS antigravity
ARG VERSION=1.6.2-4793453788397568
ARG SHA512_X86_64=12aa870b1774d590c5ab26fb688b8b7b660aa18d2bdb8682b52c8a1ca9a0d553c5ca4410ab28974e16a1a98b987b81e5526a337210dc9d0d94703a753390a7f0
ARG SHA512_ARM64=659275ca323c8c7925179032e7cf364cb7574a6e400dfb7a7e470fd6e87185ca26a7f2ca46061497e743632676ebff918f1e37ac87793326eceb101086cc851a
RUN dir="/var/tmp/vf-antigravity/${VERSION}" \
 && case "$(uname -m)" in \
      x86_64|amd64) relpath="linux-x64/cli_linux_x64.tar.gz"; sha="$SHA512_X86_64" ;; \
      arm64|aarch64) relpath="linux-arm/cli_linux_arm64.tar.gz"; sha="$SHA512_ARM64" ;; \
      *) exit 1 ;; \
    esac \
 && mkdir -p "$dir/bin" \
 && curl -fsSL --retry 5 --retry-all-errors "https://storage.googleapis.com/antigravity-public/antigravity-cli/${VERSION}/${relpath}" -o /tmp/agy.tar.gz \
 && printf '%s  /tmp/agy.tar.gz\n' "$sha" | sha512sum -c - \
 && tar -xzf /tmp/agy.tar.gz -C "$dir/bin" antigravity \
 && mv "$dir/bin/antigravity" "$dir/bin/agy" \
 && chmod +x "$dir/bin/agy" \
 && rm -f /tmp/agy.tar.gz \
 && chmod -R a+rX "/var/tmp/vf-antigravity"
USER 10001

FROM dependencies AS archipelago
ARG VERSION=888cfeef61d2b2244e9db2abd33d4241aa155c85
ARG ACP_VERSION=1.1.0
RUN dir="/var/tmp/vf-archipelago" \
 && mkdir -p "$dir" \
 && curl -fsSL --retry 5 --retry-max-time 60 "https://codeload.github.com/Mercor-Intelligence/archipelago/tar.gz/${VERSION}" -o /tmp/archipelago.tar.gz \
 && extract="$(mktemp -d)" \
 && tar -xzf /tmp/archipelago.tar.gz -C "$extract" \
 && cp -a "$extract"/*/agents/. "$dir/" \
 && rm -rf /tmp/archipelago.tar.gz "$extract" \
 && UV_PYTHON_INSTALL_DIR="$dir/python" UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy \
      uv sync --project "$dir" --python 3.13 --frozen --no-default-groups --no-install-project \
 && UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy \
      uv pip install --python "$dir/.venv/bin/python" --no-cache "agent-client-protocol==${ACP_VERSION}" \
 && rm -rf /tmp/uv-cache \
 && test -x "$dir/.venv/bin/python" \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS claude-code
ARG VERSION=2.1.353
ARG ACP_VERSION=0.119.0
RUN dir="/var/tmp/vf-claude-agent-acp-${VERSION}-${ACP_VERSION}" \
 && npm install --prefix "$dir/packages" --no-audit --no-fund --omit=dev \
      "@anthropic-ai/claude-code@${VERSION}" \
      "@agentclientprotocol/claude-agent-acp@${ACP_VERSION}" \
 && bin="$dir/packages/node_modules/.bin" \
 && test -f "$bin/claude" && test -x "$bin/claude" \
 && test -f "$bin/claude-agent-acp" && test -x "$bin/claude-agent-acp" \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS codex
ARG VERSION=0.179.0
ARG ACP_VERSION=2.16.1
RUN dir="/var/tmp/vf-codex-${VERSION}-${ACP_VERSION}" \
 && mkdir -p "$dir/acp" \
 && cd "$dir/acp" \
 && printf '{"overrides":{"@agentclientprotocol/codex-acp":{"@openai/codex":"%s"}}}\n' "$VERSION" > package.json \
 && npm install --ignore-scripts --no-audit --no-fund --omit=dev \
      "@agentclientprotocol/codex-acp@${ACP_VERSION}" \
      "@openai/codex@${VERSION}" \
 && test -f node_modules/.bin/codex && test -x node_modules/.bin/codex \
 && test -f node_modules/.bin/codex-acp && test -x node_modules/.bin/codex-acp \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS deepseek
ARG VERSION=0.3.0-rc.4
RUN dir="/var/tmp/vf-deepseek-${VERSION}" \
 && npm install --prefix "$dir" --no-audit --no-fund \
      "@deepseek-ai/dsh@${VERSION}" \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS hermes-agent
ARG VERSION=v1.0.8
RUN dir="/var/tmp/vf-hermes-agent-${VERSION}" \
 && mkdir -p "$dir" \
 && curl -fsSL --retry 5 --retry-max-time 60 "https://codeload.github.com/NousResearch/hermes-agent/tar.gz/refs/tags/${VERSION}" -o /tmp/hermes.tar.gz \
 && tar -xzf /tmp/hermes.tar.gz --strip-components=1 -C "$dir" \
 && rm -f /tmp/hermes.tar.gz \
 && sed -i '/^_REASONING_CARRIER_ROUTES: tuple = (/a\    (frozenset({RC, RD}), frozenset({"custom"}), ()),' \
      "$dir/agent/message_sanitization.py" \
 && grep -qF '(frozenset({RC, RD}), frozenset({"custom"}), ()),' "$dir/agent/message_sanitization.py" \
 && sed -i 's/_is_claude_platform_endpoint(url)),/_is_claude_platform_endpoint(url) or (isinstance(model, str) and "claude" in model.lower())),/' \
      "$dir/agent/anthropic_thinking_policy.py" \
 && grep -qF '"claude" in model.lower()' "$dir/agent/anthropic_thinking_policy.py" \
 && sed -i 's/), "third_party")/), "minimax")/' \
      "$dir/agent/anthropic_thinking_policy.py" \
 && grep -qF '), "minimax")' "$dir/agent/anthropic_thinking_policy.py" \
 && sed -i 's/if b.get("signature") else out/if isinstance(b.get("signature"), str) else out/' \
      "$dir/agent/anthropic_message_convert.py" \
 && grep -qF 'if isinstance(b.get("signature"), str) else out' "$dir/agent/anthropic_message_convert.py" \
 && sed -i 's/signed = b.get("data") if is_redacted else b.get("signature")/signed = bool(b.get("data")) if is_redacted else isinstance(b.get("signature"), str)/' \
      "$dir/agent/anthropic_message_convert.py" \
 && grep -qF 'signed = bool(b.get("data")) if is_redacted else isinstance(b.get("signature"), str)' "$dir/agent/anthropic_message_convert.py" \
 && sed -i 's/return (re\.sub(r"\[^a-zA-Z0-9_-]", "_", tool_id) if tool_id else "") or "tool_0"/return tool_id or "tool_0"/' \
      "$dir/agent/anthropic_message_convert.py" \
 && grep -qF 'return tool_id or "tool_0"' "$dir/agent/anthropic_message_convert.py" \
 && UV_CACHE_DIR=/tmp/uv-cache uv sync --project "$dir" --python 3.14 --locked --no-dev --extra acp --extra mcp --extra anthropic \
 && rm -rf /tmp/uv-cache \
 && test -x "$dir/.venv/bin/python" \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS kimi-code
ARG VERSION=2.10.2
RUN dir="/var/tmp/vf-kimi-code" \
 && npm install --prefix "$dir" --ignore-scripts --no-audit --no-fund --omit=dev \
      "@moonshot-ai/kimi-code@${VERSION}" \
 && test -f "$dir/node_modules/.bin/kimi" && test -x "$dir/node_modules/.bin/kimi" \
 && npm cache clean --force \
 && case "$(uname -m)" in \
      x86_64) target=x86_64-unknown-linux-musl; sha=253ad0fd5fef0d64cba56c70dccdacc1916d4ed70ad057cc525fcdb0c3bbd2a7 ;; \
      aarch64|arm64) target=aarch64-unknown-linux-gnu; sha=15f8cc2fab12d88491c54d49f38589922a9d6a7353c29b0a0856727bcdf80754 ;; \
      *) exit 1 ;; \
    esac \
 && curl -fsSL --retry 5 --retry-all-errors "https://github.com/BurntSushi/ripgrep/releases/download/15.0.0/ripgrep-15.0.0-${target}.tar.gz" -o /tmp/rg.tar.gz \
 && echo "$sha  /tmp/rg.tar.gz" | sha256sum -c - \
 && mkdir -p "$dir/bin" \
 && tar -xzf /tmp/rg.tar.gz --strip-components=1 -C "$dir/bin" "ripgrep-15.0.0-${target}/rg" \
 && rm -f /tmp/rg.tar.gz \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS mini-swe-agent
ARG VERSION=3.1.0
RUN uv venv --python /usr/local/bin/python3 /var/tmp/vf-mini-swe-agent/venv \
 && UV_CACHE_DIR=/tmp/uv-cache uv pip install --python /var/tmp/vf-mini-swe-agent/venv/bin/python --no-cache \
      "mini-swe-agent==${VERSION}" "litellm[proxy]==1.110.0" \
 && rm -rf /tmp/uv-cache \
 && test -x /var/tmp/vf-mini-swe-agent/venv/bin/python \
 && chmod -R a+rX /var/tmp/vf-mini-swe-agent
USER 10001

FROM dependencies AS openclaw
ARG VERSION=2026.12.17
RUN <<'SH'
set -eu
dir="/var/tmp/vf-openclaw-${VERSION}"
npm install --prefix "$dir" --no-audit --no-fund --omit=dev "openclaw@${VERSION}"
set -- "$dir"/node_modules/openclaw/dist/transcript-sanitize-*.mjs
[ "$#" -eq 1 ] && [ -f "$1" ] || exit 1
node - "$1" <<'NODE'
const fs = require("node:fs");
const file = process.argv[2];
if (fs.statSync(file).size > 1_000_000) throw new Error("OpenClaw transcript sanitizer exceeds the replay patch size limit");
const source = fs.readFileSync(file, "utf8");
const item = source.match(/(\w+)\.summary!==void 0&&!Array\.isArray\(\1\.summary\)/)?.[1];
if (!item) throw new Error("could not locate OpenClaw reasoning summary validation");
const patches = [
    [
        "const OPAQUE_REPLAY_TOKEN_RE=/^[A-Za-z0-9+/_-]+={0,2}$/;",
        "const OPAQUE_REPLAY_TOKEN_RE=/^[A-Za-z0-9+/_-]+={0,2}(?:[.][A-Za-z0-9+/_-]+={0,2})*$/;",
    ],
    ["type:`reasoning`,summary:[],", "type:`reasoning`,summary:" + item + ".summary??[],"],
];
let patched = source;
for (const [before, after] of patches) patched = patched.replaceAll(before, after);
if (!patches.every(([, after]) => patched.includes(after))) {
    throw new Error("OpenClaw transcript sanitizer does not match replay patch");
}
fs.writeFileSync(file, patched);
NODE
test -x "$dir/node_modules/.bin/openclaw"
npm cache clean --force
chmod -R a+rX "$dir"
SH
USER 10001

FROM dependencies AS opencode
ARG VERSION=2.6.6
RUN dir="/var/tmp/vf-opencode/${VERSION}" \
 && npm install --prefix "$dir" --no-audit --no-fund --omit=dev "@opencode/cli@${VERSION}" \
 && test -x "$dir/node_modules/.bin/opencode" \
 && npm cache clean --force \
 && chmod -R a+rX "/var/tmp/vf-opencode"
USER 10001

FROM dependencies AS pi
ARG VERSION=1.10.0
ARG ACP_VERSION=0.0.36
RUN packages="/var/tmp/vf-pi/mcp" \
 && npm install --prefix "$packages" --ignore-scripts --no-audit --no-fund --omit=dev \
      "@earendil-works/pi-coding-agent@${VERSION}" \
      "pi-acp@${ACP_VERSION}" \
 && bin="$packages/node_modules/.bin" \
 && test -f "$bin/pi" && test -x "$bin/pi" \
 && test -f "$bin/pi-acp" && test -x "$bin/pi-acp" \
 && npm cache clean --force \
 && chmod -R a+rX "/var/tmp/vf-pi"
USER 10001

FROM dependencies AS prime-agent
ARG VERSION=f607828c5d60fb5d49470f638a214855f30857ff
ARG RELEASE_VERSION=0.10.10
RUN dir="/var/tmp/vf-prime-agent" \
 && prefix="$dir/$VERSION" \
 && case "$(uname -m)" in \
      x86_64) platform=linux-x64; sha=e9296ca88b4a452d2557b43121d9ef13854ea879cf64cb4bd2a92adc73c2a8e2 ;; \
      aarch64|arm64) platform=linux-arm64; sha=b4e87d833e01f18b890d3d49a8f5a1ba2b69a3ddd5b1591b19b9873a60f85527 ;; \
      *) exit 1 ;; \
    esac \
 && mkdir -p "$prefix/bin" \
 && curl -fsSL --retry 5 --retry-all-errors "https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v${RELEASE_VERSION}/prime-agent-${RELEASE_VERSION}-${platform}.tar.gz" -o /tmp/pa.tgz \
 && echo "$sha  /tmp/pa.tgz" | sha256sum -c - \
 && tar -xzf /tmp/pa.tgz -C "$prefix/bin" \
 && rm -f /tmp/pa.tgz \
 && test -f "$prefix/bin/prime-agent-runtime/src/rlm/mcp.py" \
 && test -x "$prefix/bin/prime-agent" \
 && test "$("$prefix/bin/prime-agent" --version)" = "$RELEASE_VERSION" \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS rlm
ARG VERSION=d536846044f5a7a3ee1f11f3d3046774124cef2b
RUN hash=$(printf '%s' "$VERSION" | sha256sum | cut -d' ' -f1) \
 && dir="/var/tmp/vf-rlm-${hash}" \
 && mkdir -p "$dir/checkout" \
 && curl -fsSL --retry 5 --retry-max-time 60 "https://codeload.github.com/PrimeIntellect-ai/nano-rlm/tar.gz/${VERSION}" -o /tmp/rlm.tar.gz \
 && tar -xzf /tmp/rlm.tar.gz --strip-components=1 -C "$dir/checkout" \
 && rm -f /tmp/rlm.tar.gz \
 && UV_CACHE_DIR=/tmp/uv-cache UV_TOOL_BIN_DIR="$dir/bin" UV_TOOL_DIR="$dir/tools" \
      uv tool install --python /usr/local/bin/python3 --editable "$dir/checkout" --with "mcp~=1.28" \
 && rm -rf /tmp/uv-cache \
 && test -x "$dir/bin/rlm" \
 && chmod -R a+rX "$dir"
USER 10001

FROM dependencies AS stirrup
ARG VERSION=1a5d5e282a5a7e993f53382bb27da283ab39d6cf
RUN UV_PYTHON_INSTALL_DIR=/var/tmp/vf-stirrup/python UV_CACHE_DIR=/tmp/uv-cache \
      uv venv --python 3.13 /var/tmp/vf-stirrup/venv \
 && UV_CACHE_DIR=/tmp/uv-cache uv pip install --python /var/tmp/vf-stirrup/venv/bin/python \
      "stirrup[mcp] @ https://github.com/ArtificialAnalysis/Stirrup/archive/${VERSION}.tar.gz" \
      "mcp==1.30.0" \
      "agent-client-protocol==1.1.0" \
 && rm -rf /tmp/uv-cache \
 && test -x /var/tmp/vf-stirrup/venv/bin/python \
 && chmod -R a+rX /var/tmp/vf-stirrup
USER 10001
