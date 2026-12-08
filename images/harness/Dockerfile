# syntax=docker/dockerfile:1
FROM docker.io/library/python:3.14-bookworm AS base
COPY --from=docker.io/library/node:24.22.3-bookworm /usr/local/bin/node /usr/local/bin/node
COPY --from=docker.io/library/node:24.22.3-bookworm /usr/local/lib/node_modules /usr/local/lib/node_modules
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /usr/local/bin/
# Keep Dockerfile base lean with core ACP/chat runner and split session server packages.
RUN ln -sf /usr/local/bin/node /usr/local/bin/nodejs \
 && ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends curl ca-certificates git libfuse2 \
 && rm -rf /var/lib/apt/lists/* \
 && uv pip install --system --no-cache \
      "agent-client-protocol==0.12.1" \
      "openai>=2.54.0,<3.0.0" \
      "mcp==2.3.0" \
      "httpx>=0.27.0" \
      "httpx2>=2.12.0" \
      "tenacity>=8.5.0" \
      "certifi" \
      "packaging" \
      "fusepy==3.0.1" \
      "aiohttp>=3.14.1" \
      "pydantic>=2.12.3" \
      "prime-pydantic-config[toml]>=0.4.3" \
      "prime-sandboxes>=0.5.20" \
      "orjson>=3.10.0" \
      "loguru>=0.7.0" \
      "tomli-w>=1.0.0" \
      "numpy>=2.1.0" \
      "anthropic>=1.0.0" \
      "renderers>=0.2.1.dev17"

# Bake the `verifiers/` source tree + matching content digest (`/var/tmp/vf-src-<digest>/.ready`)
# and precompile bytecode so `HarnessSessionHandle` skips uploading the source overlay when the
# host's `verifiers/` matches the baked image (falls back to uploading the overlay on any mismatch).
COPY verifiers /tmp/vf-baked-verifiers/verifiers
RUN python3 - <<'PY' \
 && rm -rf /tmp/vf-baked-verifiers
import compileall, hashlib, os, shutil
from pathlib import Path

src_root = Path("/tmp/vf-baked-verifiers")
pkg_root = src_root / "verifiers"
files = {
    path.relative_to(src_root).as_posix(): path.read_bytes()
    for path in pkg_root.rglob("*")
    if path.is_file()
    and "__pycache__" not in path.parts
    and path.suffix not in {".pyc", ".pyo"}
}
hasher = hashlib.sha256()
for rel, data in sorted(files.items()):
    hasher.update(rel.encode())
    hasher.update(data)
digest = hasher.hexdigest()[:16]
dest = Path(f"/var/tmp/vf-src-{digest}")
shutil.copytree(
    pkg_root,
    dest / "verifiers",
    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
)
compileall.compile_dir(dest / "verifiers", quiet=1)
(dest / ".ready").touch()
for root, dirs, fnames in os.walk(dest):
    os.chmod(root, 0o755)
    for fname in fnames:
        os.chmod(os.path.join(root, fname), 0o644)
print(f"Baked verifiers source into {dest} ({len(files)} files)")
PY

FROM base AS antigravity
ARG VERSION=1.5.23-4790387785728000
RUN dir="/var/tmp/vf-antigravity/${VERSION}" \
 && case "$(uname -m)" in \
      x86_64|amd64) relpath="linux-x64/cli_linux_x64.tar.gz"; sha="cc4e39f1b45ea810ffebb0616d0d411202462429078fc95bd70ca944f6d9845c55b07c2a768107b19460aa8b7cdd83ec6894d050d43eba56dcee36414ca88397" ;; \
      arm64|aarch64) relpath="linux-arm/cli_linux_arm64.tar.gz"; sha="88cae256113f33260a6bff218c23e69724f07d2e62a50637b0195b5082abd73e7d2189fde58ed7ee8d6014b1720e71feab529f9a3579ddc26834c3c9eeeaa4e3" ;; \
      *) exit 1 ;; \
    esac \
 && mkdir -p "$dir/bin" \
 && curl -fsSL --retry 5 --retry-all-errors "https://storage.googleapis.com/antigravity-public/antigravity-cli/${VERSION}/${relpath}" -o /tmp/agy.tar.gz \
 && printf '%s  /tmp/agy.tar.gz\n' "$sha" | sha512sum -c - \
 && tar -xzf /tmp/agy.tar.gz -C "$dir/bin" antigravity \
 && mv "$dir/bin/antigravity" "$dir/bin/agy" \
 && chmod +x "$dir/bin/agy" \
 && rm -f /tmp/agy.tar.gz \
 && touch "$dir/.ready" \
 && chmod -R a+rX "/var/tmp/vf-antigravity"

FROM base AS browser-use
ARG VERSION=0.1.13
RUN uv pip install --system --no-cache "browser-harness==${VERSION}"

FROM base AS claude-code
ARG VERSION=2.1.327
ARG ACP_VERSION=0.108.1
RUN dir="/var/tmp/vf-claude-agent-acp-${VERSION}-${ACP_VERSION}" \
 && npm install --prefix "$dir/packages" --no-audit --no-fund --omit=dev \
      "@anthropic-ai/claude-code@${VERSION}" \
      "@agentclientprotocol/claude-agent-acp@${ACP_VERSION}" \
 && touch "$dir/.ready" \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"

FROM base AS codex
ARG VERSION=0.170.0
ARG ACP_VERSION=2.7.0
RUN dir="/var/tmp/vf-codex-${VERSION}-${ACP_VERSION}" \
 && mkdir -p "$dir/acp" \
 && cd "$dir/acp" \
 && printf '{"overrides":{"@agentclientprotocol/codex-acp":{"@openai/codex":"%s"}}}\n' "$VERSION" > package.json \
 && npm install --ignore-scripts --no-audit --no-fund --omit=dev \
      "@agentclientprotocol/codex-acp@${ACP_VERSION}" \
      "@openai/codex@${VERSION}" \
 && touch "$dir/.ready" \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"

FROM base AS deepseek
ARG VERSION=0.2.2-rc.1
RUN dir="/var/tmp/vf-deepseek-${VERSION}" \
 && npm install --prefix "$dir" --no-audit --no-fund \
      "@deepseek-ai/dsh@${VERSION}" \
 && touch "$dir/.ready" \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"

FROM base AS hermes-agent
ARG VERSION=v0.23.2
RUN dir="/var/tmp/vf-hermes-agent-${VERSION}" \
 && mkdir -p "$dir" \
 && curl -fsSL "https://codeload.github.com/NousResearch/hermes-agent/tar.gz/refs/tags/${VERSION}" \
    | tar -xz --strip-components=1 -C "$dir" \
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
 && touch "$dir/.ready" \
 && chmod -R a+rX "$dir"

FROM base AS kimi-code
ARG VERSION=2.6.3
RUN dir="/var/tmp/vf-kimi-code" \
 && npm install --prefix "$dir" --ignore-scripts --no-audit --no-fund --omit=dev \
      "@moonshot-ai/kimi-code@${VERSION}" \
 && printf '%s' "$VERSION" > "$dir/.version" \
 && npm cache clean --force \
 && chmod -R a+rX "$dir"

FROM base AS mini-swe-agent
ARG VERSION=2.4.6
RUN uv pip install --system --no-cache "mini-swe-agent==${VERSION}" "litellm[proxy]==1.110.0"

FROM base AS openclaw
ARG VERSION=2026.11.5
RUN <<'SH'
set -eu
dir="/var/tmp/vf-openclaw-${VERSION}"
npm install --prefix "$dir" --no-audit --no-fund --omit=dev "openclaw@${VERSION}"
file=$(find "$dir/node_modules/openclaw/dist" -type f -name 'session-accessor.sqlite-transcript-store-*.mjs')
[ -n "$file" ]
node - "$file" <<'NODE'
const fs = require("node:fs");
const file = process.argv[2];
const source = fs.readFileSync(file, "utf8");
const item = source.match(/(\w+)\.summary !== void 0 && !Array\.isArray\(\1\.summary\)/)?.[1];
if (!item) throw new Error("could not locate OpenClaw reasoning summary validation");
const patches = [
    [
        "const OPAQUE_REPLAY_TOKEN_RE = /^[A-Za-z0-9+/_-]+={0,2}$/;",
        "const OPAQUE_REPLAY_TOKEN_RE = /^[A-Za-z0-9+/_-]+={0,2}(?:[.][A-Za-z0-9+/_-]+={0,2})*$/;",
    ],
    ['type: "reasoning",\n\t\tsummary: [],', `type: "reasoning",\n\t\tsummary: ${item}.summary ?? [],`],
];
let patched = source;
for (const [before, after] of patches) patched = patched.replaceAll(before, after);
if (!patches.every(([, after]) => patched.includes(after))) {
    throw new Error("OpenClaw transcript sanitizer does not match replay patch");
}
fs.writeFileSync(file, patched);
NODE
touch "$dir/.ready"
npm cache clean --force
chmod -R a+rX "$dir"
SH

FROM base AS opencode
ARG VERSION=2.3.2
RUN dir="/var/tmp/vf-opencode/${VERSION}" \
 && npm install --prefix "$dir" --no-audit --no-fund --omit=dev "@opencode/cli@${VERSION}" \
 && npm cache clean --force \
 && chmod -R a+rX "/var/tmp/vf-opencode"

FROM base AS pi
ARG VERSION=1.5.2
ARG ACP_VERSION=0.0.34
RUN packages="/var/tmp/vf-pi/mcp" \
 && npm install --prefix "$packages" --ignore-scripts --no-audit --no-fund --omit=dev \
      "@earendil-works/pi-coding-agent@${VERSION}" \
      "pi-acp@${ACP_VERSION}" \
 && printf '%s:%s' "$VERSION" "$ACP_VERSION" > "$packages/.versions" \
 && npm cache clean --force \
 && chmod -R a+rX "/var/tmp/vf-pi"

FROM base AS prime-agent
ARG VERSION=e955fba0803be8450ade01644e3d8082052ae763
ARG RELEASE_VERSION=0.10.7
RUN dir="/var/tmp/vf-prime-agent" \
 && prefix="$dir/$VERSION" \
 && case "$(uname -m)" in \
      x86_64) platform=linux-x64; sha=a14141f82aebc88c98f0bc9c78a3def758c5c9d8851acdddcacae1ea337bd600 ;; \
      aarch64|arm64) platform=linux-arm64; sha=2fdaff57954552d3d638b6ca5fc832af7b336aed1b34a680758844cf93203167 ;; \
      *) exit 1 ;; \
    esac \
 && mkdir -p "$prefix/bin" \
 && curl -fsSL "https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v${RELEASE_VERSION}/prime-agent-${RELEASE_VERSION}-${platform}.tar.gz" -o /tmp/pa.tgz \
 && echo "$sha  /tmp/pa.tgz" | sha256sum -c - \
 && tar -xzf /tmp/pa.tgz -C "$prefix/bin" \
 && rm -f /tmp/pa.tgz \
 && HOME="$dir/home" PRIME_AGENT_KERNEL_VENV="$prefix/kernel-venv" "$prefix/bin/prime-agent" --prime-agent-bootstrap \
 && set -- && for p in "$prefix/bin/skills/"*/pyproject.toml; do set -- "$@" --editable "${p%/pyproject.toml}"; done \
 && uv pip install --python "$prefix/kernel-venv/bin/python" --no-cache "$@" \
 && touch "$prefix/.ready" \
 && chmod -R a+rX "$dir"

FROM base AS rlm
ARG VERSION=b0e934c3262c84682667293c31f4978d7bc4d51e
RUN hash=$(printf '%s' "$VERSION" | sha256sum | cut -d' ' -f1) \
 && dir="/var/tmp/vf-rlm-${hash}" \
 && mkdir -p "$dir/checkout" \
 && curl -fsSL "https://codeload.github.com/PrimeIntellect-ai/nano-rlm/tar.gz/${VERSION}" \
    | tar -xz --strip-components=1 -C "$dir/checkout" \
 && UV_CACHE_DIR=/tmp/uv-cache UV_TOOL_BIN_DIR="$dir/bin" UV_TOOL_DIR="$dir/tools" \
      uv tool install --python /usr/local/bin/python3 --editable "$dir/checkout" --with "mcp~=1.28" \
 && rm -rf /tmp/uv-cache \
 && touch "$dir/.ready" \
 && chmod -R a+rX "$dir"

FROM base AS stirrup
ARG VERSION=c092cee80ce09cd1dfb93aef053296a9ecd9dbb6
RUN UV_PYTHON_INSTALL_DIR=/var/tmp/vf-stirrup/python UV_CACHE_DIR=/tmp/uv-cache \
      uv venv --python 3.13 /var/tmp/vf-stirrup/venv \
 && UV_CACHE_DIR=/tmp/uv-cache uv pip install --python /var/tmp/vf-stirrup/venv/bin/python \
      "stirrup[mcp] @ https://github.com/ArtificialAnalysis/Stirrup/archive/${VERSION}.tar.gz" \
      "mcp==1.30.0" \
      "agent-client-protocol==1.0.0" \
 && rm -rf /tmp/uv-cache \
 && printf '%s' "$VERSION" > /var/tmp/vf-stirrup/.version \
 && chmod -R a+rX /var/tmp/vf-stirrup
