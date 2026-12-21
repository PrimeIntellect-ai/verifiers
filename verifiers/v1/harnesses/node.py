import json
import shlex

from verifiers.v1.harnesses.utils.install import ensure_installed
from verifiers.v1.runtimes import Runtime

NODE_DIR = "/var/tmp/vf-node"
NODE_BIN_DIR = f"{NODE_DIR}/bin"
NODE_VERSION = "24.22.3"
# nodejs/unofficial-builds, linux-x64-glibc-217 release checksum for NODE_VERSION.
GLIBC_217_SHA256 = "773167bade05e3b2a9b34a6a58ca176274818f45dbbbf13c9d81726a04b9b3b5"

INSTALL = r"""
set -e
node=/var/tmp/vf-node
# Node bundles Brotli; a newer major alone does not prove CVE-2026-111497 is fixed.
node_version() {
    "$1" -e '
        const version = process.versions.node;
        const [major, minor, patch] = version.split(".").map(Number);
        const min = {24: [22, 1], 26: [12, 1]}[major];
        const patched = min && (minor > min[0] || minor === min[0] && patch >= min[1]);
        if (!patched) process.exit(1);
        console.log(version);
    '
}

# A reused runtime may already have its network restricted. Check the pin and
# patch level together before installing curl or contacting package indexes.
if [ -x "$node/bin/node" ] && [ -x "$node/bin/npm" ] \
    && installed=$(node_version "$node/bin/node" 2>/dev/null) \
    && [ "$installed" = "$AGENT_NODE_VERSION" ]; then
    exit 0
fi

install_node() {
    # Finish downloading, extracting and validating before replacing the shared installation.
    download_dir=$(mktemp -d "$node.XXXXXX")
    trap 'rm -rf "$download_dir"' EXIT
    flavor=$1
    dist=https://nodejs.org/dist
    case "$flavor" in
        linux-x64-glibc-217) dist=https://unofficial-builds.nodejs.org/download/release ;;
    esac
    url="$dist/v$AGENT_NODE_VERSION/node-v$AGENT_NODE_VERSION-$flavor.tar.gz"
    # Retry in the shell: task images may have curl older than 7.71.
    for attempt in 1 2 3 4 5 6; do
        curl -fsSL "$url" -o "$download_dir/node.tar.gz" && break
        [ "$attempt" -lt 6 ] || exit 1
        echo "Retrying Node.js download in ${attempt}s (attempt $((attempt + 1))/6)" >&2
        sleep "$attempt"
    done
    if [ "$flavor" = linux-x64-glibc-217 ]; then
        printf '%s  %s\n' "$AGENT_NODE_GLIBC_217_SHA256" "$download_dir/node.tar.gz" | sha256sum -c -
    fi
    mkdir "$download_dir/node"
    tar -xzf "$download_dir/node.tar.gz" -C "$download_dir/node" --strip-components=1
    node_version "$download_dir/node/bin/node" >/dev/null
    rm -rf "$node"
    mv "$download_dir/node" "$node"
}

if [ -f /etc/alpine-release ]; then
    if [ "$(uname -m)" = x86_64 ]; then
        # Old task images' repositories lack patched Node. Use its musl build
        # with bundled npm, without replacing the task's system Node or Alpine release.
        apk add --no-cache curl ca-certificates libstdc++ libatomic >/dev/null
        install_node linux-x64-musl
    else
        # Node publishes musl binaries only for x64; retain apk on other architectures.
        apk add --upgrade --no-cache curl ca-certificates nodejs-current npm >/dev/null
        mkdir -p "$node/bin"
        # An image-provided /usr/local/bin/node may appear first on PATH.
        ln -sf /usr/bin/node "$node/bin/node"
        ln -sf /usr/bin/npm "$node/bin/npm"
    fi
else
    if ! command -v curl >/dev/null 2>&1 \
        && ! (apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null); then
        (
            # Task images can have source-only repositories. Bootstrap from signed
            # distro repositories with temporary sources and indexes, leaving the task's intact.
            . /etc/os-release
            case "$ID" in
                debian)
                    mirror=http://deb.debian.org/debian
                    security_mirror=http://security.debian.org/debian-security ;;
                ubuntu)
                    case "$(dpkg --print-architecture)" in
                        amd64|i386)
                            mirror=http://archive.ubuntu.com/ubuntu
                            security_mirror=http://security.ubuntu.com/ubuntu ;;
                        *)
                            mirror=http://ports.ubuntu.com/ubuntu-ports
                            security_mirror=$mirror ;;
                    esac ;;
                *) echo "cannot bootstrap curl on $ID" >&2; exit 1 ;;
            esac
            apt_dir=$(mktemp -d)
            trap 'rm -rf "$apt_dir"' EXIT
            chmod 755 "$apt_dir"
            mkdir -p "$apt_dir/lists/partial"
            set -- -o "Dir::Etc::sourcelist=$apt_dir/sources.list" -o Dir::Etc::sourceparts=- \
                -o "Dir::State::lists=$apt_dir/lists" -o Dir::Cache::pkgcache= -o Dir::Cache::srcpkgcache=
            suites=${VERSION_CODENAME:?}
            # Testing and unstable share os-release; sid may be needed to match installed libcurl.
            if [ "$ID" = debian ] && [ -z "${VERSION_ID:-}" ]; then suites="$suites sid"; fi
            for suite in $suites; do
                printf 'deb %s %s main\n' "$mirror" "$suite" > "$apt_dir/sources.list"
                # Release images can already have libcurl from updates/security.
                if [ -n "${VERSION_ID:-}" ]; then
                    printf 'deb %s %s main\n' "$mirror" "$suite-updates" \
                        "$security_mirror" "$suite-security" >> "$apt_dir/sources.list"
                fi
                apt-get "$@" update -qq \
                    && apt-get "$@" install -y -qq --no-install-recommends curl ca-certificates >/dev/null \
                    && exit 0
            done
            exit 1
        )
    fi
    case "$(uname -s)" in Linux) node_os=linux ;; Darwin) node_os=darwin ;; *) echo "unsupported os: $(uname -s)" >&2; exit 1 ;; esac
    case "$(uname -m)" in aarch64|arm64) node_arch=arm64 ;; *) node_arch=x64 ;; esac
    flavor="$node_os-$node_arch"
    if [ "$flavor" = linux-x64 ]; then
        # The official Linux x64 binary requires glibc >= 2.28. Preserve the task's libc.
        case "$(getconf GNU_LIBC_VERSION 2>/dev/null || true)" in
            "glibc 2."1[7-9]|"glibc 2."2[0-7]) flavor=linux-x64-glibc-217 ;;
        esac
    fi
    install_node "$flavor"
fi
node_version "$node/bin/node" >/dev/null || { echo "ACP adapters require patched Node.js (24.22.1 or 26.12.1 minimum)" >&2; exit 1; }
"""


async def ensure_node(runtime: Runtime) -> None:
    """Install the shared Node runtime used by ACP adapter harnesses."""
    # The install replaces NODE_DIR wholesale, so the lock lives beside it.
    await ensure_installed(
        runtime,
        directory=NODE_DIR,
        lock=f"{NODE_DIR}.install.lock",
        install=INSTALL,
        env={
            "AGENT_NODE_VERSION": NODE_VERSION,
            "AGENT_NODE_GLIBC_217_SHA256": GLIBC_217_SHA256,
        },
        label="Node.js",
    )


class NodePackages:
    """An adapter's version-specific install directory, shared by setup and launch."""

    def __init__(self, directory: str, subdir: str = "") -> None:
        self.directory = directory
        self.prefix = f"{directory}/{subdir}" if subdir else directory

    def binary(self, name: str) -> str:
        return f"{self.prefix}/node_modules/.bin/{name}"

    def command(self, name: str, *args: str) -> list[str]:
        return [f"{NODE_BIN_DIR}/node", self.binary(name), *args]

    async def install(
        self,
        runtime: Runtime,
        packages: dict[str, str],
        *,
        label: str,
        env: dict[str, str] | None = None,
        scripts: bool = False,
        overrides: dict | None = None,
    ) -> None:
        """Install pinned npm specs, keyed by the executable each provides."""
        await ensure_node(runtime)
        ready = shlex.quote(f"{self.directory}/.ready")
        binaries = " && ".join(
            f"[ -f {path} ] && [ -x {path} ]"
            for path in (shlex.quote(self.binary(name)) for name in packages)
        )
        command = ["npm", "install"]
        setup = ""
        if overrides:
            spec = shlex.quote(json.dumps({"overrides": overrides}))
            path = shlex.quote(self.prefix)
            setup = f"mkdir -p {path}\ncd {path}\nprintf '%s\\n' {spec} > package.json"
        else:
            command.extend(["--prefix", self.prefix])
        flags = ["--no-audit", "--no-fund", "--omit=dev"]
        if not scripts:
            flags.insert(0, "--ignore-scripts")
        command.extend(flags)
        command.extend(packages.values())
        repair = shlex.join(["npm", "ci", "--prefix", self.prefix, *flags])
        await ensure_installed(
            runtime,
            directory=self.directory,
            ready=f"[ -f {ready} ] && {binaries}",
            install=f"""
set -e
export PATH="{NODE_BIN_DIR}:$PATH"
rm -f {ready}
{setup}
{shlex.join(command)} >/dev/null
# npm install can skip damaged files inside a package it considers current.
# Reinstall from the lockfile only if the expected programs are still missing.
if ! ( {binaries} ); then
    {repair} >/dev/null
    {binaries} || {{ echo "missing npm executable after reinstall" >&2; exit 1; }}
fi
touch {ready}
""",
            env=env or {},
            label=label,
        )
