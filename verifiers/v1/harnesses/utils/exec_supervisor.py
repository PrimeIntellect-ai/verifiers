"""Route execs in our own Linux x86-64 harness tree. Not a sandbox boundary."""

import ctypes as c
import errno
import json
import os
import signal
import struct
import sys
import zipfile

ZIPAPP = os.path.dirname(__file__)
# Real aliases let launchers check access before exec without losing lookup intent.
BINS = (f"{os.path.dirname(ZIPAPP)}/bin", "/usr/local/bin", "/usr/bin", "/bin")
SEARCH = {f"/proc/self/root{d}": d for d in BINS}
TTY_ENV = {"TERM", "PAGER", "GIT_PAGER", "PS1", "PROMPT_COMMAND"}
OPENCLAW_WRAPPER = 'eval "unset OPENCLAW_EXEC_SCRIPT; ${OPENCLAW_EXEC_SCRIPT}"'
libc = c.CDLL(None, use_errno=True)
CONT, GETREGS, SETREGS = 7, 12, 13
GETEVENTMSG, SEIZE, LISTEN = 0x4201, 0x4206, 0x4208
FORK, VFORK, CLONE, EXEC, SECCOMP, STOP = 1, 2, 3, 4, 7, 128
EXITKILL = 1 << 20
EXECVE, EXECVEAT = 59, 322


class Registers(c.Structure):
    # x86-64 user_regs_struct, in kernel order.
    layout = (
        "r15 r14 r13 r12 rbp rbx r11 r10 r9 r8 rax rcx rdx rsi rdi orig_rax "
        "rip cs eflags rsp ss fs_base gs_base ds es fs gs"
    )
    _fields_ = [(name, c.c_ulonglong) for name in layout.split()]


def ptrace(op, pid, data=0):
    if libc.ptrace(op, pid, 0, data) < 0:
        raise OSError(c.get_errno(), os.strerror(c.get_errno()))


def start(executable, argv):
    # Classic BPF over seccomp_data. The slim harness images lack libseccomp.
    insns = [
        (0x20, 0, 0, 4),  # arch
        (0x15, 1, 0, 0xC000003E),  # AUDIT_ARCH_X86_64
        (0x06, 0, 0, 0x80000000),  # kill unsupported ABI
        (0x20, 0, 0, 0),  # syscall number
        (0x15, 2, 0, EXECVE),
        (0x15, 1, 0, EXECVEAT),
        (0x06, 0, 0, 0x7FFF0000),  # ALLOW
        (0x06, 0, 0, 0x7FF00000),  # TRACE
    ]
    code = c.create_string_buffer(b"".join(struct.pack("HBBI", *i) for i in insns))
    program = struct.pack("HP", len(insns), c.addressof(code))
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, program, 0, 0):
        raise OSError(c.get_errno(), "cannot enable exec tracing")
    os.environ["PATH"] = ":".join(SEARCH)
    os.execv(executable, argv)


def string(mem, address):
    data = bytearray()
    while len(data) < 131072:
        part = os.pread(mem, 4096, address + len(data))
        if not part:
            raise OSError(errno.EFAULT, "unreadable exec string")
        data.extend(part.partition(b"\0")[0])
        if b"\0" in part:
            return os.fsdecode(bytes(data))
    raise ValueError("bad exec string")


def argv_at(mem, address):
    while address:
        (ptr,) = struct.unpack("Q", os.pread(mem, 8, address))
        if not ptr:
            break
        yield ptr
        address += 8


def terminal_settings(pid, mem, envp):
    # Keep the terminal protocol the harness chose for this child. Never copy
    # the harness environment (credentials, hooks, PATH) into the workspace.
    if not os.path.realpath(f"/proc/{pid}/fd/0").startswith("/dev/pts/"):
        return {}
    settings = {}
    for ptr in argv_at(mem, envp):
        name, _, value = string(mem, ptr).partition("=")
        if name in TTY_ENV and value != os.environ.get(name):
            settings[name] = value
    return settings


def redirect(mem, regs, relay, path, pointers):
    # Reuse the original strings even for large argument lists. Keep the red
    # zone and caller frame intact (posix_spawn may share the parent's memory).
    pos = regs.rsp - 128
    vector = []
    for arg in (*relay, path):
        data = os.fsencode(arg) + b"\0"
        pos -= len(data)
        if os.pwrite(mem, data, pos) != len(data):
            raise RuntimeError("short stack write")
        vector.append(pos)
    vector.extend(pointers)
    vector.append(0)
    data = struct.pack(f"{len(vector)}Q", *vector)
    pos = (pos - len(data)) & ~7
    if os.pwrite(mem, data, pos) != len(data):
        raise RuntimeError("short argv write")
    regs.orig_rax = EXECVE
    regs.rdi, regs.rsi, regs.rdx = vector[0], pos, 0


def intercept(pid, role, policy):
    regs = Registers()
    ptrace(GETREGS, pid, c.byref(regs))

    def reject(error):
        regs.orig_rax, regs.rax = -1, -error
        ptrace(SETREGS, pid, c.byref(regs))
        return role

    at = regs.orig_rax == EXECVEAT
    with open(f"/proc/{pid}/mem", "r+b", buffering=0) as memory:
        mem = memory.fileno()
        try:
            path = string(mem, regs.rsi if at else regs.rdi)
            pointers = list(argv_at(mem, regs.rdx if at else regs.rsi))
            argv = [string(mem, p) for p in pointers]
            envp = regs.r10 if at else regs.rdx
            # OpenClaw carries the approved script outside argv. Restore only the
            # command argument; the workspace still supplies its own environment.
            if role in ("anchor", "gateway") and argv[-2:] in (
                ["-c", OPENCLAW_WRAPPER],
                ["-lc", OPENCLAW_WRAPPER],
            ):
                key = b"OPENCLAW_EXEC_SCRIPT="
                for ptr in argv_at(mem, envp):
                    if os.pread(mem, len(key), ptr) == key:
                        pointers[-1] = ptr + len(key)
                        break
                else:
                    return reject(errno.EINVAL)
            settings = terminal_settings(pid, mem, envp)
        except (OSError, OverflowError, struct.error):
            return reject(errno.EFAULT)
        except ValueError:
            return reject(errno.E2BIG)
        if at and (
            regs.r8 or (not path.startswith("/") and c.c_int(regs.rdi).value != -100)
        ):
            # We cannot transport a directory fd or AT_EMPTY_PATH.
            return reject(errno.ENOTSUP)
        if not path:
            return reject(errno.ENOENT)
        directory, name = os.path.split(path)
        search_dir = SEARCH.get(directory)
        for src, exe, args, dest in policy["edges"]:
            if role != src:
                continue
            if isinstance(args, dict):
                prefix = args["prefix"]
                if argv[: len(prefix)] != prefix:
                    continue
            elif args != argv:
                continue
            if path == exe or (search_dir and f"{search_dir}/{name}" == exe):
                return dest
            if argv and argv[0] == os.path.basename(exe) == name:
                # Skip earlier PATH candidates so the hook never runs remotely.
                return reject(errno.ENOENT)
        if search_dir:
            path = name
        elif not directory:
            path = f"./{path}"  # A bare execve filename is relative to cwd.
        metadata = json.dumps([policy["control"], settings, policy["cwd"]])
        redirect(mem, regs, [*policy["relay"], metadata], path, pointers)
        ptrace(SETREGS, pid, c.byref(regs))
        return "remote"


def supervise(policy):
    # LISTEN requires SEIZE. Keep the child blocked until tracing is active;
    # EOF without a byte means the supervisor failed to attach.
    reader, writer = os.pipe()
    root = os.fork()
    if not root:
        os.close(writer)
        if not os.read(reader, 1):
            os._exit(1)
        os.close(reader)
        _, executable, argv, _ = policy["edges"][0]
        start(executable, argv)
    os.close(reader)
    with os.fdopen(writer, "wb") as ready:
        options = EXITKILL | sum(1 << i for i in (FORK, VFORK, CLONE, EXEC, SECCOMP))
        ptrace(SEIZE, root, options)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, lambda s, _: os.kill(root, s))
        ready.write(b"1")
    roles = {root: "init"}
    pending = {}
    newborn = set()
    while True:
        pid, status = os.waitpid(-1, 0)
        if not os.WIFSTOPPED(status):
            if pid == root:
                return os.waitstatus_to_exitcode(status)
            roles.pop(pid, None)
            pending.pop(pid, None)
            newborn.discard(pid)
            continue
        event = status >> 16
        sig = 0
        try:
            if event == STOP:
                # Seized tracees report attach and wakeup as SIGTRAP. Keep
                # actual group stops suspended until SIGCONT wakes them.
                if os.WSTOPSIG(status) != signal.SIGTRAP:
                    ptrace(LISTEN, pid)
                    continue
                # A new thread's stop can arrive before its parent's clone event.
                if pid not in roles:
                    newborn.add(pid)
                    continue
            elif event in (FORK, VFORK, CLONE, EXEC):
                child = c.c_ulong()
                ptrace(GETEVENTMSG, pid, c.byref(child))
                if event == EXEC:
                    roles[pid] = pending.pop(child.value)
                else:
                    roles[child.value] = roles[pid]
                    if child.value in newborn:
                        newborn.remove(child.value)
                        ptrace(CONT, child.value)
            elif event == SECCOMP:
                pending[pid] = intercept(pid, roles[pid], policy)
            else:
                sig = os.WSTOPSIG(status)
            ptrace(CONT, pid, sig)
        except (ProcessLookupError, FileNotFoundError):
            pass  # killed concurrently, waitpid will report the exit


if __name__ == "__main__":
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise SystemExit("requires Linux x86-64")
    with zipfile.ZipFile(ZIPAPP) as app:
        policy = json.loads(app.read("policy.json"))
    control = os.fstat(0)
    policy["control"] = [control.st_dev, control.st_ino]
    policy["cwd"] = os.getcwd()
    rc = supervise(policy)
    sys.exit(rc if rc >= 0 else 128 - rc)
