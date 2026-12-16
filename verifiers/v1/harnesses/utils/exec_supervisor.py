"""Route execs in our own Linux x86-64 harness tree. Not a sandbox boundary."""

import ctypes as c
import errno
import json
import os
import shutil
import signal
import struct
import sys
from pathlib import Path

libc = c.CDLL(None, use_errno=True)
TRACEME, CONT, GETREGS, SETREGS = 0, 7, 12, 13
SETOPTIONS, GETEVENTMSG = 0x4200, 0x4201
FORK, VFORK, CLONE, EXEC, SECCOMP = 1, 2, 3, 4, 7
EXITKILL = 1 << 20
EXECVE, EXECVEAT = 59, 322


class Registers(c.Structure):
    _fields_ = [
        (k, c.c_ulonglong)
        for k in [
            "r15",
            "r14",
            "r13",
            "r12",
            "rbp",
            "rbx",
            "r11",
            "r10",
            "r9",
            "r8",
            "rax",
            "rcx",
            "rdx",
            "rsi",
            "rdi",
            "orig_rax",
            "rip",
            "cs",
            "eflags",
            "rsp",
            "ss",
            "fs_base",
            "gs_base",
            "ds",
            "es",
            "fs",
            "gs",
        ]
    ]


def ptrace(op, pid, data=0):
    if libc.ptrace(op, pid, 0, data) < 0:
        raise OSError(c.get_errno(), os.strerror(c.get_errno()))


def start(command):
    ptrace(TRACEME, 0)
    os.kill(os.getpid(), signal.SIGSTOP)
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
    os.execv(command[0], command)


def string(mem, address):
    data = bytearray()
    while len(data) < 131072:
        part = os.pread(mem, 4096, address + len(data))
        if not part:
            break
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
        if name in {"TERM", "PAGER", "GIT_PAGER", "PS1", "PROMPT_COMMAND"} and (
            value != os.environ.get(name)
        ):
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
    at = regs.orig_rax == EXECVEAT
    with open(f"/proc/{pid}/mem", "r+b", buffering=0) as memory:
        mem = memory.fileno()
        path = string(mem, regs.rsi if at else regs.rdi)
        pointers = list(argv_at(mem, regs.rdx if at else regs.rsi))
        argv = [string(mem, p) for p in pointers]
        if at and (
            regs.r8 or (not path.startswith("/") and c.c_int(regs.rdi).value != -100)
        ):
            # We cannot transport a directory fd or AT_EMPTY_PATH.
            regs.orig_rax, regs.rax = -1, -errno.ENOTSUP
            ptrace(SETREGS, pid, c.byref(regs))
            return role
        for src, exe, args, dest in policy["edges"]:
            if role != src:
                continue
            if isinstance(args, dict):
                prefix = args["prefix"]
                if argv[: len(prefix)] != prefix:
                    continue
            elif args != argv:
                continue
            if path == exe:
                return dest
            if argv and argv[0] == os.path.basename(exe) == os.path.basename(path):
                # Let execvp continue to the pinned local path. Never launch
                # the hook in the workspace on an earlier PATH candidate.
                regs.orig_rax, regs.rax = -1, -errno.ENOENT
                ptrace(SETREGS, pid, c.byref(regs))
                return role
        # execvp tries one execve per PATH component. Resolve tool names in
        # the workspace, including programs absent from the harness image.
        if (
            argv
            and argv[0] == os.path.basename(path)
            and os.path.dirname(path) in os.get_exec_path()
        ):
            path = argv[0]
        settings = terminal_settings(pid, mem, regs.r10 if at else regs.rdx)
        metadata = json.dumps([policy["control"], settings])
        redirect(mem, regs, [*policy["relay"], metadata], path, pointers)
        ptrace(SETREGS, pid, c.byref(regs))
        return "remote"


def supervise(command, policy):
    root = os.fork()
    if not root:
        start(command)
    _, status = os.waitpid(root, 0)
    if not os.WIFSTOPPED(status):
        raise RuntimeError("cannot trace the harness child")
    roles = {root: "init"}
    pending = {}
    newborn = set()
    options = EXITKILL | sum(1 << i for i in (FORK, VFORK, CLONE, EXEC, SECCOMP))
    ptrace(SETOPTIONS, root, options)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda s, _: os.kill(root, s))
    ptrace(CONT, root)
    while True:
        pid, status = os.waitpid(-1, 0)
        if not os.WIFSTOPPED(status):
            if pid == root:
                return os.waitstatus_to_exitcode(status)
            roles.pop(pid, None)
            pending.pop(pid, None)
            continue
        event = status >> 16
        sig = 0
        try:
            # A new thread's stop can arrive before its parent's clone event.
            if pid not in roles and os.WSTOPSIG(status) == signal.SIGSTOP:
                newborn.add(pid)
                continue
            if event in (FORK, VFORK, CLONE, EXEC):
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
            elif os.WSTOPSIG(status) != signal.SIGSTOP:
                sig = os.WSTOPSIG(status)
            ptrace(CONT, pid, sig)
        except ProcessLookupError:
            pass  # killed concurrently, waitpid will report the exit


if __name__ == "__main__":
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise SystemExit("requires Linux x86-64")
    policy = json.loads(Path(sys.argv[1]).read_text())
    command = policy["command"]
    command[0] = shutil.which(command[0]) or command[0]
    control = os.fstat(0)
    policy["relay"][0] = sys.executable
    policy["control"] = [control.st_dev, control.st_ino]
    policy["edges"].append(["init", command[0], command, "root"])
    rc = supervise(command, policy)
    sys.exit(rc if rc >= 0 else 128 - rc)
