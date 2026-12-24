"""Route execs in our own Linux harness tree. Not a sandbox boundary."""

import ctypes as c
import errno
import json
import os
import shutil
import signal
import struct
import sys
import zipfile

ZIPAPP = os.path.dirname(__file__)
# Real aliases let launchers check access before exec without losing lookup intent.
BINS = (f"{os.path.dirname(ZIPAPP)}/bin", "/usr/local/bin", "/usr/bin", "/bin")
SEARCH = {f"/proc/self/root{d}": d for d in BINS}
TTY_ENV = {"TERM", "PAGER", "GIT_PAGER", "PS1", "PROMPT_COMMAND"}
# These only start another program. Their first operand decides where they run.
CARRIERS = {"node", "nodejs", "python", "python3", "setsid", "prlimit"}
INLINE_CODE = {"-c", "-e", "-m", "-p", "--eval", "--print"}
# Claude looks for a local pdftoppm before it starts one. The stub never runs.
WORKSPACE_STUBS = {"pdftoppm"}
OPENCLAW_WRAPPER = 'eval "unset OPENCLAW_EXEC_SCRIPT; ${OPENCLAW_EXEC_SCRIPT}"'
libc = c.CDLL(None, use_errno=True)
CONT, GETREGSET, SETREGSET, SEIZE, LISTEN = 7, 0x4204, 0x4205, 0x4206, 0x4208
NT_PRSTATUS, NT_ARM_SYSTEM_CALL = 1, 0x404
FORK, VFORK, CLONE, SECCOMP, STOP = 1, 2, 3, 7, 128
EXITKILL = 1 << 20
MACHINE = os.uname().machine
ARM64 = MACHINE == "aarch64"
AUDIT_ARCH, EXECVE, EXECVEAT = (
    (0xC00000B7, 221, 281) if ARM64 else (0xC000003E, 59, 322)
)


class Registers(c.Structure):
    # arm64 user_pt_regs or x86-64 user_regs_struct, in kernel order. The registers
    # that carry a syscall are named by their role.
    layout = (
        "arg0 arg1 arg2 arg3 arg4 x5 x6 x7 number x9 x10 x11 x12 x13 x14 x15 x16 x17 "
        "x18 x19 x20 x21 x22 x23 x24 x25 x26 x27 x28 x29 x30 sp pc pstate"
        if ARM64
        else "r15 r14 r13 r12 rbp rbx r11 arg3 r9 arg4 rax rcx arg2 arg1 arg0 number "
        "rip cs eflags sp ss fs_base gs_base ds es fs gs"
    )
    _fields_ = [(name, c.c_ulonglong) for name in layout.split()]


def ptrace(op, pid, data=0, addr=0):
    if libc.ptrace(op, pid, addr, data) < 0:
        raise OSError(c.get_errno(), os.strerror(c.get_errno()))


def iovec(value):
    return (c.c_size_t * 2)(c.addressof(value), c.sizeof(value))


def resume_as(pid, regs, number):
    """Continue the stopped syscall as `number`, or skip it if that is -1."""
    if ARM64:
        # The kernel runs its own copy of the number. Callers can reuse x8.
        value = c.c_int(number)
        ptrace(SETREGSET, pid, iovec(value), NT_ARM_SYSTEM_CALL)
    else:
        regs.number = number
    ptrace(SETREGSET, pid, iovec(regs), NT_PRSTATUS)


def start(argv):
    # Classic BPF over seccomp_data. The slim harness images lack libseccomp.
    insns = [
        (0x20, 0, 0, 4),  # arch
        (0x15, 1, 0, AUDIT_ARCH),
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
    executable = shutil.which(argv[0], path=":".join(BINS)) or argv[0]
    os.execv(executable, [executable, *argv[1:]])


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
    pos = regs.sp - 128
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
    regs.arg0, regs.arg1, regs.arg2 = vector[0], pos, 0


def local_nonlogin(mem, regs, at, pointers):
    # Login hook shells source /etc/profile, whose subshells relay and drain stdin.
    pos = regs.sp - 136
    if os.pwrite(mem, b"-c\0", pos) != 3:
        raise RuntimeError("short stack write")
    vector = [pointers[0], pos, *pointers[2:], 0]
    data = struct.pack(f"{len(vector)}Q", *vector)
    pos = (pos - len(data)) & ~7
    if os.pwrite(mem, data, pos) != len(data):
        raise RuntimeError("short argv write")
    setattr(regs, "arg2" if at else "arg1", pos)


def carried(argv):
    """The script or program a carrier starts, or an empty path for inline code."""
    args = iter(argv[1:])
    for arg in args:
        if arg in INLINE_CODE:
            break
        if arg in ("--import", "--require", "-r"):
            next(args, None)
        elif not arg.startswith("-") and os.path.basename(arg) not in CARRIERS:
            return arg
    return ""


def stays_local(policy, exe, argv):
    """Harness programs are installed or staged under private directories. The only
    other local launches are the exact hook commands the evaluator listed."""

    def private(path):
        # Skills are mirrored at the same path, and can come from the task.
        path = os.path.normpath(path)
        return path.startswith(tuple(policy["private"])) and not path.startswith(
            tuple(policy["shared"])
        )

    directory, name = os.path.split(exe)
    if name in WORKSPACE_STUBS:
        return False
    # The private bin directory is first on PATH, so most lookups there miss.
    if private(exe) and (directory != BINS[0] or os.path.exists(exe)):
        return True
    return directory in BINS and (
        argv in policy["launches"] or (name in CARRIERS and private(carried(argv)))
    )


def intercept(pid, policy):
    regs = Registers()
    ptrace(GETREGSET, pid, iovec(regs), NT_PRSTATUS)

    def reject(error):
        setattr(regs, "arg0" if ARM64 else "rax", -error)
        resume_as(pid, regs, -1)

    at = regs.number == EXECVEAT
    with open(f"/proc/{pid}/mem", "r+b", buffering=0) as memory:
        mem = memory.fileno()
        try:
            path = string(mem, regs.arg1 if at else regs.arg0)
            pointers = list(argv_at(mem, regs.arg2 if at else regs.arg1))
            argv = [string(mem, p) for p in pointers]
            envp = regs.arg3 if at else regs.arg2
            # OpenClaw carries the approved script outside argv. Restore only the
            # command argument; the workspace still supplies its own environment.
            if argv[-2:] in (["-c", OPENCLAW_WRAPPER], ["-lc", OPENCLAW_WRAPPER]):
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
            regs.arg4 or (not path.startswith("/") and c.c_int(regs.arg0).value != -100)
        ):
            # We cannot transport a directory fd or AT_EMPTY_PATH.
            return reject(errno.ENOTSUP)
        if not path:
            return reject(errno.ENOENT)
        directory, name = os.path.split(path)
        search_dir = SEARCH.get(directory)
        exe = f"{search_dir}/{name}" if search_dir else path
        if path == "/proc/self/exe":
            exe = os.readlink(f"/proc/{pid}/exe")
        if stays_local(policy, exe, argv):
            if search_dir and not os.path.exists(exe):
                # Continue the PATH lookup, so the hook never runs remotely.
                return reject(errno.ENOENT)
            if argv in policy["launches"] and argv[1:2] == ["-lc"]:
                local_nonlogin(mem, regs, at, pointers)
                resume_as(pid, regs, regs.number)
            return
        if search_dir:
            path = name
        elif not directory:
            path = f"./{path}"  # A bare execve filename is relative to cwd.
        metadata = json.dumps([policy["control"], settings])
        redirect(mem, regs, [*policy["relay"], metadata], path, pointers)
        resume_as(pid, regs, EXECVE)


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
        start(policy["command"])
    os.close(reader)
    with os.fdopen(writer, "wb") as ready:
        options = EXITKILL | sum(1 << i for i in (FORK, VFORK, CLONE, SECCOMP))
        ptrace(SEIZE, root, options)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, lambda s, _: os.kill(root, s))
        ready.write(b"1")
    started = False
    while True:
        pid, status = os.waitpid(-1, 0)
        if not os.WIFSTOPPED(status):
            if pid == root:
                return os.waitstatus_to_exitcode(status)
            continue
        event = status >> 16
        sig = os.WSTOPSIG(status)
        try:
            # Seized tracees report attach and wakeup as SIGTRAP. Keep actual
            # group stops suspended until SIGCONT wakes them.
            if event == STOP and sig != signal.SIGTRAP:
                ptrace(LISTEN, pid)
                continue
            if event == SECCOMP:
                # The first exec is the harness itself.
                if started:
                    intercept(pid, policy)
                started = True
            ptrace(CONT, pid, 0 if event else sig)
        except (ProcessLookupError, FileNotFoundError):
            pass  # killed concurrently, waitpid will report the exit


if __name__ == "__main__":
    if sys.platform != "linux" or MACHINE not in ("x86_64", "aarch64"):
        raise SystemExit("requires Linux on x86-64 or Arm64")
    with zipfile.ZipFile(ZIPAPP) as app:
        policy = json.loads(app.read("policy.json"))
    if "control" not in policy:
        control = os.fstat(0)
        policy["control"] = [control.st_dev, control.st_ino]
    rc = supervise(policy)
    sys.exit(rc if rc >= 0 else 128 - rc)
