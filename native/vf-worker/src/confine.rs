//! Workspace process confinement: cgroup v2 memory cap, OOM-killer priorities,
//! shared child PID + mount namespace (`vf-ns-init`), read-only `/var/tmp/agent-tools`,
//! and dropped VM-escape capabilities.

use anyhow::{Context, Result, anyhow, bail, ensure};
use nix::errno::Errno;
use nix::fcntl::{Flock, FlockArg, OFlag, open};
use nix::sys::stat::Mode;
use nix::unistd::{pipe2, setsid, write};
use std::ffi::{CString, OsStr};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const CGROUP_ROOT: &str = "/sys/fs/cgroup";
const AGENT_CGROUP: &str = "/sys/fs/cgroup/vf-agent";
const SYSTEM_CGROUP: &str = "/sys/fs/cgroup/vf-system";
const TOOLS_DIR: &str = "/var/tmp/agent-tools";
const NS_DIR_RUN: &str = "/run/vf-ns";
const NS_DIR_SHM: &str = "/dev/shm/.vf-ns";

const DAEMON_OOM_ADJ: &[u8] = b"-500\n";
const AGENT_OOM_ADJ: &[u8] = b"500\n";

const MIN_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;
const MAX_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;
const MIN_AGENT_MEMORY_BYTES: u64 = 256 * 1024 * 1024;

// Linux capability and prctl constants from <linux/capability.h> and <sys/prctl.h>.
const PR_CAPBSET_DROP: libc::c_int = 24;
const PR_CAP_AMBIENT: libc::c_int = 47;
const PR_CAP_AMBIENT_CLEAR_ALL: libc::c_ulong = 4;
const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

const CAP_LINUX_IMMUTABLE: u32 = 9;
const CAP_SYS_MODULE: u32 = 16;
const CAP_SYS_RAWIO: u32 = 17;
const CAP_SYS_PTRACE: u32 = 19;
const CAP_SYS_ADMIN: u32 = 21;
const CAP_SYS_BOOT: u32 = 22;
const CAP_SYS_TIME: u32 = 25;

const DROPPED_CAPS: [u32; 7] = [
    CAP_LINUX_IMMUTABLE,
    CAP_SYS_MODULE,
    CAP_SYS_RAWIO,
    CAP_SYS_PTRACE,
    CAP_SYS_ADMIN,
    CAP_SYS_BOOT,
    CAP_SYS_TIME,
];

extern "C" fn reap_sigchld(_: libc::c_int) {}

#[repr(C)]
struct CapUserHeader {
    version: u32,
    pid: libc::c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CapUserData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}

fn write_oom_adj(path: &Path, score: &[u8]) {
    if let Ok(mut file) = OpenOptions::new().write(true).open(path) {
        let _ = file.write_all(score);
    }
}

pub fn protect_self() {
    write_oom_adj(Path::new("/proc/self/oom_score_adj"), DAEMON_OOM_ADJ);
}

fn protect_system_daemons() {
    protect_self();
    write_oom_adj(Path::new("/proc/1/oom_score_adj"), DAEMON_OOM_ADJ);
    let Ok(entries) = fs::read_dir("/proc") else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.as_bytes().iter().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let proc_dir = entry.path();
        if let Ok(comm) = fs::read_to_string(proc_dir.join("comm"))
            && comm.trim() == "sandboxd"
        {
            write_oom_adj(&proc_dir.join("oom_score_adj"), DAEMON_OOM_ADJ);
        }
    }
}

fn memtotal_bytes() -> Option<u64> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            total = Some(kib.saturating_mul(1024));
            break;
        }
    }
    let mut bytes = total.filter(|&b| b > 0)?;
    if let Ok(raw) = fs::read_to_string(Path::new(CGROUP_ROOT).join("memory.max"))
        && let Ok(cg_limit) = raw.trim().parse::<u64>()
        && cg_limit > 0
    {
        bytes = bytes.min(cg_limit);
    }
    Some(bytes)
}

pub fn agent_memory_limit_bytes(mem_total_bytes: u64) -> u64 {
    let headroom = (mem_total_bytes / 8)
        .clamp(MIN_HEADROOM_BYTES, MAX_HEADROOM_BYTES)
        .min(mem_total_bytes / 2);
    let floor = MIN_AGENT_MEMORY_BYTES.min(mem_total_bytes);
    mem_total_bytes.saturating_sub(headroom).max(floor)
}

fn enable_memory_subtree(root: &Path) -> Result<()> {
    let subtree = root.join("cgroup.subtree_control");
    let enabled = fs::read_to_string(&subtree).unwrap_or_default();
    if enabled.split_whitespace().any(|c| c == "memory") {
        return Ok(());
    }
    if let Err(err) = fs::write(&subtree, b"+memory\n") {
        if err.raw_os_error() != Some(libc::EBUSY) {
            return Err(err.into());
        }
        // Inside a private cgroup namespace (such as Docker), the root cgroup is
        // a non-root host cgroup and must evacuate internal processes before
        // enabling subtree controllers.
        let system = Path::new(SYSTEM_CGROUP);
        fs::create_dir_all(system)?;
        if let Ok(procs) = fs::read_to_string(root.join("cgroup.procs")) {
            let dest = system.join("cgroup.procs");
            for pid in procs.lines().map(str::trim).filter(|s| !s.is_empty()) {
                let _ = fs::write(&dest, format!("{pid}\n"));
            }
        }
        fs::write(&subtree, b"+memory\n")?;
    }
    Ok(())
}

fn cgroup_is_capped() -> bool {
    fs::read_to_string(Path::new(AGENT_CGROUP).join("memory.max"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .is_some_and(|n| n > 0)
}

pub fn setup_cgroup() -> Option<PathBuf> {
    let root = Path::new(CGROUP_ROOT);
    let controllers = fs::read_to_string(root.join("cgroup.controllers")).ok()?;
    if !controllers.split_whitespace().any(|c| c == "memory") {
        return None;
    }
    let total = memtotal_bytes()?;
    let limit = agent_memory_limit_bytes(total);
    enable_memory_subtree(root).ok()?;
    let agent = PathBuf::from(AGENT_CGROUP);
    fs::create_dir_all(&agent).ok()?;
    if fs::write(agent.join("memory.max"), format!("{limit}\n")).is_err() {
        let _ = fs::remove_dir(&agent);
        return None;
    }
    let _ = fs::write(agent.join("memory.swap.max"), b"0\n");
    Some(agent)
}

fn state_dir() -> Result<PathBuf> {
    for candidate in [NS_DIR_RUN, NS_DIR_SHM] {
        let dir = PathBuf::from(candidate);
        if dir.is_dir() || fs::DirBuilder::new().recursive(true).mode(0o700).create(&dir).is_ok() {
            return Ok(dir);
        }
    }
    bail!("cannot create workspace namespace state directory")
}

fn open_ns_pair(pid: i32) -> Option<(OwnedFd, OwnedFd)> {
    if pid <= 1 {
        return None;
    }
    let proc_dir = PathBuf::from(format!("/proc/{pid}"));
    let cmdline = fs::read(proc_dir.join("cmdline")).ok()?;
    if !cmdline.starts_with(b"vf-ns-init\0") {
        return None;
    }
    if let Ok(stat) = fs::read_to_string(proc_dir.join("stat"))
        && let Some((_, rest)) = stat.rsplit_once(") ")
        && rest.starts_with('Z')
    {
        return None;
    }
    let flags = OFlag::O_RDONLY | OFlag::O_CLOEXEC;
    let pid_ns = open(&proc_dir.join("ns/pid"), flags, Mode::empty()).ok()?;
    let mnt_ns = open(&proc_dir.join("ns/mnt"), flags, Mode::empty()).ok()?;
    Some((pid_ns, mnt_ns))
}

fn spawn_ns_init(dir: &Path, extra_tools: Option<&Path>) -> Result<Option<i32>> {
    let (ready_r, ready_w) = pipe2(OFlag::O_CLOEXEC)?;
    // Pass `ready_w` across exec into `vf-worker ns-init <fd>`.
    let raw_w = ready_w.into_raw_fd();
    let passed_w = unsafe { OwnedFd::from_raw_fd(raw_w) };
    let flags = unsafe { libc::fcntl(passed_w.as_raw_fd(), libc::F_GETFD) };
    ensure!(flags >= 0, "fcntl F_GETFD failed");
    let rc = unsafe {
        libc::fcntl(
            passed_w.as_raw_fd(),
            libc::F_SETFD,
            flags & !libc::FD_CLOEXEC,
        )
    };
    ensure!(rc == 0, "fcntl F_SETFD failed");

    let mut cmd = Command::new("/proc/self/exe");
    cmd.arg0("vf-ns-init")
        .arg("ns-init")
        .arg(passed_w.as_raw_fd().to_string())
        .arg(dir.as_os_str());
    if let Some(extra) = extra_tools {
        cmd.arg(extra.as_os_str());
    }
    let mut child = cmd
        .env_remove("VF_EXEC_ID")
        .env_remove("VF_EXEC_SEQ")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .context("spawning vf-ns-init")?;
    drop(passed_w);

    let mut line = String::new();
    BufReader::new(File::from(ready_r)).read_line(&mut line)?;
    let status = child.wait()?;
    let reply = line.trim();
    if reply == "unsupported" {
        return Ok(None);
    }
    if !status.success() || reply.is_empty() {
        let mut stderr = String::new();
        if let Some(mut err_pipe) = child.stderr.take() {
            use std::io::Read;
            let _ = err_pipe.read_to_string(&mut stderr);
        }
        bail!("vf-ns-init failed ({status}): {}", stderr.trim());
    }
    let ns_pid: i32 = reply.parse().context("invalid vf-ns-init pid")?;
    Ok(Some(ns_pid))
}

fn ensure_namespace() -> Result<Option<(OwnedFd, OwnedFd)>> {
    if unsafe { libc::geteuid() } != 0 {
        return Ok(None);
    }
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(TOOLS_DIR)
        .ok();
    let dir = state_dir()?;
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC)
        .open(dir.join("lock"))?;
    let _guard = Flock::lock(lock_file, FlockArg::LockExclusive)
        .map_err(|(_, errno)| errno)
        .context("locking workspace namespace state")?;

    let pid_path = dir.join("init.pid");
    if let Ok(existing) = fs::read_to_string(&pid_path)
        && let Ok(pid) = existing.trim().parse::<i32>()
        && let Some(pair) = open_ns_pair(pid)
    {
        return Ok(Some(pair));
    }

    let extra_tools = materialize_dir_chain(Path::new(TOOLS_DIR)).unwrap_or(None);
    let Some(pid) = spawn_ns_init(&dir, extra_tools.as_deref())? else {
        return Ok(None);
    };
    let pair = open_ns_pair(pid).ok_or_else(|| anyhow!("vf-ns-init {pid} vanished"))?;
    fs::write(&pid_path, format!("{pid}\n"))?;
    Ok(Some(pair))
}

fn mount_c(
    source: Option<&str>,
    target: &Path,
    fstype: Option<&str>,
    flags: libc::c_ulong,
    data: Option<&str>,
) -> Result<()> {
    let src_c = source.map(CString::new).transpose()?;
    let tgt_c = CString::new(target.as_os_str().as_bytes())?;
    let fs_c = fstype.map(CString::new).transpose()?;
    let data_c = data.map(CString::new).transpose()?;
    let rc = unsafe {
        libc::mount(
            src_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            tgt_c.as_ptr(),
            fs_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            flags,
            data_c
                .as_ref()
                .map_or(std::ptr::null(), |s| s.as_ptr().cast()),
        )
    };
    Errno::result(rc).with_context(|| format!("mount {}", target.display()))?;
    Ok(())
}

/// Replace any symlink component along `path` with a directory bind-mounted to its
/// resolved target so every ancestor is a real directory that `pin_ancestors` can
/// turn into a non-renamable mountpoint. Returns the pre-replacement canonical path
/// when it differs from `path` so both aliases are pinned read-only in `vf-ns-init`.
fn materialize_dir_chain(path: &Path) -> Result<Option<PathBuf>> {
    let orig_canon = fs::canonicalize(path)
        .ok()
        .filter(|canon| canon.as_path() != path);
    let mut cur = PathBuf::from("/");
    for comp in path.components() {
        let std::path::Component::Normal(part) = comp else {
            continue;
        };
        cur.push(part);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_dir() => continue,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                fs::DirBuilder::new().mode(0o755).create(&cur)?;
            }
            Ok(meta) if meta.file_type().is_symlink() => {
                let orig_link = fs::read_link(&cur)?;
                fs::create_dir_all(&cur)?;
                let target = fs::canonicalize(&cur)?;
                let target_str = std::str::from_utf8(target.as_os_str().as_bytes())
                    .context("non-UTF8 symlink target")?;
                fs::remove_file(&cur)?;
                if let Err(err) = fs::DirBuilder::new().mode(0o755).create(&cur) {
                    let _ = std::os::unix::fs::symlink(&orig_link, &cur);
                    return Err(err.into());
                }
                if let Err(err) = mount_c(
                    Some(target_str),
                    &cur,
                    None,
                    (libc::MS_BIND | libc::MS_REC) as libc::c_ulong,
                    None,
                ) {
                    let _ = fs::remove_dir(&cur);
                    let _ = std::os::unix::fs::symlink(&orig_link, &cur);
                    return Err(err);
                }
            }
            Ok(_) => bail!("non-directory component along {}", cur.display()),
            Err(err) => return Err(err.into()),
        }
    }
    Ok(orig_canon)
}

fn pin_ancestors(path: &Path) -> Result<()> {
    let mut ancestors: Vec<&Path> = path
        .ancestors()
        .skip(1)
        .filter(|p| *p != Path::new("/") && !p.as_os_str().is_empty())
        .collect();
    ancestors.reverse();
    for dir in ancestors {
        let Ok(meta) = fs::symlink_metadata(dir) else {
            continue;
        };
        ensure!(
            !meta.file_type().is_symlink() && meta.file_type().is_dir(),
            "ancestor {} is not a real directory",
            dir.display()
        );
        let path_str = std::str::from_utf8(dir.as_os_str().as_bytes())
            .context("non-UTF8 ancestor path")?;
        mount_c(
            Some(path_str),
            dir,
            None,
            (libc::MS_BIND | libc::MS_REC) as libc::c_ulong,
            None,
        )?;
    }
    Ok(())
}

fn bind_readonly(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let path_str = std::str::from_utf8(path.as_os_str().as_bytes())
        .context("non-UTF8 bind path")?;
    mount_c(
        Some(path_str),
        path,
        None,
        (libc::MS_BIND | libc::MS_REC) as libc::c_ulong,
        None,
    )?;
    let path_c = CString::new(path.as_os_str().as_bytes())?;
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    Errno::result(unsafe { libc::statvfs(path_c.as_ptr(), &mut vfs) })?;
    const ST_RELATIME: libc::c_ulong = 4096;
    let mut keep = 0 as libc::c_ulong;
    for (st_flag, ms_flag) in [
        (libc::ST_NOSUID as libc::c_ulong, libc::MS_NOSUID),
        (libc::ST_NODEV as libc::c_ulong, libc::MS_NODEV),
        (libc::ST_NOEXEC as libc::c_ulong, libc::MS_NOEXEC),
        (libc::ST_NOATIME as libc::c_ulong, libc::MS_NOATIME),
        (libc::ST_NODIRATIME as libc::c_ulong, libc::MS_NODIRATIME),
        (ST_RELATIME, libc::MS_RELATIME),
    ] {
        if (vfs.f_flag as libc::c_ulong) & st_flag != 0 {
            keep |= ms_flag as libc::c_ulong;
        }
    }
    let remount_flags =
        (libc::MS_BIND | libc::MS_REMOUNT | libc::MS_RDONLY) as libc::c_ulong | keep;
    mount_c(None, path, None, remount_flags, None)
}

pub fn run_ns_init(ready_fd: RawFd, state_dir: &str, extra_tools: Option<&str>) -> Result<()> {
    let mut ready = unsafe { OwnedFd::from_raw_fd(ready_fd) };
    let rc = unsafe { libc::unshare(libc::CLONE_NEWPID | libc::CLONE_NEWNS) };
    if rc < 0 {
        let err = Errno::last();
        if matches!(err, Errno::EPERM | Errno::EACCES | Errno::EINVAL | Errno::ENOSYS | Errno::EUSERS) {
            write(&mut ready, b"unsupported\n")?;
            return Ok(());
        }
        return Err(err.into());
    }

    let (inner_r, inner_w) = pipe2(OFlag::O_CLOEXEC)?;
    let child_pid = unsafe { libc::fork() };
    if child_pid < 0 {
        return Err(Errno::last().into());
    }
    if child_pid == 0 {
        drop(ready);
        drop(inner_r);
        let init_setup = (|| -> Result<()> {
            setsid()?;
            protect_self();
            mount_c(
                None,
                Path::new("/"),
                None,
                (libc::MS_REC | libc::MS_PRIVATE) as libc::c_ulong,
                None,
            )?;
            mount_c(
                Some("proc"),
                Path::new("/proc"),
                Some("proc"),
                (libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC) as libc::c_ulong,
                None,
            )?;
            pin_ancestors(Path::new(TOOLS_DIR))?;
            bind_readonly(Path::new(TOOLS_DIR))?;
            if let Some(extra) = extra_tools {
                let extra_path = Path::new(extra);
                if extra_path != Path::new(TOOLS_DIR) && extra_path.exists() {
                    pin_ancestors(extra_path)?;
                    bind_readonly(extra_path)?;
                }
            }
            bind_readonly(Path::new(CGROUP_ROOT))?;
            if let Ok(mountinfo) = fs::read_to_string("/proc/self/mountinfo") {
                let prefix = format!("{CGROUP_ROOT}/");
                for line in mountinfo.lines() {
                    if let Some(mp) = line.split_whitespace().nth(4)
                        && mp.starts_with(&prefix)
                    {
                        let _ = bind_readonly(Path::new(mp));
                    }
                }
            }
            let state = Path::new(state_dir);
            if state.is_dir() {
                let _ = pin_ancestors(state);
                let _ = mount_c(
                    Some("tmpfs"),
                    state,
                    Some("tmpfs"),
                    (libc::MS_RDONLY | libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC)
                        as libc::c_ulong,
                    Some("size=4k,mode=0555"),
                );
            }
            let devnull = open("/dev/null", OFlag::O_RDWR, Mode::empty())?;
            for fd in 0..=2 {
                if devnull.as_raw_fd() != fd {
                    unsafe { libc::dup2(devnull.as_raw_fd(), fd) };
                }
            }
            if devnull.as_raw_fd() > 2 {
                drop(devnull);
            }
            Ok(())
        })();
        if let Err(err) = init_setup {
            let _ = write(&inner_w, format!("err:{err:#}\n").as_bytes());
            std::process::exit(1);
        }
        unsafe {
            let _ = libc::prctl(libc::PR_SET_NAME, c"vf-ns-init".as_ptr(), 0, 0, 0);
            // Keep `dumpable = 1` and only `CAP_SYS_ADMIN` in `permitted` (with
            // `effective = 0`): a root `vf-worker` with `CAP_SYS_ADMIN` but without
            // `CAP_SYS_PTRACE` can still open `/proc/<pid>/ns/*`, while confined
            // commands (which drop `CAP_SYS_ADMIN` and `CAP_SYS_PTRACE`) fail
            // `cap_issubset` and cannot ptrace or inspect PID 1.
            let _ = retain_only_sys_admin_permitted();
        }
        let mut sigchld: libc::sigset_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::sigemptyset(&mut sigchld);
            libc::sigaddset(&mut sigchld, libc::SIGCHLD);
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = reap_sigchld as *const () as libc::sighandler_t;
            sa.sa_mask = sigchld;
            sa.sa_flags = libc::SA_RESTART | libc::SA_NOCLDSTOP;
            libc::sigaction(libc::SIGCHLD, &sa, std::ptr::null_mut());
            libc::pthread_sigmask(libc::SIG_BLOCK, &sigchld, std::ptr::null_mut());
        }
        let _ = write(&inner_w, b"ok\n");
        drop(inner_w);
        // PID 1 of the child PID namespace: reap adopted orphans forever.
        loop {
            let mut status = 0;
            let waited = unsafe { libc::waitpid(-1, &mut status, 0) };
            if waited < 0 && Errno::last() == Errno::ECHILD {
                let mut signal = 0;
                unsafe { libc::sigwait(&sigchld, &mut signal) };
            }
        }
    }

    drop(inner_w);
    let mut msg = String::new();
    BufReader::new(File::from(inner_r)).read_line(&mut msg)?;
    if msg.trim() != "ok" {
        let mut status = 0;
        unsafe { libc::waitpid(child_pid, &mut status, 0) };
        bail!("child namespace init failed: {}", msg.trim());
    }
    write(&ready, format!("{child_pid}\n").as_bytes())?;
    Ok(())
}

pub fn setup() -> Result<()> {
    protect_system_daemons();
    let _ = setup_cgroup();
    if let Err(err) = ensure_namespace() {
        // Degrade cleanly on restricted container engines while surfacing unexpected bugs.
        eprintln!("vf-worker setup namespace skipped: {err:#}");
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct UserCreds {
    pub uid: libc::uid_t,
    pub gid: libc::gid_t,
    pub tty_gid: libc::gid_t,
    pub groups: Vec<libc::gid_t>,
    pub name: Option<String>,
    pub home: Option<String>,
    pub switch_ids: bool,
}

pub fn resolve_user(spec: &str) -> Result<UserCreds> {
    let spec = spec.trim();
    ensure!(!spec.is_empty(), "empty workspace user specification");
    let (user_part, group_part) = match spec.split_once(':') {
        Some((u, g)) => (u, Some(g).filter(|s| !s.is_empty())),
        None => (spec, None),
    };
    ensure!(!user_part.is_empty(), "missing user in specification: {spec}");

    let passwd = fs::read_to_string("/etc/passwd").unwrap_or_default();
    let group_db = fs::read_to_string("/etc/group").unwrap_or_default();

    let mut tty_gid = None;
    let mut parsed_groups: Vec<(&str, libc::gid_t, &str)> = Vec::new();
    for line in group_db.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.splitn(4, ':');
        let (Some(gname), Some(_), Some(gid_str), Some(members)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if let Ok(gid) = gid_str.parse::<libc::gid_t>() {
            if gname == "tty" && tty_gid.is_none() {
                tty_gid = Some(gid);
            }
            parsed_groups.push((gname, gid, members));
        }
    }

    let numeric_uid = user_part
        .bytes()
        .all(|b| b.is_ascii_digit())
        .then(|| user_part.parse::<libc::uid_t>())
        .transpose()
        .context("invalid numeric workspace uid")?;

    let mut matched: Option<(String, libc::uid_t, libc::gid_t, String)> = None;
    for line in passwd.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.splitn(7, ':');
        let (Some(uname), Some(_), Some(uid_str), Some(gid_str), Some(_), Some(home)) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            continue;
        };
        let (Ok(uid), Ok(gid)) = (uid_str.parse::<libc::uid_t>(), gid_str.parse::<libc::gid_t>())
        else {
            continue;
        };
        let hit = match numeric_uid {
            Some(target_uid) => uid == target_uid,
            None => uname == user_part,
        };
        if hit {
            matched = Some((uname.to_owned(), uid, gid, home.to_owned()));
            break;
        }
    }

    let (uid, default_gid, name, home) = match (numeric_uid, matched) {
        (_, Some((uname, uid, gid, home))) => (
            uid,
            gid,
            Some(uname),
            (!home.is_empty()).then_some(home),
        ),
        (Some(uid), None) => (uid, uid, None, None),
        (None, None) => bail!("unknown workspace user: {user_part}"),
    };

    let (gid, groups) = if let Some(gpart) = group_part {
        let explicit_gid = if gpart.bytes().all(|b| b.is_ascii_digit()) {
            gpart
                .parse::<libc::gid_t>()
                .context("invalid numeric workspace gid")?
        } else {
            parsed_groups
                .iter()
                .find(|(gname, _, _)| *gname == gpart)
                .map(|(_, gid, _)| *gid)
                .ok_or_else(|| anyhow!("unknown workspace group: {gpart}"))?
        };
        (explicit_gid, vec![explicit_gid])
    } else {
        let mut gids = vec![default_gid];
        if let Some(uname) = name.as_deref() {
            for (_, ggid, members) in &parsed_groups {
                if !gids.contains(ggid)
                    && members
                        .split(',')
                        .map(str::trim)
                        .any(|member| !member.is_empty() && member == uname)
                {
                    gids.push(*ggid);
                }
            }
        }
        (default_gid, gids)
    };

    ensure!(
        uid != libc::uid_t::MAX && gid != libc::gid_t::MAX && !groups.contains(&libc::gid_t::MAX),
        "invalid workspace uid or gid"
    );
    Ok(UserCreds {
        uid,
        gid,
        tty_gid: tty_gid.unwrap_or(gid),
        groups,
        name,
        home,
        switch_ids: uid != 0 || gid != 0 || group_part.is_some(),
    })
}

pub struct Confinement {
    cgroup_procs: Option<OwnedFd>,
    _pid_ns: Option<OwnedFd>,
    mnt_ns: Option<OwnedFd>,
    creds: Option<UserCreds>,
    cwd: CString,
}

impl Confinement {
    pub fn prepare(cwd: &Path, creds: Option<UserCreds>) -> Result<Self> {
        protect_self();
        if let Some(c) = &creds
            && c.switch_ids
            && unsafe { libc::geteuid() } != 0
            && (unsafe { libc::geteuid() } != c.uid || unsafe { libc::getegid() } != c.gid)
        {
            bail!("switching to workspace user {} requires root worker", c.uid);
        }
        if unsafe { libc::geteuid() } == 0 && !cgroup_is_capped() {
            let _ = setup_cgroup();
        }
        let cgroup_procs = cgroup_is_capped()
            .then(|| {
                open(
                    Path::new(AGENT_CGROUP).join("cgroup.procs").as_path(),
                    OFlag::O_WRONLY | OFlag::O_CLOEXEC,
                    Mode::empty(),
                )
                .ok()
            })
            .flatten();
        let mut pid_ns = None;
        let mut mnt_ns = None;
        if let Ok(Some((pfd, mfd))) = ensure_namespace() {
            let rc = unsafe { libc::setns(pfd.as_raw_fd(), libc::CLONE_NEWPID) };
            if rc == 0 {
                pid_ns = Some(pfd);
                mnt_ns = Some(mfd);
            }
        }
        let cwd = CString::new(OsStr::new(cwd).as_bytes())
            .context("workspace cwd contains interior NUL")?;
        Ok(Self {
            cgroup_procs,
            _pid_ns: pid_ns,
            mnt_ns,
            creds,
            cwd,
        })
    }

    pub fn creds(&self) -> Option<&UserCreds> {
        self.creds.as_ref()
    }

    /// Async-signal-safe confinement steps executed in the child between `fork` and `exec`.
    pub unsafe fn apply_in_child(&self) -> io::Result<()> {
        if let Some(cg) = &self.cgroup_procs {
            let _ = unsafe { libc::write(cg.as_raw_fd(), b"0\n".as_ptr().cast(), 2) };
        }
        let oom_fd = unsafe {
            libc::open(
                c"/proc/self/oom_score_adj".as_ptr(),
                libc::O_WRONLY | libc::O_CLOEXEC,
            )
        };
        if oom_fd >= 0 {
            let _ = unsafe {
                libc::write(oom_fd, AGENT_OOM_ADJ.as_ptr().cast(), AGENT_OOM_ADJ.len())
            };
            unsafe { libc::close(oom_fd) };
        }
        if let Some(mnt) = &self.mnt_ns
            && unsafe { libc::setns(mnt.as_raw_fd(), libc::CLONE_NEWNS) } < 0
        {
            return Err(io::Error::last_os_error());
        }
        if unsafe { libc::geteuid() } == 0 {
            unsafe { drop_dangerous_caps()? };
            if let Some(creds) = &self.creds
                && creds.switch_ids
            {
                if unsafe { libc::setgroups(creds.groups.len() as _, creds.groups.as_ptr()) } < 0 {
                    return Err(io::Error::last_os_error());
                }
                if unsafe { libc::setresgid(creds.gid, creds.gid, creds.gid) } < 0 {
                    return Err(io::Error::last_os_error());
                }
                if unsafe { libc::setresuid(creds.uid, creds.uid, creds.uid) } < 0 {
                    return Err(io::Error::last_os_error());
                }
            }
        }
        if unsafe { libc::chdir(self.cwd.as_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

unsafe fn retain_only_sys_admin_permitted() -> io::Result<()> {
    let _ = unsafe { libc::prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) };
    let hdr = CapUserHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let mut data = [CapUserData::default(); 2];
    data[(CAP_SYS_ADMIN >> 5) as usize].permitted = 1u32 << (CAP_SYS_ADMIN & 31);
    if unsafe { libc::syscall(libc::SYS_capset, &hdr, data.as_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

unsafe fn drop_dangerous_caps() -> io::Result<()> {
    let _ = unsafe { libc::prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) };
    for &cap in &DROPPED_CAPS {
        if unsafe { libc::prctl(PR_CAPBSET_DROP, cap as libc::c_ulong, 0, 0, 0) } < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINVAL) {
                return Err(err);
            }
        }
    }
    let mut hdr = CapUserHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let mut data = [CapUserData::default(); 2];
    if unsafe { libc::syscall(libc::SYS_capget, &mut hdr, data.as_mut_ptr()) } == 0 {
        for &cap in &DROPPED_CAPS {
            let idx = (cap >> 5) as usize;
            let mask = !(1u32 << (cap & 31));
            if idx < data.len() {
                data[idx].effective &= mask;
                data[idx].permitted &= mask;
                data[idx].inheritable &= mask;
            }
        }
        hdr.pid = 0;
        if unsafe { libc::syscall(libc::SYS_capset, &hdr, data.as_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}
