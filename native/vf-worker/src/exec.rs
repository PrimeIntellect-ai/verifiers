//! Run one workspace command. The worker's stdio is the control transport,
//! distinct from the command's pipes, PTY, or inherited workspace files.

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use nix::errno::Errno;
use nix::fcntl::{FcntlArg::*, FdFlag, OFlag, fcntl};
use nix::poll::{PollFd, PollFlags, PollTimeout, poll};
use nix::pty::{Winsize, openpty};
use nix::sys::memfd::{MFdFlags, memfd_create};
use nix::sys::signal::{SigSet, Signal, killpg};
use nix::sys::signalfd::{SfdFlags, SignalFd};
use nix::sys::socket::{ControlMessageOwned, MsgFlags, recvmsg};
use nix::sys::stat::{Mode, fchmod, fstat};
use nix::unistd::{Gid, Pid, Uid, Whence, chown, dup2, fchown, lseek, read, setsid, write};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, IoSliceMut, Read, StdinLock, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const LIMIT: usize = 16 * 1024 * 1024;
const CHUNK: usize = 65536;
// A full input window, base64 encoded, plus the JSON envelope.
const FRAME_LIMIT: usize = LIMIT.div_ceil(3) * 4 + 1024;
const TERMINAL_ENV_KEYS: [&str; 5] = ["TERM", "PAGER", "GIT_PAGER", "PS1", "PROMPT_COMMAND"];

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct Launch {
    argv: Vec<String>,
    executable: Option<String>,
    cwd: PathBuf,
    pty: Option<[u16; 2]>,
    pty_fds: Option<[bool; 3]>,
    #[serde(default)]
    terminal_settings: HashMap<String, String>,
    // Programs such as rg read a pipe, even an empty one, instead of their cwd.
    #[serde(default)]
    null_stdin: bool,
    #[serde(default = "default_true")]
    keep_detached: bool,
    #[serde(default)]
    files: Vec<Descriptor>,
    #[serde(default)]
    handles: Vec<Descriptor>,
    token: Option<String>,
    output_dir: Option<PathBuf>,
    output_limit: Option<usize>,
}

#[derive(Deserialize)]
struct Descriptor {
    fd: RawFd,
    offset: i64,
    size: Option<u64>,
    flags: Option<i32>,
    group: Option<u32>,
}

#[derive(Deserialize)]
struct Control {
    stdin: Option<String>,
    #[serde(default)]
    eof: bool,
    #[serde(default)]
    drain: bool,
    resize: Option<[u16; 2]>,
    signal: Option<i32>,
}

type Files = HashMap<RawFd, OwnedFd>;

fn receive(
    socket: &UnixDatagram,
    proof: &[u8],
    item: &Descriptor,
    shared: &mut HashMap<u64, OwnedFd>,
) -> Result<(OwnedFd, bool)> {
    let mut data = [0; 28];
    let mut ancillary = nix::cmsg_space!([RawFd; 1]);
    let mut iov = [IoSliceMut::new(&mut data)];
    let msg = recvmsg::<()>(
        socket.as_raw_fd(),
        &mut iov,
        Some(&mut ancillary),
        MsgFlags::MSG_CMSG_CLOEXEC,
    )?;
    let mut fds = Vec::new();
    for cmsg in msg.cmsgs()? {
        if let ControlMessageOwned::ScmRights(rights) = cmsg {
            // Each SCM_RIGHTS entry is a newly allocated descriptor we own.
            fds.extend(
                rights
                    .into_iter()
                    .map(|fd| unsafe { OwnedFd::from_raw_fd(fd) }),
            );
        }
    }
    ensure!(
        !msg.flags
            .intersects(MsgFlags::MSG_TRUNC | MsgFlags::MSG_CTRUNC)
            && msg.bytes == 28
            && &data[..16] == proof
            && data[16..20] == item.fd.to_be_bytes()
            && fds.len() == 1,
        "invalid workspace descriptor handoff"
    );
    let fh = u64::from_be_bytes(data[20..28].try_into().unwrap());
    let fd = fds.pop().unwrap();
    let flags = item.flags.context("missing descriptor flags")?;
    ensure!(
        fstat(&fd)?.st_mode & libc::S_IFMT == libc::S_IFREG
            && (fcntl(&fd, F_GETFL)? ^ flags) & libc::O_ACCMODE == 0,
        "workspace descriptor access mismatch"
    );
    if let Some(existing) = shared.get(&fh) {
        return Ok((existing.try_clone()?, false));
    }
    // Reopen once per FUSE handle (`fh`) so dup'd descriptors in the child share
    // one open file description while `vf-worker fs` keeps its own flags isolated.
    let restore = OFlag::from_bits_retain(flags) & (OFlag::O_APPEND | OFlag::O_NONBLOCK);
    let mut opts = OpenOptions::new();
    match flags & libc::O_ACCMODE {
        libc::O_RDONLY => {
            opts.read(true);
        }
        libc::O_WRONLY => {
            opts.write(true);
        }
        libc::O_RDWR => {
            opts.read(true).write(true);
        }
        _ => anyhow::bail!("invalid descriptor access mode"),
    }
    opts.custom_flags(restore.bits() | libc::O_CLOEXEC);
    let proc_fd = format!("/proc/self/fd/{}", fd.as_raw_fd());
    let isolated: OwnedFd = match opts.open(&proc_fd) {
        Ok(reopened) => reopened.into(),
        Err(err) if err.raw_os_error() == Some(libc::EACCES) => {
            let mode = fstat(&fd)?.st_mode & 0o7777;
            fchmod(&fd, Mode::from_bits_truncate(mode | 0o600))?;
            let retry = opts.open(&proc_fd);
            let _ = fchmod(&fd, Mode::from_bits_truncate(mode));
            retry?.into()
        }
        Err(err) => return Err(err.into()),
    };
    let cloned = isolated.try_clone()?;
    shared.insert(fh, isolated);
    Ok((cloned, true))
}

fn inputs(launch: &Launch, requests: &mut StdinLock<'_>) -> Result<Files> {
    let handoff = !launch.handles.is_empty();
    let items = if handoff {
        ensure!(launch.files.is_empty(), "conflicting workspace inputs");
        &launch.handles
    } else {
        &launch.files
    };
    let mut files = Files::new();
    // Reserve exact slots before opening sockets, receiving descriptors or
    // allocating pipes. Never overwrite the worker's own descriptors.
    for item in items {
        let fd = item.fd;
        ensure!(
            fd >= 0 && (handoff || !matches!(fd, 1 | 2)),
            "invalid file descriptor: {fd}"
        );
        if fd >= 3 {
            let slot = fcntl(&*requests, F_DUPFD_CLOEXEC(fd))?;
            // F_DUPFD_CLOEXEC returns a fresh descriptor, never an existing one.
            let slot = unsafe { OwnedFd::from_raw_fd(slot) };
            ensure!(slot.as_raw_fd() == fd, "invalid file descriptor: {fd}");
            files.insert(fd, slot);
        }
    }
    let mut token = [0; 32];
    let socket = if handoff {
        hex::decode_to_slice(
            launch.token.as_ref().context("missing descriptor token")?,
            &mut token,
        )?;
        let name = format!("vf-{}", hex::encode(&token[..16]));
        let socket = UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(name)?)?;
        socket.set_read_timeout(Some(Duration::from_secs(10)))?;
        writeln!(io::stdout(), "{}", json!({"handoff": true}))?;
        Some(socket)
    } else {
        None
    };
    let mut shared = HashMap::new();
    let mut shared_files: HashMap<u32, OwnedFd> = HashMap::new();
    for item in items {
        let (file, seek) = if let Some(socket) = &socket {
            receive(socket, &token[16..], item, &mut shared)
                .context("workspace descriptor handoff")?
        } else if let Some(grp) = item.group
            && let Some(existing) = shared_files.get(&grp)
        {
            (existing.try_clone()?, false)
        } else {
            // Read exactly the snapshot, leaving coalesced control lines buffered.
            let size = item.size.context("missing workspace file size")?;
            let mut mem = File::from(memfd_create("workspace-input", MFdFlags::MFD_CLOEXEC)?);
            let n = io::copy(&mut requests.take(size), &mut mem)?;
            ensure!(n == size, "incomplete workspace file");
            let opened: OwnedFd = File::open(format!("/proc/self/fd/{}", mem.as_raw_fd()))?.into();
            if let Some(grp) = item.group {
                shared_files.insert(grp, opened.try_clone()?);
            }
            (opened, true)
        };
        if seek {
            lseek(&file, item.offset, Whence::SeekSet)?;
        }
        if item.fd >= 3 {
            // dup2 clears CLOEXEC only on the reserved child slot.
            dup2(file, files.get_mut(&item.fd).unwrap())?;
        } else {
            ensure!(
                files.insert(item.fd, file).is_none(),
                "duplicate workspace descriptor"
            );
        }
    }
    Ok(files)
}

fn winsize([ws_row, ws_col]: [u16; 2]) -> Winsize {
    Winsize {
        ws_row,
        ws_col,
        ws_xpixel: 0,
        ws_ypixel: 0,
    }
}

struct Terminal {
    master: OwnedFd,
    fds: [bool; 3],
}

fn spawn(
    launch: &Launch,
    files: &Files,
    signals: SigSet,
    confinement: Option<crate::confine::Confinement>,
) -> Result<(Child, Option<Terminal>)> {
    let argv0 = launch.argv.first().context("empty workspace command")?;
    let mut cmd = Command::new(launch.executable.as_ref().unwrap_or(argv0));
    cmd.arg0(argv0).args(&launch.argv[1..]);
    if confinement.is_none() {
        cmd.current_dir(&launch.cwd);
    } else if let Some(creds) = confinement.as_ref().and_then(|c| c.creds())
        && creds.switch_ids
    {
        let current_home = std::env::var("HOME").ok();
        if matches!(current_home.as_deref(), None | Some("") | Some("/root"))
            && let Some(home) = &creds.home
        {
            cmd.env("HOME", home);
        }
        if let Some(name) = &creds.name {
            if matches!(std::env::var("USER").ok().as_deref(), None | Some("") | Some("root")) {
                cmd.env("USER", name);
            }
            if matches!(
                std::env::var("LOGNAME").ok().as_deref(),
                None | Some("") | Some("root")
            ) {
                cmd.env("LOGNAME", name);
            }
        }
    }
    // ExecutionConnection supplies a hex UUID and a numeric sequence outside
    // the launch request. Parse into integers so only typed IDs reach `env`.
    if let Ok(marker) = std::env::var("VF_EXEC_ID") {
        ensure!(marker.len() == 32, "invalid workspace execution marker");
        let marker_id =
            u128::from_str_radix(&marker, 16).context("invalid workspace execution marker")?;
        let seq = std::env::var("VF_EXEC_SEQ")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<u64>())
            .transpose()
            .context("invalid workspace execution sequence")?;
        cmd.env_remove("VF_EXEC_SEQ");
        let value = match (launch.keep_detached, seq) {
            (true, Some(seq)) => format!("{marker_id:032x}:{seq}"),
            (true, None) => format!("{marker_id:032x}:{}", nix::unistd::getpid()),
            (false, _) => format!("{marker_id:032x}"),
        };
        cmd.env("VF_EXEC_ID", value);
    }
    let pty = if let Some(size) = launch.pty {
        for (key, value) in &launch.terminal_settings {
            ensure!(
                TERMINAL_ENV_KEYS.contains(&key.as_str()),
                "disallowed terminal setting: {key}"
            );
            cmd.env(key, value);
        }
        let pty = openpty(Some(&winsize(size)), None)?;
        fcntl(&pty.master, F_SETFD(FdFlag::FD_CLOEXEC))?;
        if let Some(creds) = confinement.as_ref().and_then(|c| c.creds())
            && creds.switch_ids
            && unsafe { libc::geteuid() } == 0
        {
            let _ = fchown(
                &pty.slave,
                Some(Uid::from_raw(creds.uid)),
                Some(Gid::from_raw(creds.tty_gid)),
            );
            let mode = if creds.tty_gid != creds.gid { 0o620 } else { 0o600 };
            let _ = fchmod(&pty.slave, Mode::from_bits_truncate(mode));
        }
        Some(pty)
    } else {
        None
    };
    let mut fds = launch.pty_fds.unwrap_or([true; 3]);
    for (fd, attached) in fds.iter_mut().enumerate() {
        *attached &= pty.is_some() && !files.contains_key(&(fd as RawFd));
    }
    let stdio = |fd: RawFd| -> io::Result<Stdio> {
        let slave = pty.as_ref().filter(|_| fds[fd as usize]).map(|p| &p.slave);
        match files.get(&fd).or(slave) {
            Some(file) => Ok(file.try_clone()?.into()),
            None => Ok(Stdio::piped()),
        }
    };
    let stdin = if launch.null_stdin {
        Stdio::null()
    } else {
        stdio(0)?
    };
    cmd.stdin(stdin).stdout(stdio(1)?).stderr(stdio(2)?);
    // Drop the original slave before fork.
    let terminal = pty.map(|p| Terminal {
        master: p.master,
        fds,
    });
    let controlling = fds.iter().position(|&attached| attached);
    // Only async-signal-safe operations between fork and exec.
    unsafe {
        cmd.pre_exec(move || {
            signals.thread_unblock()?;
            if let Some(plan) = &confinement {
                plan.apply_in_child()?;
            }
            setsid()?;
            if let Some(fd) = controlling {
                Errno::result(libc::ioctl(fd as RawFd, libc::TIOCSCTTY, 0))?;
            }
            Ok(())
        });
    }
    Ok((cmd.spawn()?, terminal))
}

fn send(fd: impl AsFd, data: &mut VecDeque<u8>) -> nix::Result<()> {
    if !data.is_empty() {
        match write(fd, data.as_slices().0) {
            Ok(n) => {
                data.drain(..n);
            }
            Err(Errno::EAGAIN) => (),
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn signal_group(pid: Pid, signal: Signal) -> Result<()> {
    match killpg(pid, signal) {
        Ok(()) | Err(Errno::ESRCH) => Ok(()),
        Err(err) => Err(err.into()),
    }
}

#[derive(Default)]
struct Input {
    writer: Option<OwnedFd>,
    pty: bool,
    eof: bool,
    drain: bool,
    cancelled: bool,
    line: Vec<u8>,
    deferred: Option<String>,
    pending: VecDeque<u8>,
}

impl Input {
    fn transfer(
        &mut self,
        requests: &mut StdinLock<'_>,
        pid: Pid,
        master: Option<&OwnedFd>,
    ) -> Result<bool> {
        // Free space before reading: a control frame already buffered by
        // StdinLock won't wake poll when we drop below the input limit.
        if let Some(fd) = &self.writer {
            match send(fd, &mut self.pending) {
                Ok(()) => (),
                Err(Errno::EIO | Errno::EPIPE) => {
                    self.pending.clear();
                    self.deferred = None;
                    self.writer = None;
                }
                Err(err) => return Err(err.into()),
            }
        }
        // The proxy waits for a drain acknowledgement between input windows.
        // For an unwindowed sender, backpressure only the first excess data
        // frame, never the signal, resize or EOF following a full window.
        while self.deferred.is_none() || self.pending.len() < LIMIT {
            if let Some(data) = self.deferred.take() {
                let data = STANDARD.decode(data)?;
                ensure!(data.len() <= LIMIT, "oversized workspace stdin");
                self.pending.extend(data);
            }
            // read_until preserves a partial frame across WouldBlock.
            let room = FRAME_LIMIT - self.line.len();
            match requests.take(room as u64).read_until(b'\n', &mut self.line) {
                Ok(_) if !self.line.ends_with(b"\n") => {
                    ensure!(
                        self.line.len() < FRAME_LIMIT,
                        "oversized workspace input frame"
                    );
                    return Ok(false); // Disconnect, not command EOF.
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                result => result?,
            };
            let msg: Control = serde_json::from_slice(&self.line)?;
            self.line.clear();
            if let Some(data) = msg.stdin {
                if !self.eof && self.writer.is_some() {
                    self.deferred = Some(data);
                }
            } else if msg.eof && !self.eof {
                self.eof = true;
                if self.pty && self.writer.is_some() {
                    self.pending.extend([4, 4]); // Flush a partial line, then EOF.
                }
            } else if msg.drain {
                self.drain = true;
            } else if let Some(size) = msg.resize
                && let Some(fd) = master
            {
                Errno::result(unsafe {
                    libc::ioctl(fd.as_raw_fd(), libc::TIOCSWINSZ, &winsize(size))
                })?;
            } else if let Some(sig @ (Signal::SIGTERM | Signal::SIGKILL)) =
                msg.signal.and_then(|n| Signal::try_from(n).ok())
            {
                self.cancelled = true;
                signal_group(pid, sig)?;
            }
        }
        if self.eof && !self.pty && self.pending.is_empty() {
            self.writer = None;
        }
        Ok(true)
    }
}

fn output(
    fd: &OwnedFd,
    name: &str,
    events: &mut VecDeque<u8>,
    done: bool,
    pty: bool,
) -> Result<bool> {
    // A detached service may retain and keep writing the pipe. After exit,
    // drain only bytes already buffered (PTYs can require several short reads).
    let mut remaining = CHUNK as i32;
    if done && !pty {
        Errno::result(unsafe { libc::ioctl(fd.as_raw_fd(), libc::FIONREAD, &mut remaining) })?;
    }
    let mut buf = [0; CHUNK];
    while remaining > 0 {
        match read(fd, &mut buf[..CHUNK.min(remaining as usize)]) {
            Ok(0) | Err(Errno::EIO) => return Ok(false), // Last PTY slave closed.
            Err(Errno::EAGAIN) => break,
            Err(err) => return Err(err.into()),
            Ok(n) => {
                writeln!(events, "{}", json!({(name): STANDARD.encode(&buf[..n])}))?;
                if !done {
                    break;
                }
                remaining -= n as i32;
            }
        }
    }
    Ok(!done)
}

fn relay(
    child: &mut Child,
    terminal: Option<Terminal>,
    requests: &mut StdinLock<'_>,
    stop: &SignalFd,
    child_events: &SignalFd,
    keep_detached: bool,
) -> Result<(Option<i32>, bool)> {
    let [stdin, stdout, stderr] = terminal.as_ref().map_or([false; 3], |t| t.fds);
    let mut input = Input {
        writer: match &terminal {
            Some(t) if stdin => Some(t.master.try_clone()?),
            _ => child.stdin.take().map(OwnedFd::from),
        },
        pty: stdin,
        ..Input::default()
    };
    // If only stdin is a terminal, its echo belongs on the terminal, not
    // either of the two redirected outputs.
    let tty_name = if stdout {
        "stdout"
    } else if stderr {
        "stderr"
    } else {
        "tty"
    };
    let mut streams = [
        ("stdout", child.stdout.take().map(OwnedFd::from), false),
        ("stderr", child.stderr.take().map(OwnedFd::from), false),
        (tty_name, terminal.map(|t| t.master), true),
    ];
    let transport = io::stdout();
    fcntl(&*requests, F_SETFL(OFlag::O_NONBLOCK))?;
    fcntl(&transport, F_SETFL(OFlag::O_NONBLOCK))?;
    for fd in input
        .writer
        .iter()
        .chain(streams.iter().filter_map(|(_, fd, _)| fd.as_ref()))
    {
        fcntl(fd, F_SETFL(OFlag::O_NONBLOCK))?;
    }

    let pid = Pid::from_raw(child.id() as i32);
    let mut events = VecDeque::new();
    let mut announced_done = !keep_detached;
    let mut sent_done = !keep_detached;
    let mut stop_requested = false;
    let mut cancelled = false;
    loop {
        let status = child.try_wait()?;
        if status.is_some() {
            input.writer = None;
            // TERM can stop the leader without stopping its children. Do not
            // wait for a backpressured output stream to finish group cleanup.
            if std::mem::take(&mut input.cancelled) {
                cancelled = true;
                announced_done = true;
                sent_done = true;
                signal_group(pid, Signal::SIGKILL)?;
            } else if !announced_done {
                announced_done = true;
                events.extend(b"{\"detached_ready\":true}\n");
            }
        } else if !input.transfer(requests, pid, streams[2].1.as_ref())? {
            return Ok((None, cancelled));
        }
        if events.is_empty() || status.is_some() {
            for (name, stream, pty) in &mut streams {
                if let Some(fd) = stream
                    && !output(fd, name, &mut events, status.is_some(), *pty)?
                {
                    *stream = None;
                }
            }
        }
        match send(&transport, &mut events) {
            Ok(()) => (),
            Err(Errno::EPIPE) => return Ok((None, cancelled)),
            Err(err) => return Err(err.into()),
        }
        if announced_done && events.is_empty() {
            sent_done = true;
        }
        if stop_requested && (status.is_none() || sent_done) {
            return Ok((None, cancelled));
        }
        if let Some(status) = status
            && events.is_empty()
        {
            return Ok((
                Some(status.code().unwrap_or_else(|| -status.signal().unwrap())),
                cancelled,
            ));
        }
        if input.drain && input.pending.is_empty() && events.is_empty() {
            events.extend(b"{\"drained\":true}\n");
            input.drain = false;
        }

        // Keep servicing control messages even when output is backpressured.
        let mut receive = PollFlags::empty();
        receive.set(
            PollFlags::POLLIN,
            status.is_none() && input.deferred.is_none(),
        );
        let mut transmit = PollFlags::empty();
        transmit.set(PollFlags::POLLOUT, !events.is_empty());
        let mut watch = vec![
            PollFd::new(stop.as_fd(), PollFlags::POLLIN),
            PollFd::new(requests.as_fd(), receive),
            PollFd::new(transport.as_fd(), transmit),
            PollFd::new(child_events.as_fd(), PollFlags::POLLIN),
        ];
        if events.is_empty() {
            for fd in streams.iter().filter_map(|(_, fd, _)| fd.as_ref()) {
                watch.push(PollFd::new(fd.as_fd(), PollFlags::POLLIN));
            }
        }
        if let Some(fd) = &input.writer
            && !input.pending.is_empty()
        {
            watch.push(PollFd::new(fd.as_fd(), PollFlags::POLLOUT));
        }
        poll(&mut watch, PollTimeout::NONE)?;
        let disconnected = PollFlags::POLLERR | PollFlags::POLLHUP;
        if watch[0].any() == Some(true) {
            while stop.read_signal()?.is_some() {}
            stop_requested = true;
        }
        if (stop_requested && (status.is_none() || sent_done))
            || watch[1..3]
                .iter()
                .any(|fd| fd.revents().unwrap().intersects(disconnected))
        {
            return Ok((None, cancelled));
        }
        if watch[3].any() == Some(true) {
            child_events.read_signal()?;
        }
    }
}

// Validate the entire bounded set before publishing any output files.
fn outputs(dir: File, limit: usize) -> Result<Vec<Value>> {
    let mut events = Vec::new();
    let mut remaining = limit.min(LIMIT);
    for (index, entry) in fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd()))?.enumerate() {
        ensure!(index < 128, "too many workspace output files");
        let entry = entry?;
        // Check both sides of open: don't wake FIFO writers or follow a replacement.
        if !entry.file_type()?.is_file() {
            continue;
        }
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(entry.path())?;
        if !file.metadata()?.is_file() {
            continue;
        }
        let mut data = Vec::new();
        file.take(remaining as u64 + 1).read_to_end(&mut data)?;
        ensure!(
            data.len() <= remaining,
            "workspace output files exceeded limit"
        );
        remaining -= data.len();
        let name = crate::fs::name(&entry.file_name());
        events.push(json!({"path": name, "data": STANDARD.encode(data)}));
    }
    Ok(events)
}

fn execute(
    launch: &Launch,
    files: &Files,
    requests: &mut StdinLock<'_>,
    signals: SigSet,
    confinement: Option<crate::confine::Confinement>,
) -> Result<(Option<i32>, Vec<Value>, bool)> {
    let dir = launch
        .output_dir
        .as_ref()
        .map(|path| {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                .open(path)
        })
        .transpose()?;
    // A child can exit without waking either pipe. Consume only SIGCHLD,
    // leaving cancellation pending until the command group is cleaned up.
    let mut cancel = signals;
    cancel.remove(Signal::SIGCHLD);
    let flags = SfdFlags::SFD_CLOEXEC | SfdFlags::SFD_NONBLOCK;
    let stop = SignalFd::with_flags(&cancel, flags)?;
    let child_events = SignalFd::with_flags(&Signal::SIGCHLD.into(), flags)?;
    let (mut child, terminal) = spawn(launch, files, signals, confinement)?;
    let result = relay(
        &mut child,
        terminal,
        requests,
        &stop,
        &child_events,
        launch.keep_detached,
    );
    if !matches!(result, Ok((Some(_), _))) {
        let _ = killpg(Pid::from_raw(child.id() as i32), Signal::SIGKILL);
        child.wait()?;
    }
    fcntl(io::stdout(), F_SETFL(OFlag::empty()))?;
    let (status, cancelled) = result?;
    let events = match (status, dir) {
        (Some(0), Some(dir)) => outputs(dir, launch.output_limit.unwrap_or(LIMIT))?,
        _ => Vec::new(),
    };
    Ok((status, events, cancelled))
}

pub fn run(confine: bool, user: Option<&str>) -> Result<()> {
    let creds = user.map(crate::confine::resolve_user).transpose()?;
    let mut requests = io::stdin().lock();
    let mut line = String::new();
    requests.by_ref().take(LIMIT as u64).read_line(&mut line)?;
    if !line.ends_with('\n') {
        ensure!(line.len() < LIMIT, "oversized workspace launch");
        std::process::exit(130);
    }
    let launch: Launch = serde_json::from_str(&line)?;
    let files = inputs(&launch, &mut requests)?;
    let confinement = if confine || creds.is_some() {
        Some(crate::confine::Confinement::prepare(&launch.cwd, creds.clone())?)
    } else {
        None
    };
    let signals = Signal::SIGTERM | Signal::SIGHUP | Signal::SIGCHLD;
    signals.thread_block()?;
    if let Some(path) = &launch.output_dir {
        fs::DirBuilder::new().mode(0o700).create(path)?;
        if let Some(c) = &creds
            && c.switch_ids
            && unsafe { libc::geteuid() } == 0
        {
            chown(
                path,
                Some(Uid::from_raw(c.uid)),
                Some(Gid::from_raw(c.gid)),
            )?;
        }
    }
    let result = execute(&launch, &files, &mut requests, signals, confinement);
    if let Some(path) = &launch.output_dir {
        let _ = fs::remove_dir_all(path);
    }
    signals.thread_unblock()?;
    let (Some(status), events, cancelled) = result? else {
        std::process::exit(130);
    };
    for event in events {
        writeln!(io::stdout(), "{event}")?;
    }
    let offsets: Vec<_> = launch
        .handles
        .iter()
        .chain(launch.files.iter())
        .map(|item| lseek(&files[&item.fd], 0, Whence::SeekCur))
        .collect::<nix::Result<_>>()?;
    if !offsets.is_empty() {
        writeln!(io::stdout(), "{}", json!({"offsets": offsets}))?;
    }
    writeln!(io::stdout(), "{}", json!({"exit": status}))?;
    if cancelled {
        std::process::exit(2);
    }
    Ok(())
}
