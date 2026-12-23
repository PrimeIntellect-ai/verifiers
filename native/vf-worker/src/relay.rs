//! Harness-side subprocess relay for `/execution`, replacing `process_proxy.py`
//! and `claude_code/proxy.py` with a single static native binary.

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use nix::errno::Errno;
use nix::fcntl::{FcntlArg::*, OFlag, fcntl};
use nix::poll::{PollFd, PollFlags, PollTimeout, poll};
use nix::pty::Winsize;
use nix::sys::signal::Signal;
use nix::sys::signalfd::{SfdFlags, SignalFd};
use nix::sys::stat::{SFlag, fstat};
use nix::unistd::{Whence, isatty, lseek, pipe2, read, write};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const STDIN_WINDOW: usize = 16 * 1024 * 1024;
const INPUT_FILES_LIMIT: u64 = 64 * 1024 * 1024;
const OUTPUT_FILES_LIMIT: usize = 16 * 1024 * 1024;
const MAX_OUTPUT_FILES: usize = 128;
const EVENT_BUF_LIMIT: usize = 24 * 1024 * 1024;
const STREAM_READY: u64 = 1 << 63;
const STREAM_ERROR: u64 = u64::MAX;
const HANDOFF_IOCTL: libc::Ioctl = 0x4024_5601;

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RelayConfig {
    url: String,
    secret: String,
    root: PathBuf,
    config: PathBuf,
    adapter: Option<String>,
    #[serde(default = "default_true")]
    keep_detached: bool,
}

#[derive(Clone, Serialize)]
struct FileSpec {
    fd: RawFd,
    offset: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    flags: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    group: Option<u32>,
}

#[derive(Default)]
struct LaunchSpec {
    argv: Vec<String>,
    executable: Option<String>,
    cwd: PathBuf,
    terminal_settings: HashMap<String, String>,
    keep_detached: bool,
    output_dir: Option<String>,
    output_limit: Option<usize>,
}

fn random_bytes<const N: usize>() -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    let mut filled = 0;
    while filled < N {
        let rc = unsafe {
            libc::getrandom(
                buf[filled..].as_mut_ptr().cast(),
                N - filled,
                0,
            )
        };
        if rc < 0 {
            let err = Errno::last();
            if err == Errno::EINTR {
                continue;
            }
            return Err(err.into());
        }
        filled += rc as usize;
    }
    Ok(buf)
}

fn random_hex<const N: usize>() -> Result<String> {
    Ok(hex::encode(random_bytes::<N>()?))
}

#[derive(Clone)]
struct Endpoint {
    authority: String,
    host: String,
    port: u16,
    base_path: String,
    secret: String,
}

impl Endpoint {
    fn parse(url: &str, secret: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .context("relay requires an http:// session URL")?;
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        ensure!(!authority.is_empty(), "empty session host");
        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let end = bracketed.find(']').context("invalid IPv6 authority")?;
            let host = &bracketed[..end];
            let port_part = &bracketed[end + 1..];
            let port = if let Some(p) = port_part.strip_prefix(':') {
                p.parse::<u16>()?
            } else {
                80
            };
            (host.to_string(), port)
        } else if let Some((h, p)) = authority.rsplit_once(':') {
            (h.to_string(), p.parse::<u16>()?)
        } else {
            (authority.to_string(), 80)
        };
        Ok(Self {
            authority: authority.to_string(),
            host,
            port,
            base_path: path.trim_end_matches('/').to_string(),
            secret: secret.to_string(),
        })
    }

    fn connect(&self, read_timeout: Option<Duration>) -> io::Result<TcpStream> {
        let mut last_err = None;
        for addr in (self.host.as_str(), self.port).to_socket_addrs()? {
            match TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_read_timeout(read_timeout);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                    return Ok(stream);
                }
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no addresses")))
    }
}

enum BodyKind {
    Empty,
    Fixed(usize),
    Chunked { remaining: usize, done: bool },
    UntilEof,
}

struct HttpResponse {
    status: u16,
    close: bool,
    reader: BufReader<TcpStream>,
    kind: BodyKind,
}

impl HttpResponse {
    fn read_from(mut reader: BufReader<TcpStream>) -> io::Result<Self> {
        let mut status_line = String::new();
        if reader.read_line(&mut status_line)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed before HTTP status",
            ));
        }
        let mut parts = status_line.split_whitespace();
        let proto = parts.next().unwrap_or("");
        let status: u16 = parts
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP status"))?
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad HTTP status"))?;

        let mut close = proto == "HTTP/1.0";
        let mut content_length = None;
        let mut chunked = false;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "incomplete HTTP headers",
                ));
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((name, value)) = trimmed.split_once(':') {
                let value = value.trim();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = Some(value.parse::<usize>().map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "bad content-length")
                    })?);
                } else if name.eq_ignore_ascii_case("transfer-encoding")
                    && value.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                } else if name.eq_ignore_ascii_case("connection") {
                    let lower = value.to_ascii_lowercase();
                    if lower.contains("close") {
                        close = true;
                    } else if lower.contains("keep-alive") {
                        close = false;
                    }
                }
            }
        }
        let kind = if matches!(status, 100..=199 | 204 | 304) {
            BodyKind::Empty
        } else if chunked {
            BodyKind::Chunked {
                remaining: 0,
                done: false,
            }
        } else if let Some(len) = content_length {
            if len == 0 {
                BodyKind::Empty
            } else {
                BodyKind::Fixed(len)
            }
        } else {
            close = true;
            BodyKind::UntilEof
        };
        Ok(Self {
            status,
            close,
            reader,
            kind,
        })
    }

    fn into_connection(self) -> Option<BufReader<TcpStream>> {
        if self.close { None } else { Some(self.reader) }
    }
}

impl Read for HttpResponse {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        match &mut self.kind {
            BodyKind::Empty => Ok(0),
            BodyKind::Fixed(remaining) => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let max = buf.len().min(*remaining);
                let n = self.reader.read(&mut buf[..max])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated HTTP body",
                    ));
                }
                *remaining -= n;
                Ok(n)
            }
            BodyKind::Chunked { remaining, done } => {
                if *done {
                    return Ok(0);
                }
                while *remaining == 0 {
                    let mut header = String::new();
                    if self.reader.read_line(&mut header)? == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated chunk header",
                        ));
                    }
                    let size_str = header
                        .trim_end_matches(['\r', '\n'])
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim();
                    let size = usize::from_str_radix(size_str, 16).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size")
                    })?;
                    if size == 0 {
                        loop {
                            let mut trailer = String::new();
                            if self.reader.read_line(&mut trailer)? == 0
                                || trailer.trim_end_matches(['\r', '\n']).is_empty()
                            {
                                break;
                            }
                        }
                        *done = true;
                        return Ok(0);
                    }
                    *remaining = size;
                }
                let max = buf.len().min(*remaining);
                let n = self.reader.read(&mut buf[..max])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated chunk payload",
                    ));
                }
                *remaining -= n;
                if *remaining == 0 {
                    let mut crlf = [0u8; 2];
                    self.reader.read_exact(&mut crlf)?;
                }
                Ok(n)
            }
            BodyKind::UntilEof => self.reader.read(buf),
        }
    }
}

struct RpcClient {
    endpoint: Endpoint,
    conn: Mutex<Option<BufReader<TcpStream>>>,
    write_lock: Mutex<u64>,
}

impl RpcClient {
    fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
            conn: Mutex::new(None),
            write_lock: Mutex::new(0),
        }
    }

    fn post_once(
        &self,
        body: &[u8],
        read_timeout: Option<Duration>,
    ) -> io::Result<(u16, Vec<u8>)> {
        let path = format!("{}/execution", self.endpoint.base_path);
        let req_head = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {}\r\n\
             Authorization: Bearer {}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: keep-alive\r\n\r\n",
            self.endpoint.authority,
            self.endpoint.secret,
            body.len()
        );
        let mut guard = self.conn.lock().unwrap();
        for fresh in [false, true] {
            let mut reader = match guard.take() {
                Some(existing) if !fresh => {
                    let _ = existing.get_ref().set_read_timeout(read_timeout);
                    existing
                }
                _ => BufReader::new(self.endpoint.connect(read_timeout)?),
            };
            let send_res = reader
                .get_mut()
                .write_all(req_head.as_bytes())
                .and_then(|()| reader.get_mut().write_all(body))
                .and_then(|()| reader.get_mut().flush());
            if let Err(err) = send_res {
                if !fresh {
                    continue;
                }
                return Err(err);
            }
            match HttpResponse::read_from(reader) {
                Ok(mut resp) => {
                    let status = resp.status;
                    let mut payload = Vec::new();
                    resp.read_to_end(&mut payload)?;
                    *guard = resp.into_connection();
                    return Ok((status, payload));
                }
                Err(err) if !fresh => {
                    let _ = err;
                    continue;
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!()
    }

    fn rpc(&self, body: &Value, read_timeout: Option<Duration>) -> Result<Value> {
        let encoded = serde_json::to_vec(body)?;
        for attempt in 0..4u64 {
            match self.post_once(&encoded, read_timeout) {
                Ok((status, payload)) if (200..300).contains(&status) => {
                    return Ok(if payload.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_slice(&payload)?
                    });
                }
                Ok((status @ (502..=504), _)) if attempt < 3 => {
                    let _ = status;
                }
                Ok((status, _)) => bail!("execution HTTP {status}"),
                Err(err) if attempt < 3 => {
                    let _ = err;
                }
                Err(err) => return Err(err.into()),
            }
            thread::sleep(Duration::from_millis(200 * (attempt + 1)));
        }
        unreachable!()
    }

    fn write_input(&self, process_id: &str, data: &[u8]) -> Result<()> {
        let mut seq = self.write_lock.lock().unwrap();
        let next = *seq + 1;
        let payload = STANDARD.encode(data);
        self.rpc(
            &json!({
                "operation": "write",
                "process_id": process_id,
                "seq": next,
                "data": payload,
            }),
            Some(Duration::from_secs(60)),
        )?;
        *seq = next;
        Ok(())
    }
}

fn stream_chunks(
    endpoint: &Endpoint,
    process_id: &str,
    stream_name: &str,
    mut on_ready: Option<&mut dyn FnMut()>,
    mut on_chunk: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut after_seq = 0u64;
    let mut retries = 0u32;
    loop {
        let opened = Instant::now();
        let mut ready = false;
        let step = (|| -> std::result::Result<bool, StreamFault> {
            let tcp = endpoint.connect(None).map_err(StreamFault::Transport)?;
            let path = format!(
                "{}/execution/stream?process_id={process_id}&stream={stream_name}&after_seq={after_seq}",
                endpoint.base_path
            );
            let req = format!(
                "GET {path} HTTP/1.1\r\n\
                 Host: {}\r\n\
                 Authorization: Bearer {}\r\n\
                 Connection: close\r\n\r\n",
                endpoint.authority, endpoint.secret
            );
            let mut reader = BufReader::new(tcp);
            reader
                .get_mut()
                .write_all(req.as_bytes())
                .and_then(|()| reader.get_mut().flush())
                .map_err(StreamFault::Transport)?;
            let mut resp = HttpResponse::read_from(reader).map_err(StreamFault::Transport)?;
            if matches!(resp.status, 502..=504) {
                return Err(StreamFault::Transport(io::Error::other(format!(
                    "stream HTTP {}",
                    resp.status
                ))));
            }
            if !(200..300).contains(&resp.status) {
                return Err(StreamFault::Fatal(anyhow!(
                    "execution stream HTTP {}",
                    resp.status
                )));
            }
            let mut header = [0u8; 12];
            loop {
                resp.read_exact(&mut header).map_err(StreamFault::Transport)?;
                let seq = u64::from_be_bytes(header[..8].try_into().unwrap());
                let size = u32::from_be_bytes(header[8..].try_into().unwrap()) as usize;
                let mut data = vec![0u8; size];
                if size > 0 {
                    resp.read_exact(&mut data).map_err(StreamFault::Transport)?;
                }
                if seq == 0 {
                    return Ok(true);
                }
                if seq == STREAM_ERROR {
                    return Err(StreamFault::Fatal(anyhow!(
                        "{}",
                        String::from_utf8_lossy(&data)
                    )));
                }
                if seq == STREAM_READY {
                    ready = true;
                    if let Some(cb) = on_ready.as_deref_mut() {
                        cb();
                    }
                    on_ready = None;
                    continue;
                }
                after_seq = seq;
                retries = 0;
                on_chunk(&data).map_err(StreamFault::Fatal)?;
            }
        })();
        match step {
            Ok(true) => return Ok(()),
            Ok(false) => unreachable!(),
            Err(StreamFault::Fatal(err)) => return Err(err),
            Err(StreamFault::Transport(err)) => {
                if ready && opened.elapsed() >= Duration::from_secs(2) {
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
                retries += 1;
                if retries > 60 {
                    return Err(err.into());
                }
                thread::sleep(Duration::from_millis((200 * retries as u64).min(2000)));
            }
        }
    }
}

enum StreamFault {
    Transport(io::Error),
    Fatal(anyhow::Error),
}

fn escape_mountpoint(root: &Path) -> Vec<u8> {
    let mut out = Vec::new();
    for &b in root.as_os_str().as_bytes() {
        match b {
            b' ' | b'\t' | b'\n' | b'\\' => {
                out.extend_from_slice(format!("\\{b:03o}").as_bytes());
            }
            _ => out.push(b),
        }
    }
    out
}

fn fuse_device(root: &Path) -> Result<Option<u64>> {
    let wanted = escape_mountpoint(root);
    let info = fs::read("/proc/self/mountinfo")?;
    for line in info.split(|&b| b == b'\n') {
        if !line.windows(7).any(|w| w == b" - fuse") {
            continue;
        }
        let fields: Vec<&[u8]> = line
            .split(|&b| b.is_ascii_whitespace())
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() > 4 && fields[4] == wanted.as_slice() {
            let dev_str = std::str::from_utf8(fields[2])?;
            let (maj, min) = dev_str
                .split_once(':')
                .context("invalid mountinfo device")?;
            let dev = libc::makedev(maj.parse()?, min.parse()?);
            return Ok(Some(dev as u64));
        }
    }
    Ok(None)
}

fn parse_proc_fd_arg(arg: &str) -> Option<RawFd> {
    let digits = arg
        .strip_prefix("/proc/self/fd/")
        .or_else(|| arg.strip_prefix("/dev/fd/"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let fd: RawFd = digits.parse().ok()?;
    (fd >= 3).then_some(fd)
}

fn workspace_file(fd: RawFd, root: &Path) -> Result<FileSpec> {
    let link = fs::read_link(format!("/proc/self/fd/{fd}"))?;
    let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
    let st = fstat(borrowed)?;
    let flags = fcntl(borrowed, F_GETFL)?;
    let access = flags & libc::O_ACCMODE;
    let is_reg = SFlag::from_bits_truncate(st.st_mode).contains(SFlag::S_IFREG);
    if !link.starts_with(root)
        || !is_reg
        || (flags & libc::O_PATH) != 0
        || (access != libc::O_RDONLY && !(fd == 0 && access == libc::O_RDWR))
    {
        bail!("expected a read-only workspace file");
    }
    let offset = lseek(borrowed, 0, Whence::SeekCur)?;
    Ok(FileSpec {
        fd,
        offset,
        size: Some(st.st_size as u64),
        flags: None,
        group: None,
    })
}

fn same_open_file(fd1: RawFd, fd2: RawFd, offset: i64) -> Result<bool> {
    if fd1 == fd2 {
        return Ok(true);
    }
    let b1 = unsafe { BorrowedFd::borrow_raw(fd1) };
    let b2 = unsafe { BorrowedFd::borrow_raw(fd2) };
    let (st1, st2) = (fstat(b1)?, fstat(b2)?);
    if st1.st_dev != st2.st_dev || st1.st_ino != st2.st_ino {
        return Ok(false);
    }
    let pid = std::process::id();
    let rc = unsafe { libc::syscall(libc::SYS_kcmp, pid, pid, 0, fd1, fd2) };
    if rc >= 0 {
        return Ok(rc == 0);
    }
    // Fallback when seccomp blocks kcmp: probe cursor sharing on regular files.
    let probe = offset.checked_add(1).unwrap_or(0);
    lseek(b1, probe, Whence::SeekSet)?;
    let shared = lseek(b2, 0, Whence::SeekCur)? == probe;
    lseek(b1, offset, Whence::SeekSet)?;
    Ok(shared)
}

struct WorkspaceInputs {
    files: Vec<FileSpec>,
    handles: Vec<FileSpec>,
    token: Option<String>,
}

fn collect_workspace_files(
    root: &Path,
    argv: &[String],
    stdin_file: bool,
    inheritable_fds: &[RawFd],
) -> Result<WorkspaceInputs> {
    let mut referenced: BTreeSet<RawFd> =
        argv.iter().filter_map(|a| parse_proc_fd_arg(a)).collect();
    let Some(device) = fuse_device(root)? else {
        if stdin_file
            && fs::read_link("/proc/self/fd/0")
                .is_ok_and(|target| target.starts_with(root))
        {
            referenced.insert(0);
        }
        let mut seen = BTreeSet::new();
        let mut files: Vec<FileSpec> = Vec::new();
        let mut groups: Vec<(RawFd, i64, u32)> = Vec::new();
        let mut total_bytes: u64 = 0;

        let mut push_spec = |mut spec: FileSpec, required: bool| -> Result<()> {
            for &(rep_fd, rep_off, grp) in &groups {
                if rep_off == spec.offset && same_open_file(rep_fd, spec.fd, spec.offset)? {
                    spec.size = None;
                    spec.group = Some(grp);
                    files.push(spec);
                    return Ok(());
                }
            }
            let size = spec.size.unwrap_or(0);
            if total_bytes.saturating_add(size) > INPUT_FILES_LIMIT {
                if required {
                    bail!("workspace input files exceeded limit");
                }
                return Ok(());
            }
            total_bytes += size;
            let grp = groups.len() as u32;
            spec.group = Some(grp);
            groups.push((spec.fd, spec.offset, grp));
            files.push(spec);
            Ok(())
        };

        for fd in referenced {
            push_spec(workspace_file(fd, root)?, true)?;
            seen.insert(fd);
        }
        for &fd in inheritable_fds {
            if fd >= 3 && !seen.contains(&fd)
                && let Ok(spec) = workspace_file(fd, root)
            {
                push_spec(spec, false)?;
            }
        }
        return Ok(WorkspaceInputs {
            files,
            handles: Vec::new(),
            token: None,
        });
    };

    let mut handles = Vec::new();
    for &fd in inheritable_fds {
        if fd == 0 && !stdin_file {
            continue;
        }
        let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
        let Ok(st) = fstat(borrowed) else {
            continue;
        };
        if st.st_dev as u64 != device
            || !SFlag::from_bits_truncate(st.st_mode).contains(SFlag::S_IFREG)
        {
            continue;
        }
        let flags = fcntl(borrowed, F_GETFL)?;
        ensure!(
            (flags & libc::O_PATH) == 0,
            "cannot pass a path-only descriptor"
        );
        let offset = lseek(borrowed, 0, Whence::SeekCur)?;
        handles.push(FileSpec {
            fd,
            offset,
            size: None,
            flags: Some(flags),
            group: None,
        });
        referenced.remove(&fd);
    }
    ensure!(referenced.is_empty(), "expected an inherited workspace descriptor");
    let token = if handles.is_empty() {
        None
    } else {
        Some(random_hex::<32>()?)
    };
    Ok(WorkspaceInputs {
        files: Vec::new(),
        handles,
        token,
    })
}

fn handoff_descriptors(handles: &[FileSpec], token: &str) -> Result<()> {
    let mut payload = [0u8; 36];
    hex::decode_to_slice(token, &mut payload[..32])?;
    for item in handles {
        payload[32..].copy_from_slice(&item.fd.to_be_bytes());
        let rc = unsafe { libc::ioctl(item.fd, HANDOFF_IOCTL, payload.as_ptr()) };
        if rc < 0 {
            return Err(Errno::last().into());
        }
    }
    Ok(())
}

fn inheritable_fds_at_start() -> Result<Vec<RawFd>> {
    let entries: Vec<_> = fs::read_dir("/proc/self/fd")?.collect();
    let mut fds = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Ok(fd) = name.parse::<RawFd>() else {
            continue;
        };
        let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
        if let Ok(fd_flags) = fcntl(borrowed, F_GETFD)
            && (fd_flags & libc::FD_CLOEXEC) == 0
        {
            fds.push(fd);
        }
    }
    fds.sort_unstable();
    Ok(fds)
}

fn get_winsize(fd: RawFd) -> Result<[u16; 2]> {
    let mut ws = Winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    let rc = unsafe { libc::ioctl(fd, libc::TIOCGWINSZ as _, &mut ws) };
    if rc < 0 {
        return Err(Errno::last().into());
    }
    Ok([ws.ws_row, ws.ws_col])
}

struct TermGuard {
    fd: RawFd,
    original: libc::termios,
}

impl TermGuard {
    fn enter(fd: RawFd, raw_input: bool) -> Result<Self> {
        let mut original: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut original) } < 0 {
            return Err(Errno::last().into());
        }
        let mut updated = original;
        if raw_input {
            unsafe { libc::cfmakeraw(&mut updated) };
            updated.c_cc[libc::VMIN] = 1;
            updated.c_cc[libc::VTIME] = 0;
        } else {
            updated.c_oflag &= !libc::OPOST;
        }
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &updated) } < 0 {
            return Err(Errno::last().into());
        }
        Ok(Self { fd, original })
    }

    fn restore(&self) {
        unsafe {
            let _ = libc::tcsetattr(self.fd, libc::TCSANOW, &self.original);
        }
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

fn write_all_fd(fd: RawFd, mut buf: &[u8]) -> io::Result<()> {
    let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
    while !buf.is_empty() {
        match write(borrowed, buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "zero write to output descriptor",
                ));
            }
            Ok(n) => buf = &buf[n..],
            Err(Errno::EINTR) => continue,
            Err(Errno::EAGAIN) => {
                let mut pfd = [PollFd::new(borrowed, PollFlags::POLLOUT)];
                let _ = poll(&mut pfd, PollTimeout::from(100u16));
            }
            Err(err) => return Err(io::Error::from_raw_os_error(err as i32)),
        }
    }
    Ok(())
}

fn pread_exact(fd: RawFd, buf: &mut [u8], mut offset: i64) -> Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        let rc = unsafe {
            libc::pread(
                fd,
                buf[total..].as_mut_ptr().cast(),
                buf.len() - total,
                offset,
            )
        };
        if rc < 0 {
            let err = Errno::last();
            if err == Errno::EINTR {
                continue;
            }
            return Err(err.into());
        }
        if rc == 0 {
            break;
        }
        total += rc as usize;
        offset += rc as i64;
    }
    Ok(total)
}

fn read_output_dir(dir_fd: OwnedFd) -> Result<HashMap<PathBuf, Vec<u8>>> {
    let mut remaining = OUTPUT_FILES_LIMIT;
    let mut outputs = HashMap::new();
    let proc_dir = format!("/proc/self/fd/{}", dir_fd.as_raw_fd());
    for (index, entry) in fs::read_dir(proc_dir)?.enumerate() {
        ensure!(index < MAX_OUTPUT_FILES, "too many workspace output files");
        let entry = entry?;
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
        outputs.insert(PathBuf::from(entry.file_name()), data);
    }
    Ok(outputs)
}

fn run_process(
    endpoint: &Endpoint,
    root: &Path,
    mut spec: LaunchSpec,
    stdin_enabled: bool,
    inheritable_fds: &[RawFd],
) -> Result<(i32, HashMap<PathBuf, Vec<u8>>)> {
    let stdin_file = stdin_enabled && {
        let fd0 = unsafe { BorrowedFd::borrow_raw(0) };
        fstat(fd0).is_ok_and(|st| SFlag::from_bits_truncate(st.st_mode).contains(SFlag::S_IFREG))
    };
    let ws = collect_workspace_files(root, &spec.argv, stdin_file, inheritable_fds)?;
    let total_input_bytes: u64 = ws.files.iter().filter_map(|f| f.size).sum();
    ensure!(
        total_input_bytes <= INPUT_FILES_LIMIT,
        "workspace input files exceeded limit"
    );
    let cursors: Vec<FileSpec> = if !ws.handles.is_empty() {
        ws.handles.clone()
    } else {
        ws.files.clone()
    };

    let fd0_tty = stdin_enabled && isatty(unsafe { BorrowedFd::borrow_raw(0) }).unwrap_or(false);
    let fd1_tty = isatty(unsafe { BorrowedFd::borrow_raw(1) }).unwrap_or(false);
    let fd2_tty = isatty(unsafe { BorrowedFd::borrow_raw(2) }).unwrap_or(false);
    let pty_fds = [fd0_tty, fd1_tty, fd2_tty];
    let terminal: Option<RawFd> = pty_fds
        .iter()
        .position(|&b| b)
        .map(|idx| idx as RawFd);

    let mut pty_size = None;
    let mut echo_file: Option<File> = None;
    let term_guard = if let Some(term_fd) = terminal {
        pty_size = Some(get_winsize(term_fd)?);
        let guard = TermGuard::enter(term_fd, term_fd == 0)?;
        if term_fd == 0 && !pty_fds[1] && !pty_fds[2] {
            echo_file = Some(
                OpenOptions::new()
                    .write(true)
                    .custom_flags(libc::O_NOCTTY)
                    .open("/proc/self/fd/0")?,
            );
        }
        Some(guard)
    } else {
        None
    };

    let mut signals = Signal::SIGTERM | Signal::SIGHUP;
    if terminal.is_some() {
        signals.add(Signal::SIGWINCH);
    }
    signals.thread_block()?;
    let sigfd = SignalFd::with_flags(&signals, SfdFlags::SFD_CLOEXEC | SfdFlags::SFD_NONBLOCK)?;
    let (wake_rx, wake_tx) = pipe2(OFlag::O_CLOEXEC | OFlag::O_NONBLOCK)?;

    let process_id = random_hex::<16>()?;
    let rpc = Arc::new(RpcClient::new(endpoint.clone()));
    let release_guard = ReleaseOnDrop::new(Arc::clone(&rpc), process_id.clone());
    rpc.rpc(
        &json!({
            "operation": "open",
            "process_id": process_id,
        }),
        Some(Duration::from_secs(60)),
    )?;

    let transferred_stdin = cursors.iter().any(|f| f.fd == 0);
    let stream_stdin = stdin_enabled && !transferred_stdin;
    let null_stdin = !(stream_stdin || transferred_stdin);

    let mut launch_obj = Map::new();
    launch_obj.insert("argv".into(), json!(spec.argv));
    if let Some(exe) = spec.executable.take() {
        launch_obj.insert("executable".into(), json!(exe));
    }
    launch_obj.insert(
        "cwd".into(),
        json!(spec.cwd.to_str().context("non-UTF-8 cwd")?),
    );
    launch_obj.insert("terminal_settings".into(), json!(spec.terminal_settings));
    launch_obj.insert("null_stdin".into(), json!(null_stdin));
    launch_obj.insert("keep_detached".into(), json!(spec.keep_detached));
    if let Some(size) = pty_size {
        launch_obj.insert("pty".into(), json!(size));
        launch_obj.insert("pty_fds".into(), json!(pty_fds));
    }
    if !ws.files.is_empty() {
        launch_obj.insert("files".into(), json!(ws.files));
    }
    if !ws.handles.is_empty() {
        launch_obj.insert("handles".into(), json!(ws.handles));
    }
    if let Some(tok) = &ws.token {
        launch_obj.insert("token".into(), json!(tok));
    }
    if let Some(out_dir) = spec.output_dir.take() {
        launch_obj.insert("output_dir".into(), json!(out_dir));
    }
    if let Some(out_limit) = spec.output_limit.take() {
        launch_obj.insert("output_limit".into(), json!(out_limit));
    }
    let mut first_write = serde_json::to_vec(&Value::Object(launch_obj))?;
    first_write.push(b'\n');

    let drained_flag = Arc::new(AtomicBool::new(false));
    let streams_left = Arc::new(AtomicUsize::new(2));
    let stream_failed = Arc::new(AtomicBool::new(false));
    let (stderr_ready_tx, stderr_ready_rx) = std::sync::mpsc::sync_channel::<()>(1);

    let files_out: Mutex<HashMap<PathBuf, Vec<u8>>> = Mutex::new(HashMap::new());
    let exit_status: Mutex<Option<i32>> = Mutex::new(None);
    let token_slot: Mutex<Option<String>> = Mutex::new(ws.token.clone());

    let run_res = thread::scope(|scope| -> Result<()> {
        // Release the remote worker before `thread::scope` joins reader threads
        // on early `?` returns or broken local output pipes.
        let _scope_release = ScopeRelease(&release_guard);
        let stderr_ep = endpoint.clone();
        let stderr_pid = process_id.clone();
        let stderr_left = Arc::clone(&streams_left);
        let stderr_fail = Arc::clone(&stream_failed);
        let stderr_wake = wake_tx.try_clone()?;
        let stderr_handle = scope.spawn(move || -> Result<()> {
            let mut ready_cb = || {
                let _ = stderr_ready_tx.try_send(());
            };
            let res = stream_chunks(
                &stderr_ep,
                &stderr_pid,
                "stderr",
                Some(&mut ready_cb),
                |chunk| Ok(write_all_fd(2, chunk)?),
            );
            if res.is_err() {
                stderr_fail.store(true, Ordering::Release);
                let _ = write(&stderr_wake, b"e");
            } else if stderr_left.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _ = write(&stderr_wake, b"x");
            }
            res
        });

        // Wait for stderr lifetime registration before launching workspace work,
        // while still honoring SIGTERM/SIGHUP if cancelled during connection setup.
        loop {
            match stderr_ready_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(()) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return match stderr_handle.join() {
                        Ok(Err(err)) => Err(err),
                        _ => bail!("stderr stream closed before ready"),
                    };
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(sig) = sigfd.read_signal()?
                        && matches!(
                            Signal::try_from(sig.ssi_signo as i32),
                            Ok(Signal::SIGTERM | Signal::SIGHUP)
                        )
                    {
                        if let Some(g) = &term_guard {
                            g.restore();
                        }
                        release_guard.release_now();
                        let code = 128 + sig.ssi_signo as i32;
                        std::process::exit(code);
                    }
                }
            }
        }

        let stdout_ep = endpoint.clone();
        let stdout_pid = process_id.clone();
        let stdout_left = Arc::clone(&streams_left);
        let stdout_fail = Arc::clone(&stream_failed);
        let stdout_drained = Arc::clone(&drained_flag);
        let stdout_wake = wake_tx.try_clone()?;
        let handles_ref = &ws.handles;
        let cursors_ref = &cursors;
        let files_ref = &files_out;
        let status_ref = &exit_status;
        let token_ref = &token_slot;
        let echo_fd = echo_file.as_ref().map(|f| f.as_raw_fd());

        let stdout_handle = scope.spawn(move || -> Result<()> {
            let mut buf: Vec<u8> = Vec::new();
            let mut remaining_files = OUTPUT_FILES_LIMIT;
            let res = stream_chunks(&stdout_ep, &stdout_pid, "stdout", None, |chunk| {
                buf.extend_from_slice(chunk);
                while let Some(end) = buf.iter().position(|&b| b == b'\n') {
                    let event: Value = serde_json::from_slice(&buf[..end])?;
                    buf.drain(..=end);
                    if event.get("handoff").is_some() {
                        if let Some(tok) = token_ref.lock().unwrap().take() {
                            handoff_descriptors(handles_ref, &tok)?;
                        }
                    } else if event.get("drained").is_some() {
                        stdout_drained.store(true, Ordering::Release);
                        let _ = write(&stdout_wake, b"d");
                    } else if let Some(arr) = event.get("offsets").and_then(Value::as_array) {
                        ensure!(arr.len() == cursors_ref.len(), "cursor offset count mismatch");
                        for (item, val) in cursors_ref.iter().zip(arr) {
                            let new_off = val.as_i64().context("invalid file offset")?;
                            let borrowed = unsafe { BorrowedFd::borrow_raw(item.fd) };
                            if lseek(borrowed, 0, Whence::SeekCur)? == item.offset {
                                lseek(borrowed, new_off, Whence::SeekSet)?;
                            }
                        }
                    } else if let Some(exit) = event.get("exit").and_then(Value::as_i64) {
                        *status_ref.lock().unwrap() = Some(exit as i32);
                    } else if let Some(err_msg) = event.get("error").and_then(Value::as_str) {
                        let mut line = err_msg.as_bytes().to_vec();
                        line.push(b'\n');
                        write_all_fd(2, &line)?;
                        *status_ref.lock().unwrap() = Some(127);
                    } else if let Some(path_str) = event.get("path").and_then(Value::as_str) {
                        let b64 = event
                            .get("data")
                            .and_then(Value::as_str)
                            .context("missing output file data")?;
                        let decoded = STANDARD.decode(b64)?;
                        let mut map = files_ref.lock().unwrap();
                        ensure!(
                            decoded.len() <= remaining_files && map.len() < MAX_OUTPUT_FILES,
                            "workspace output files exceeded limit"
                        );
                        remaining_files -= decoded.len();
                        map.insert(crate::fs::path(path_str)?, decoded);
                    } else if let Some(tty_b64) = event.get("tty").and_then(Value::as_str) {
                        if let Some(fd) = echo_fd {
                            let decoded = STANDARD.decode(tty_b64)?;
                            write_all_fd(fd, &decoded)?;
                        }
                    } else if let Some(out_b64) = event.get("stdout").and_then(Value::as_str) {
                        let decoded = STANDARD.decode(out_b64)?;
                        write_all_fd(1, &decoded)?;
                    } else if let Some(err_b64) = event.get("stderr").and_then(Value::as_str) {
                        let decoded = STANDARD.decode(err_b64)?;
                        write_all_fd(2, &decoded)?;
                    }
                }
                ensure!(buf.len() <= EVENT_BUF_LIMIT, "oversized workspace event");
                Ok(())
            });
            if res.is_ok() && !buf.is_empty() {
                stdout_fail.store(true, Ordering::Release);
                let _ = write(&stdout_wake, b"e");
                bail!("incomplete workspace event");
            }
            if res.is_err() {
                stdout_fail.store(true, Ordering::Release);
                let _ = write(&stdout_wake, b"e");
            } else if stdout_left.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _ = write(&stdout_wake, b"x");
            }
            res
        });

        // Send Launch JSON + any non-FUSE workspace file snapshots.
        for item in &ws.files {
            let Some(size) = item.size else {
                continue;
            };
            let mut offset = 0u64;
            while offset < size {
                let want = ((size - offset) as usize).min(256 * 1024);
                let mut chunk = vec![0u8; want];
                let got = pread_exact(item.fd, &mut chunk, offset as i64)?;
                ensure!(got > 0, "workspace file truncated during transfer");
                chunk.truncate(got);
                if !first_write.is_empty() {
                    let mut combined = std::mem::take(&mut first_write);
                    combined.extend_from_slice(&chunk);
                    rpc.write_input(&process_id, &combined)?;
                } else {
                    rpc.write_input(&process_id, &chunk)?;
                }
                offset += got as u64;
            }
        }
        if !first_write.is_empty() {
            rpc.write_input(&process_id, &first_write)?;
        }

        // Main event loop: service SIGTERM/SIGHUP/SIGWINCH, stdin windowing, and stream completion.
        let mut stdin_open = stream_stdin;
        let mut window_remaining = STDIN_WINDOW;
        let mut waiting_drain = false;
        let mut in_buf = vec![0u8; 65536];
        let mut wake_buf = [0u8; 64];

        loop {
            if drained_flag.swap(false, Ordering::AcqRel) && waiting_drain {
                waiting_drain = false;
                window_remaining = STDIN_WINDOW;
            }
            if stream_failed.load(Ordering::Acquire)
                || streams_left.load(Ordering::Acquire) == 0
            {
                break;
            }

            let mut fds = Vec::with_capacity(3);
            fds.push(PollFd::new(sigfd.as_fd(), PollFlags::POLLIN));
            fds.push(PollFd::new(wake_rx.as_fd(), PollFlags::POLLIN));
            if stdin_open && !waiting_drain {
                let fd0 = unsafe { BorrowedFd::borrow_raw(0) };
                fds.push(PollFd::new(fd0, PollFlags::POLLIN));
            }

            match poll(&mut fds, PollTimeout::NONE) {
                Ok(_) => (),
                Err(Errno::EINTR) => continue,
                Err(err) => return Err(err.into()),
            }

            if fds[0].any() == Some(true) {
                while let Some(sig) = sigfd.read_signal()? {
                    match Signal::try_from(sig.ssi_signo as i32) {
                        Ok(Signal::SIGTERM | Signal::SIGHUP) => {
                            if let Some(g) = &term_guard {
                                g.restore();
                            }
                            release_guard.release_now();
                            std::process::exit(128 + sig.ssi_signo as i32);
                        }
                        Ok(Signal::SIGWINCH) => {
                            if let Some(term_fd) = terminal
                                && let Ok(size) = get_winsize(term_fd)
                            {
                                let mut msg =
                                    serde_json::to_vec(&json!({"resize": size}))?;
                                msg.push(b'\n');
                                rpc.write_input(&process_id, &msg)?;
                            }
                        }
                        _ => (),
                    }
                }
            }

            if fds[1].any() == Some(true) {
                while read(&wake_rx, &mut wake_buf).is_ok_and(|n| n > 0) {}
                continue;
            }

            if fds.len() == 3 && fds[2].any() == Some(true) {
                let max = in_buf.len().min(window_remaining);
                let fd0 = unsafe { BorrowedFd::borrow_raw(0) };
                let n = match read(fd0, &mut in_buf[..max]) {
                    Ok(n) => n,
                    Err(Errno::EINTR) => continue,
                    Err(Errno::EIO) if fd0_tty => 0,
                    Err(err) => return Err(err.into()),
                };
                if n == 0 {
                    rpc.write_input(&process_id, b"{\"eof\":true}\n")?;
                    stdin_open = false;
                } else {
                    let mut frame = Vec::with_capacity(n * 4 / 3 + 20);
                    frame.extend_from_slice(b"{\"stdin\":\"");
                    frame.extend_from_slice(STANDARD.encode(&in_buf[..n]).as_bytes());
                    frame.extend_from_slice(b"\"}\n");
                    rpc.write_input(&process_id, &frame)?;
                    window_remaining -= n;
                    if window_remaining == 0 {
                        rpc.write_input(&process_id, b"{\"drain\":true}\n")?;
                        waiting_drain = true;
                    }
                }
            }
        }

        if stream_failed.load(Ordering::Acquire) {
            release_guard.release_now();
        }
        let out_res = stdout_handle
            .join()
            .map_err(|_| anyhow!("stdout worker panicked"))?;
        let err_res = stderr_handle
            .join()
            .map_err(|_| anyhow!("stderr worker panicked"))?;
        out_res?;
        err_res?;
        Ok(())
    });

    drop(term_guard);
    release_guard.release_now();
    signals.thread_unblock()?;
    run_res?;

    let status = exit_status
        .into_inner()
        .unwrap()
        .context("workspace exited without reporting status")?;
    Ok((status, files_out.into_inner().unwrap()))
}

struct ReleaseOnDrop {
    rpc: Arc<RpcClient>,
    process_id: String,
    released: AtomicBool,
}

impl ReleaseOnDrop {
    fn new(rpc: Arc<RpcClient>, process_id: String) -> Self {
        Self {
            rpc,
            process_id,
            released: AtomicBool::new(false),
        }
    }

    fn release_now(&self) {
        if self.released.load(Ordering::Acquire) {
            return;
        }
        if self
            .rpc
            .rpc(
                &json!({
                    "operation": "release",
                    "process_id": self.process_id,
                }),
                Some(Duration::from_secs(5)),
            )
            .is_ok()
        {
            self.released.store(true, Ordering::Release);
        }
    }
}

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.release_now();
    }
}

struct ScopeRelease<'a>(&'a ReleaseOnDrop);

impl Drop for ScopeRelease<'_> {
    fn drop(&mut self) {
        self.0.release_now();
    }
}

fn publish_exclusive(path: &Path, data: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(data)?;
    Ok(())
}

fn match_claude_cwd_suffix(script: &str) -> Option<(usize, &str)> {
    const MARKER: &str = " && pwd -P >| ";
    let idx = script.rfind(MARKER)?;
    let target_start = idx + MARKER.len();
    let target = &script[target_start..];
    if !target.starts_with('/') || target.bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    let slash = target.rfind('/')?;
    if slash == 0 {
        return None;
    }
    let name = &target[slash + 1..];
    let hex_part = name.strip_prefix("claude-")?.strip_suffix("-cwd")?;
    if hex_part.is_empty()
        || !hex_part
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    Some((target_start, target))
}

fn claude_shell(
    endpoint: &Endpoint,
    cfg: &RelayConfig,
    script: &str,
    inheritable_fds: &[RawFd],
) -> Result<i32> {
    let matched = match_claude_cwd_suffix(script);
    let mut output_dir = None;
    let rewritten = if let Some((target_start, _)) = matched {
        let scratch = format!("/tmp/vf-{}", random_hex::<16>()?);
        let s = format!("{}{scratch}/cwd", &script[..target_start]);
        output_dir = Some(scratch);
        s
    } else {
        script.to_string()
    };
    let (status, files) = run_process(
        endpoint,
        &cfg.root,
        LaunchSpec {
            argv: vec!["/bin/bash".into(), "-c".into(), rewritten],
            cwd: std::env::current_dir()?,
            keep_detached: cfg.keep_detached,
            output_dir,
            output_limit: Some(4096),
            ..LaunchSpec::default()
        },
        false,
        inheritable_fds,
    )?;
    if let Some((_, target_path)) = matched
        && status == 0
        && let Some(raw) = files.get(Path::new("cwd"))
    {
        ensure!(
            raw.len() <= 4096 && !raw.contains(&0),
            "invalid shell directory report"
        );
        let trimmed = raw.strip_suffix(b"\n").unwrap_or(raw);
        let candidate = Path::new(OsStr::from_bytes(trimmed));
        let valid = candidate.starts_with(&cfg.root)
            && !candidate
                .components()
                .any(|c| matches!(c, Component::ParentDir));
        let chosen = if valid { candidate } else { cfg.root.as_path() };
        let mut out = chosen.as_os_str().as_bytes().to_vec();
        out.push(b'\n');
        publish_exclusive(Path::new(target_path), &out)?;
    }
    Ok(status)
}

fn is_page_jpeg(path: &Path) -> bool {
    let Some(s) = path.to_str() else { return false };
    let Some(digits) = s.strip_prefix("page-").and_then(|s| s.strip_suffix(".jpg")) else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn claude_render(
    endpoint: &Endpoint,
    cfg: &RelayConfig,
    args: &[String],
    inheritable_fds: &[RawFd],
) -> Result<i32> {
    let cwd = std::env::current_dir()?;
    if args == ["-v"] {
        let (status, _) = run_process(
            endpoint,
            &cfg.root,
            LaunchSpec {
                argv: vec!["pdftoppm".into(), "-v".into()],
                cwd,
                keep_detached: cfg.keep_detached,
                ..LaunchSpec::default()
            },
            false,
            inheritable_fds,
        )?;
        return Ok(status);
    }
    ensure!(args.len() >= 2, "unexpected PDF input or output path");
    let target = Path::new(&args[args.len() - 1]);
    let parent = target.parent().context("missing PDF output directory")?;
    let directory = fs::canonicalize(parent)?;
    let dir_parent = directory.parent().and_then(|p| p.file_name());
    let dir_name = directory.file_name().and_then(|n| n.to_str()).unwrap_or("");
    ensure!(
        target.file_name() == Some(OsStr::new("page"))
            && directory.starts_with(cfg.config.join("projects"))
            && dir_parent == Some(OsStr::new("tool-results"))
            && dir_name.starts_with("pdf-")
            && parse_proc_fd_arg(&args[args.len() - 2]).is_some(),
        "unexpected PDF input or output path"
    );

    let shared_dir = cfg.root.join(format!(".vf-output-{}", random_hex::<16>()?));
    let (status, files) = match fs::DirBuilder::new().mode(0o700).create(&shared_dir) {
        Ok(()) => {
            let prefix_arg = format!("{}/page", shared_dir.to_str().context("non-UTF-8 root")?);
            let mut argv = Vec::with_capacity(args.len() + 1);
            argv.push("pdftoppm".into());
            argv.extend_from_slice(&args[..args.len() - 1]);
            argv.push(prefix_arg);
            let run_res = run_process(
                endpoint,
                &cfg.root,
                LaunchSpec {
                    argv,
                    cwd,
                    keep_detached: cfg.keep_detached,
                    ..LaunchSpec::default()
                },
                false,
                inheritable_fds,
            );
            let out = match run_res {
                Ok((0, _)) => (|| -> Result<_> {
                    let dir_file = OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                        .open(&shared_dir)?;
                    Ok((0, read_output_dir(dir_file.into())?))
                })(),
                Ok((st, _)) => Ok((st, HashMap::new())),
                Err(err) => Err(err),
            };
            let _ = fs::remove_dir_all(&shared_dir);
            out?
        }
        Err(err)
            if matches!(
                err.raw_os_error(),
                Some(libc::EACCES | libc::EROFS)
            ) =>
        {
            let scratch = format!("/tmp/vf-{}", random_hex::<16>()?);
            let mut argv = Vec::with_capacity(args.len() + 1);
            argv.push("pdftoppm".into());
            argv.extend_from_slice(&args[..args.len() - 1]);
            argv.push(format!("{scratch}/page"));
            run_process(
                endpoint,
                &cfg.root,
                LaunchSpec {
                    argv,
                    cwd,
                    keep_detached: cfg.keep_detached,
                    output_dir: Some(scratch),
                    ..LaunchSpec::default()
                },
                false,
                inheritable_fds,
            )?
        }
        Err(err) => return Err(err.into()),
    };

    if status != 0 {
        return Ok(status);
    }
    ensure!(
        !files.is_empty() && files.keys().all(|k| is_page_jpeg(k)),
        "unexpected PDF renderer output"
    );
    for (name, data) in &files {
        publish_exclusive(&directory.join(name), data)?;
    }
    Ok(status)
}

fn os_to_string(value: &OsStr) -> Result<String> {
    value
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("non-UTF-8 command argument"))
}

pub fn run(config_path: &OsStr, args: &[OsString]) -> Result<i32> {
    let inheritable_fds = inheritable_fds_at_start()?;
    let cfg: RelayConfig = serde_json::from_slice(&fs::read(config_path)?)?;
    ensure!(args.len() >= 3, "missing relay metadata or command");
    let metadata_raw = os_to_string(&args[0])?;
    let executable = os_to_string(&args[1])?;
    let child_argv: Vec<String> = args[2..]
        .iter()
        .map(|s| os_to_string(s))
        .collect::<Result<_>>()?;
    let (control, settings): ([u64; 2], HashMap<String, String>) =
        serde_json::from_str(&metadata_raw)?;
    let endpoint = Endpoint::parse(&cfg.url, &cfg.secret)?;

    let status = if cfg.adapter.as_deref() == Some("claude")
        && Path::new(&executable).file_name().and_then(|s| s.to_str()) == Some("pdftoppm")
    {
        claude_render(&endpoint, &cfg, &child_argv[1..], &inheritable_fds)?
    } else if cfg.adapter.as_deref() == Some("claude")
        && Path::new(&executable).file_name().and_then(|s| s.to_str()) == Some("bash")
        && let Some(last) = child_argv[1..].last()
        && last.ends_with("-cwd")
    {
        claude_shell(&endpoint, &cfg, last, &inheritable_fds)?
    } else {
        let stdin_enabled = {
            let fd0 = unsafe { BorrowedFd::borrow_raw(0) };
            match fstat(fd0) {
                Ok(st) if [st.st_dev as u64, st.st_ino as u64] != control => {
                    let kind = SFlag::from_bits_truncate(st.st_mode);
                    kind.intersects(SFlag::S_IFREG | SFlag::S_IFIFO | SFlag::S_IFSOCK)
                        || isatty(fd0).unwrap_or(false)
                }
                _ => false,
            }
        };
        run_process(
            &endpoint,
            &cfg.root,
            LaunchSpec {
                argv: child_argv,
                executable: Some(executable),
                cwd: std::env::current_dir()?,
                terminal_settings: settings,
                keep_detached: cfg.keep_detached,
                ..LaunchSpec::default()
            },
            stdin_enabled,
            &inheritable_fds,
        )?
        .0
    };
    Ok(if status >= 0 { status } else { 128 - status })
}

