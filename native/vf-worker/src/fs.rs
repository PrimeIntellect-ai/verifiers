use base64::{Engine, engine::general_purpose::STANDARD};
use nix::Result;
use nix::dir::Dir;
use nix::errno::Errno::{self, *};
use nix::fcntl::{AtFlags, OFlag, open, openat, readlinkat, renameat};
use nix::sys::socket::{
    AddressFamily, ControlMessage, MsgFlags, SockFlag, SockType, UnixAddr, sendmsg, socket,
};
use nix::sys::stat::{FileStat, Mode, UtimensatFlags, fstat, fstatat, mkdirat, umask, utimensat};
use nix::sys::statvfs::fstatvfs;
use nix::sys::time::TimeSpec;
use nix::sys::uio::{pread, pwrite};
use nix::unistd::{
    AccessFlags, Gid, Uid, UnlinkatFlags, dup, faccessat, fchownat, fdatasync, fsync, ftruncate,
    symlinkat, unlinkat,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::ffi::{OsStr, OsString};
use std::io::{self, BufRead, IoSlice, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const NOFOLLOW: AtFlags = AtFlags::AT_SYMLINK_NOFOLLOW;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Request {
    op: String,
    path: String,
    dst: String,
    target: String,
    handles: Vec<u64>,
    fh: u64,
    flags: i32,
    uid: i64,
    gid: i64,
    mode: u32,
    offset: i64,
    size: i64,
    data: String,
    datasync: Value,
    token: String,
    timespecs: Option<[(i64, i64); 2]>,
    expires: f64,
}

struct Worker {
    root: PathBuf,
    fd: OwnedFd,
    files: HashMap<u64, OwnedFd>,
    parent: PathBuf,
    seen: Vec<OsString>,
    children: usize,
    limit: usize,
}

// A Linux timespec has a wider range than a single i64 nanosecond count.
fn metadata(st: FileStat) -> [i64; 11] {
    [
        st.st_mode.into(),
        st.st_size,
        st.st_nlink as i64,
        st.st_uid.into(),
        st.st_gid.into(),
        st.st_atime,
        st.st_atime_nsec,
        st.st_mtime,
        st.st_mtime_nsec,
        st.st_ctime,
        st.st_ctime_nsec,
    ]
}

// Map each filename byte to the same code point, even for non-UTF-8 names.
pub fn name(bytes: &OsStr) -> String {
    bytes.as_bytes().iter().copied().map(char::from).collect()
}

pub fn path(s: &str) -> Result<PathBuf> {
    let bytes = s
        .chars()
        .map(|c| u8::try_from(c).map_err(|_| EINVAL))
        .collect::<Result<Vec<_>>>()?;
    Ok(OsString::from_vec(bytes).into())
}

fn pwrite_exact_offset(fd: &OwnedFd, bytes: &[u8], offset: i64) -> Result<usize> {
    let iov = libc::iovec {
        iov_base: bytes.as_ptr() as *mut libc::c_void,
        iov_len: bytes.len(),
    };
    let rc = unsafe {
        libc::syscall(
            libc::SYS_pwritev2,
            fd.as_raw_fd(),
            &iov as *const libc::iovec,
            1usize,
            offset as libc::c_long,
            (offset >> 63) as libc::c_long,
            libc::RWF_NOAPPEND,
        )
    };
    if rc >= 0 {
        return Ok(rc as usize);
    }
    match Errno::last() {
        Errno::ENOSYS | Errno::EOPNOTSUPP | Errno::EINVAL => pwrite(fd, bytes, offset),
        err => Err(err),
    }
}

fn handoff(fd: &OwnedFd, fh: u64, token: &str) -> Result<()> {
    let mut bytes = [0; 36];
    hex::decode_to_slice(token, &mut bytes).map_err(|_| EINVAL)?;
    let addr = UnixAddr::new_abstract(format!("vf-{}", hex::encode(&bytes[..16])).as_bytes())?;
    let sock = socket(
        AddressFamily::Unix,
        SockType::Datagram,
        SockFlag::SOCK_NONBLOCK,
        None,
    )?;
    let fh_bytes = fh.to_be_bytes();
    sendmsg(
        sock.as_raw_fd(),
        &[IoSlice::new(&bytes[16..]), IoSlice::new(&fh_bytes)],
        &[ControlMessage::ScmRights(&[fd.as_raw_fd()])],
        MsgFlags::empty(),
        Some(&addr),
    )?;
    Ok(())
}

impl Worker {
    // Keep each parent pinned. A concurrent rename or symlink swap must not
    // redirect a write through an unchecked path outside the mount.
    fn resolve(&self, path: &Path, follow: bool) -> Result<(OwnedFd, OsString)> {
        let mut parts: VecDeque<_> = path.iter().map(OsStr::to_owned).collect();
        let mut parents = Vec::new();
        let mut dir = dup(&self.fd)?;
        let mut links = 0;
        while let Some(base) = parts.pop_front() {
            match base.as_bytes() {
                b"." | b"/" => continue,
                b".." => {
                    dir = parents.pop().ok_or(EACCES)?;
                    continue;
                }
                _ => (),
            }
            if parts.is_empty() && !follow {
                return Ok((dir, base));
            }
            match fstatat(&dir, base.as_os_str(), NOFOLLOW) {
                Ok(st) if st.st_mode & libc::S_IFMT == libc::S_IFLNK => {
                    links += 1;
                    if links > 40 {
                        return Err(ELOOP);
                    }
                    let target = PathBuf::from(readlinkat(&dir, base.as_os_str())?);
                    let relative = if target.is_absolute() {
                        parents.clear();
                        dir = dup(&self.fd)?;
                        target.strip_prefix(&self.root).map_err(|_| EACCES)?
                    } else {
                        &target
                    };
                    for component in relative.iter().rev() {
                        parts.push_front(component.to_owned());
                    }
                }
                Ok(_) | Err(ENOENT) if parts.is_empty() => return Ok((dir, base)),
                Err(error) => return Err(error),
                Ok(_) => {
                    let next = openat(
                        &dir,
                        base.as_os_str(),
                        OFlag::O_PATH | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW,
                        Mode::empty(),
                    )?;
                    parents.push(dir);
                    dir = next;
                }
            }
        }
        Ok((dir, ".".into()))
    }

    fn listing(&self, dir: &OwnedFd, base: &OsStr, prefetch: bool) -> Result<Value> {
        let fd = openat(
            dir,
            base,
            OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW,
            Mode::empty(),
        )?;
        let mut names = Vec::new();
        let mut bytes = 0;
        for entry in Dir::from_fd(dup(&fd)?)? {
            let entry = entry?;
            let raw = entry.file_name().to_bytes();
            if matches!(raw, b"." | b"..") {
                continue;
            }
            bytes += raw.len() + 3;
            if bytes > self.limit || (prefetch && names.len() >= self.children.min(8192)) {
                return Err(EOVERFLOW);
            }
            names.push(OsStr::from_bytes(raw).to_owned());
        }
        if names.len() <= self.children {
            let entries = names
                .iter()
                .map(|n| {
                    let record = fstatat(&fd, n.as_os_str(), NOFOLLOW).ok().map(metadata);
                    (name(n), json!(record))
                })
                .collect::<Value>();
            if prefetch {
                return Ok(entries);
            }
            let mut reply = json!({});
            reply["entries"] = entries;
            return Ok(reply);
        }
        Ok(json!({"names": names.iter().map(|n| name(n)).collect::<Vec<_>>() }))
    }

    fn handle(&mut self, q: Request) -> Result<Value> {
        if q.expires
            <= SystemTime::UNIX_EPOCH
                .elapsed()
                .map_err(|_| EIO)?
                .as_secs_f64()
        {
            return Err(ETIMEDOUT);
        }
        let file = || self.files.get(&q.fh).ok_or(EBADF);
        match q.op.as_str() {
            "fstat" => return Ok(json!({"st": metadata(fstat(file()?)?)})),
            "ftruncate" => ftruncate(file()?, q.size)?,
            "fsync" if q.datasync == true || q.datasync == 1 => fdatasync(file()?)?,
            "fsync" => fsync(file()?)?,
            "handoff" => handoff(file()?, q.fh, &q.token)?,
            "read" => {
                let mut bytes =
                    vec![0; usize::try_from(q.size).map_err(|_| EINVAL)?.min(self.limit)];
                let len = pread(file()?, &mut bytes, q.offset)?;
                return Ok(json!({"data": STANDARD.encode(&bytes[..len])}));
            }
            "write" => {
                let bytes = STANDARD.decode(q.data).map_err(|_| EINVAL)?;
                return Ok(json!({"written": pwrite_exact_offset(file()?, &bytes, q.offset)?}));
            }
            "statfs" => {
                let s = fstatvfs(&self.fd)?;
                return Ok(json!({"stats": {
                    "f_bsize": s.block_size(), "f_frsize": s.fragment_size(), "f_blocks": s.blocks(),
                    "f_bfree": s.blocks_free(), "f_bavail": s.blocks_available(), "f_files": s.files(),
                    "f_ffree": s.files_free(), "f_favail": s.files_available(), "f_namemax": s.name_max()
                }}));
            }
            _ => return self.by_path(q),
        }
        Ok(json!({}))
    }

    fn by_path(&mut self, q: Request) -> Result<Value> {
        let op = q.op.as_str();
        let flags = OFlag::from_bits_retain(q.flags);
        let mode = Mode::from_bits_truncate(q.mode);
        let exclusive = flags.contains(OFlag::O_CREAT | OFlag::O_EXCL);
        let follow = matches!(op, "access" | "readdir" | "chmod" | "truncate")
            || (op == "open" && !exclusive);
        let p = path(&q.path)?;
        let (dir, base) = self.resolve(&p, follow)?;
        let base = base.as_os_str();
        match op {
            "access" => {
                let mut mask = AccessFlags::empty();
                if q.mode & (libc::R_OK as u32) != 0 {
                    mask |= AccessFlags::R_OK;
                }
                if q.mode & (libc::W_OK as u32) != 0 {
                    mask |= AccessFlags::W_OK;
                }
                if q.mode & (libc::X_OK as u32) != 0 {
                    mask |= AccessFlags::X_OK;
                }
                faccessat(dir, base, mask, AtFlags::empty())?;
            }
            "stat" => {
                let mut reply = json!({"st": metadata(fstatat(&dir, base, NOFOLLOW)?)});
                if let Some(parent) = p.parent() {
                    if parent != self.parent {
                        self.parent = parent.to_owned();
                        self.seen.clear();
                    }
                    if self.seen.len() < 4 && !self.seen.iter().any(|n| n == base) {
                        self.seen.push(base.to_owned());
                        if self.seen.len() == 4
                            && let Ok(peers) = self.listing(&dir, OsStr::new("."), true)
                        {
                            reply["peers"] = peers;
                        }
                    }
                }
                return Ok(reply);
            }
            "readdir" => return self.listing(&dir, base, false),
            "readlink" => return Ok(json!({"target": name(&readlinkat(&dir, base)?)})),
            "open" | "truncate" => {
                if !exclusive {
                    match fstatat(&dir, base, NOFOLLOW) {
                        Ok(st) if st.st_mode & libc::S_IFMT != libc::S_IFREG => return Err(EINVAL),
                        Ok(_) => (),
                        Err(ENOENT) if flags.contains(OFlag::O_CREAT) => (),
                        Err(e) => return Err(e),
                    }
                }
                let flags = if op == "truncate" {
                    OFlag::O_WRONLY
                } else {
                    flags
                };
                let fd = openat(
                    dir,
                    base,
                    (flags & !OFlag::O_APPEND) | OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK,
                    mode,
                )?;
                if fstat(&fd)?.st_mode & libc::S_IFMT != libc::S_IFREG {
                    return Err(EINVAL);
                }
                if op == "open" {
                    self.files.insert(q.fh, fd);
                    return Ok(json!({"fh": q.fh}));
                }
                ftruncate(fd, q.size)?;
            }
            "chmod" => {
                let fd = openat(dir, base, OFlag::O_PATH | OFlag::O_NOFOLLOW, Mode::empty())?;
                if fstat(&fd)?.st_mode & libc::S_IFMT == libc::S_IFLNK {
                    return Err(EACCES);
                }
                let proc = format!("/proc/self/fd/{}", fd.as_raw_fd());
                std::fs::set_permissions(proc, std::fs::Permissions::from_mode(mode.bits()))
                    .map_err(|e| Errno::from_raw(e.raw_os_error().unwrap_or(libc::EIO)))?;
            }
            "chown" => fchownat(
                dir,
                base,
                Some(Uid::from_raw(q.uid as u32)),
                Some(Gid::from_raw(q.gid as u32)),
                NOFOLLOW,
            )?,
            "utimens" => {
                let [a, m] = q
                    .timespecs
                    .map(|times| times.map(|(s, ns)| TimeSpec::new(s, ns)))
                    .unwrap_or([TimeSpec::new(0, libc::UTIME_NOW); 2]);
                utimensat(dir, base, &a, &m, UtimensatFlags::NoFollowSymlink)?;
            }
            _ if base == "." => return Err(EACCES),
            "mkdir" => mkdirat(dir, base, mode)?,
            "rmdir" => unlinkat(dir, base, UnlinkatFlags::RemoveDir)?,
            "unlink" => unlinkat(dir, base, UnlinkatFlags::NoRemoveDir)?,
            "symlink" => symlinkat(&path(&q.target)?, dir, base)?,
            "rename" => {
                let (other, dst) = self.resolve(&path(&q.dst)?, false)?;
                if dst == "." {
                    return Err(EACCES);
                }
                renameat(dir, base, other, dst.as_os_str())?;
            }
            _ => return Err(ENOSYS),
        }
        Ok(json!({}))
    }

    fn reply(&mut self, body: &[u8]) -> Option<String> {
        let request = serde_json::from_slice::<Request>(body).map_err(|_| EINVAL);
        if let Ok(q) = &request
            && q.op == "release"
        {
            for id in &q.handles {
                self.files.remove(id);
            }
            return None;
        }
        let mut value = match request.and_then(|q| self.handle(q)) {
            Ok(mut data) => {
                data["ok"] = true.into();
                data
            }
            Err(e) => json!({"ok":false,"errno": e as i32,"error":e.desc()}),
        };
        let mut text = value.to_string();
        if text.len() > self.limit {
            let fields = value.as_object_mut()?;
            fields.remove("peers");
            if let Some(Value::Object(entries)) = fields.remove("entries") {
                let names = entries.into_iter().map(|(k, _)| Value::String(k)).collect();
                fields.insert("names".into(), Value::Array(names));
            }
            text = value.to_string();
        }
        if text.len() > self.limit {
            text = json!({"ok":false,"errno":libc::EOVERFLOW}).to_string();
        }
        Some(text)
    }
}

pub fn run(root: &str, children: usize, limit: usize) -> anyhow::Result<()> {
    crate::confine::protect_self();
    // The FUSE kernel client already applied the caller's umask to creation modes.
    umask(Mode::empty());
    let root = std::fs::canonicalize(root)?;
    let fd = open(
        &root,
        OFlag::O_PATH | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW,
        Mode::empty(),
    )?;
    let mut worker = Worker {
        root,
        fd,
        files: HashMap::new(),
        parent: PathBuf::new(),
        seen: Vec::new(),
        children,
        limit,
    };
    let mut out = io::stdout().lock();
    out.write_all(b"1")?;
    out.flush()?;
    let mut input = io::stdin().lock();
    let mut frame = Vec::new();
    loop {
        frame.clear();
        let mut request = input.by_ref().take(32 << 20);
        if request.read_until(b'\n', &mut frame)? == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            frame.ends_with(b"\n"),
            "incomplete or oversized filesystem request"
        );
        let Some(split) = frame.iter().position(|b| *b == b' ') else {
            continue;
        };
        if let Some(reply) = worker.reply(&frame[split + 1..]) {
            out.write_all(&frame[..=split])?;
            writeln!(out, "{reply}")?;
        }
    }
}
