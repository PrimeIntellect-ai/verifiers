use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use nix::errno::Errno;
use nix::fcntl::{OFlag, open, openat};
use nix::sys::stat::{Mode, fstat};
use nix::unistd::AccessFlags;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::fd::OwnedFd;
use std::path::Path;

const MAX_SKILL_FILE: u64 = 16 * 1024 * 1024;
const MAX_SKILL_TOTAL: u64 = 64 * 1024 * 1024;
const MAX_SKILL_ENTRIES: usize = 16_384;

fn open_confined_dir(root_fd: &OwnedFd, rel: &Path) -> Result<Option<OwnedFd>> {
    let mut dir = root_fd.try_clone()?;
    for part in rel.components() {
        let std::path::Component::Normal(name) = part else {
            return Ok(None);
        };
        match openat(
            &dir,
            name,
            OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
            Mode::empty(),
        ) {
            Ok(next) => dir = next,
            Err(Errno::ENOENT | Errno::ELOOP | Errno::ENOTDIR) => return Ok(None),
            Err(err) => return Err(err.into()),
        }
    }
    Ok(Some(dir))
}

fn visit(
    root: &Path,
    root_fd: &OwnedFd,
    dest: &Path,
    dir_fd: &OwnedFd,
    rel_prefix: &Path,
    stack: &mut Vec<(u64, u64)>,
    total: &mut u64,
    entries: &mut usize,
) -> Result<bool> {
    *entries += 1;
    ensure!(
        *entries <= MAX_SKILL_ENTRIES,
        "runtime skill has too many entries"
    );
    let mut emitted = false;
    let proc_dir = format!("/proc/self/fd/{}", std::os::fd::AsRawFd::as_raw_fd(dir_fd));
    for entry in fs::read_dir(proc_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let rel_path = rel_prefix.join(&name);
        let candidate = root.join(&rel_path);
        let is_symlink = entry.file_type()?.is_symlink();
        let target = match candidate.canonicalize() {
            Ok(t) => t,
            Err(err)
                if err.kind() == io::ErrorKind::NotFound
                    || (is_symlink
                        && matches!(
                            err.raw_os_error(),
                            Some(libc::ELOOP | libc::ENOTDIR)
                        )) =>
            {
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        let Ok(target_rel) = target.strip_prefix(root) else {
            continue;
        };
        if target == dest {
            continue;
        }
        if target.is_dir() {
            let Some(child_fd) = open_confined_dir(root_fd, target_rel)? else {
                continue;
            };
            let st = fstat(&child_fd)?;
            let id = (st.st_dev, st.st_ino);
            if stack.contains(&id) {
                continue;
            }
            stack.push(id);
            if !visit(
                root, root_fd, dest, &child_fd, &rel_path, stack, total, entries,
            )? {
                *entries += 1;
                ensure!(
                    *entries <= MAX_SKILL_ENTRIES,
                    "runtime skill has too many entries"
                );
                let relative = crate::fs::name(rel_path.as_os_str());
                *total = total.saturating_add(relative.len() as u64);
                ensure!(
                    *total <= MAX_SKILL_TOTAL,
                    "runtime skill directory exceeds 64 MiB"
                );
                println!(
                    "{}",
                    serde_json::to_string(&(relative, Option::<bool>::None, ""))?
                );
            }
            stack.pop();
            emitted = true;
        } else if target.is_file() {
            // Open O_NONBLOCK with O_NOFOLLOW from a confined parent descriptor so a
            // concurrent replacement with a FIFO or symlink never blocks or escapes.
            let opened = if is_symlink {
                let parent_rel = target_rel.parent().unwrap_or_else(|| Path::new(""));
                let (Some(file_name), Some(parent_fd)) =
                    (target_rel.file_name(), open_confined_dir(root_fd, parent_rel)?)
                else {
                    continue;
                };
                openat(
                    &parent_fd,
                    file_name,
                    OFlag::O_RDONLY | OFlag::O_NONBLOCK | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
                    Mode::empty(),
                )
            } else {
                openat(
                    dir_fd,
                    name.as_os_str(),
                    OFlag::O_RDONLY | OFlag::O_NONBLOCK | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
                    Mode::empty(),
                )
            };
            let fd = match opened {
                Ok(fd) => fd,
                Err(Errno::ENOENT | Errno::ELOOP | Errno::ENXIO) => continue,
                Err(err) => return Err(err.into()),
            };
            let st = fstat(&fd)?;
            if st.st_mode & libc::S_IFMT != libc::S_IFREG {
                continue;
            }
            *entries += 1;
            ensure!(
                *entries <= MAX_SKILL_ENTRIES,
                "runtime skill has too many entries"
            );
            ensure!(
                st.st_size >= 0 && st.st_size as u64 <= MAX_SKILL_FILE,
                "runtime skill file exceeds 16 MiB"
            );
            let proc_fd = format!("/proc/self/fd/{}", std::os::fd::AsRawFd::as_raw_fd(&fd));
            let executable = nix::unistd::access(proc_fd.as_str(), AccessFlags::X_OK).is_ok();
            let mut buf = Vec::with_capacity(st.st_size as usize);
            File::from(fd)
                .take(MAX_SKILL_FILE + 1)
                .read_to_end(&mut buf)?;
            ensure!(
                buf.len() as u64 <= MAX_SKILL_FILE,
                "runtime skill file exceeds 16 MiB"
            );
            let relative = crate::fs::name(rel_path.as_os_str());
            *total = total
                .saturating_add(buf.len() as u64)
                .saturating_add(relative.len() as u64);
            ensure!(
                *total <= MAX_SKILL_TOTAL,
                "runtime skill directory exceeds 64 MiB"
            );
            let data = STANDARD.encode(&buf);
            println!("{}", serde_json::to_string(&(relative, Some(executable), data))?);
            emitted = true;
        }
    }
    Ok(emitted)
}

pub fn run(root: &str, dest: &str) -> Result<()> {
    let root = fs::canonicalize(root)?;
    let dest = fs::canonicalize(dest).or_else(|_| std::path::absolute(dest))?;
    if root == dest {
        println!("{}", serde_json::json!({"same_dir": true}));
    }
    let root_fd = open(
        &root,
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_CLOEXEC,
        Mode::empty(),
    )?;
    let st = fstat(&root_fd)?;
    let mut total = 0;
    let mut entries = 0;
    visit(
        &root,
        &root_fd,
        &dest,
        &root_fd,
        Path::new(""),
        &mut vec![(st.st_dev, st.st_ino)],
        &mut total,
        &mut entries,
    )?;
    Ok(())
}
