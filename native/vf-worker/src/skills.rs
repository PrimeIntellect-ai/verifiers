use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use nix::unistd::{AccessFlags, access};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_SKILL_FILE: u64 = 16 * 1024 * 1024;
const MAX_SKILL_TOTAL: u64 = 64 * 1024 * 1024;
const MAX_SKILL_ENTRIES: usize = 16_384;

fn visit(
    root: &Path,
    dest: &Path,
    folder: &Path,
    stack: &mut Vec<PathBuf>,
    total: &mut u64,
    entries: &mut usize,
) -> Result<bool> {
    *entries += 1;
    ensure!(*entries <= MAX_SKILL_ENTRIES, "runtime skill has too many entries");
    let mut emitted = false;
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        let Ok(target) = path.canonicalize() else {
            continue;
        };
        if !target.starts_with(root) || target == dest || stack.contains(&target) {
            continue;
        }
        if target.is_dir() {
            stack.push(target);
            if !visit(root, dest, &path, stack, total, entries)? {
                *entries += 1;
                ensure!(*entries <= MAX_SKILL_ENTRIES, "runtime skill has too many entries");
                let relative = crate::fs::name(path.strip_prefix(root)?.as_os_str());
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
            *entries += 1;
            ensure!(*entries <= MAX_SKILL_ENTRIES, "runtime skill has too many entries");
            let meta = fs::metadata(&target)?;
            ensure!(meta.len() <= MAX_SKILL_FILE, "runtime skill file exceeds 16 MiB");
            let mut buf = Vec::with_capacity(meta.len() as usize);
            File::open(&target)?
                .take(MAX_SKILL_FILE + 1)
                .read_to_end(&mut buf)?;
            ensure!(
                buf.len() as u64 <= MAX_SKILL_FILE,
                "runtime skill file exceeds 16 MiB"
            );
            let relative = crate::fs::name(path.strip_prefix(root)?.as_os_str());
            *total = total
                .saturating_add(buf.len() as u64)
                .saturating_add(relative.len() as u64);
            ensure!(
                *total <= MAX_SKILL_TOTAL,
                "runtime skill directory exceeds 64 MiB"
            );
            let executable = access(&target, AccessFlags::X_OK).is_ok();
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
    let mut total = 0;
    let mut entries = 0;
    visit(
        &root,
        &dest,
        &root,
        &mut vec![root.clone()],
        &mut total,
        &mut entries,
    )?;
    Ok(())
}
