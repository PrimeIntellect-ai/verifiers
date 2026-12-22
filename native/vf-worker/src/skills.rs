use anyhow::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use nix::unistd::{AccessFlags, access};
use std::fs;
use std::path::{Path, PathBuf};

fn visit(root: &Path, dest: &Path, folder: &Path, stack: &mut Vec<PathBuf>) -> Result<()> {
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
            visit(root, dest, &path, stack)?;
            stack.pop();
        } else if target.is_file() {
            let relative = crate::fs::name(path.strip_prefix(root)?.as_os_str());
            let executable = access(&target, AccessFlags::X_OK).is_ok();
            let data = STANDARD.encode(fs::read(target)?);
            println!("{}", serde_json::to_string(&(relative, executable, data))?);
        }
    }
    Ok(())
}

pub fn run(root: &str, dest: &str) -> Result<()> {
    let root = fs::canonicalize(root)?;
    let dest = fs::canonicalize(dest).or_else(|_| std::path::absolute(dest))?;
    visit(&root, &dest, &root, &mut vec![root.clone()])
}
