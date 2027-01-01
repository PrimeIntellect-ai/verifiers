mod confine;
mod exec;
mod fs;
mod relay;
mod skills;

use anyhow::{Result, bail};
use std::env;
use std::ffi::OsString;

fn main() -> Result<()> {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.first().and_then(|s| s.to_str()) == Some("relay")
        && let Some((config, rest)) = args[1..].split_first()
    {
        match relay::run(config, rest) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!(
                    "workspace execution unavailable: {}",
                    err.root_cause()
                );
                std::process::exit(125);
            }
        }
    }
    let strs: Vec<String> = args
        .into_iter()
        .map(|s| {
            s.into_string()
                .map_err(|_| anyhow::anyhow!("invalid UTF-8 argument"))
        })
        .collect::<Result<_>>()?;
    match strs.as_slice() {
        [command, root, children, limit] if command == "fs" => {
            fs::run(root, children.parse()?, limit.parse()?)
        }
        [command] if command == "setup" => confine::setup(),
        [command, ready_fd, state_dir] if command == "ns-init" => {
            confine::run_ns_init(ready_fd.parse()?, state_dir)
        }
        [command] if command == "exec" => {
            if let Err(error) = exec::run(false) {
                println!("{}", serde_json::json!({"error": format!("{error:#}")}));
                std::process::exit(1);
            }
            Ok(())
        }
        [command, flag] if command == "exec" && flag == "--confine" => {
            if let Err(error) = exec::run(true) {
                println!("{}", serde_json::json!({"error": format!("{error:#}")}));
                std::process::exit(1);
            }
            Ok(())
        }
        [command, root, dest] if command == "skills" => skills::run(root, dest),
        _ => bail!(
            "usage: vf-worker fs ROOT MAX_CHILDREN MAX_REPLY | setup | exec [--confine] | relay CONFIG ARGS... | skills ROOT DEST"
        ),
    }
}
