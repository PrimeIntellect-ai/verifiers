mod exec;
mod fs;
mod skills;

use anyhow::{Result, bail};
use std::env;

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, root, children, limit] if command == "fs" => {
            fs::run(root, children.parse()?, limit.parse()?)
        }
        [command] if command == "exec" => {
            if let Err(error) = exec::run() {
                println!("{}", serde_json::json!({"error": format!("{error:#}")}));
                std::process::exit(1);
            }
            Ok(())
        }
        [command, root, dest] if command == "skills" => skills::run(root, dest),
        _ => bail!("usage: vf-worker fs ROOT MAX_CHILDREN MAX_REPLY | exec | skills ROOT DEST"),
    }
}
