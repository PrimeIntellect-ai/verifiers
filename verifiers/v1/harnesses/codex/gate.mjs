// Codex calls this hook before execution, including nested Code Mode tools.
import { readFileSync } from "node:fs";
import { asText, gate } from "./gate_client.mjs";

function deny(permissionDecisionReason) {
  const hookSpecificOutput = {
    hookEventName: "PreToolUse",
    permissionDecision: "deny",
    permissionDecisionReason,
  };
  process.stdout.write(JSON.stringify({ hookSpecificOutput }));
}

try {
  const hook = JSON.parse(readFileSync(0, "utf8"));
  const { action, content } = await gate(
    hook.tool_use_id, hook.tool_name, hook.tool_input, hook.agent_id ?? hook.session_id,
  );
  if (action !== "allow") deny(asText(content));
} catch (error) {
  deny(`tool gate unavailable: ${error}`);
}
