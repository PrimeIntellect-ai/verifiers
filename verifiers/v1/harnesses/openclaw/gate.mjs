import { writeFileSync } from "node:fs";
import { postGate } from "./gate-client.mjs";

export default {
  id: "execution-gate",
  name: "Execution gate",
  register(api) {
    const native = new Set(__NATIVE_TOOLS__);
    api.on("before_tool_call", async (event) => {
      try {
        const decision = await postGate(__URL__, __SECRET__, {
          tool_call_id: event.toolCallId,
          name: event.toolName,
          arguments: event.params,
        });
        if (decision.action === "allow") {
          if (native.has(event.toolName)) {
            throw new Error("tool gate returned a local allow for a native tool");
          }
          return;
        }
        if (
          decision.action !== "result"
          && decision.action !== "deny"
          && decision.action !== "stop"
        ) {
          throw new Error("tool gate returned an unknown action");
        }
        const content = decision.action === "stop" ? decision.reason : decision.message?.content;
        return { block: true, blockReason: typeof content === "string" ? content : JSON.stringify(content ?? "") };
      } catch (error) {
        return { block: true, blockReason: `tool gate unavailable: ${error}` };
      }
    }, { timeoutMs: 86_400_000 });
    // The launcher checks this before allowing an ACP prompt. A missing or
    // rejected plugin must never silently leave the local tool body enabled.
    writeFileSync(__READY__, "ready");
  },
};
