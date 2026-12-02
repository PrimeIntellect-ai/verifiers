import { writeFileSync } from "node:fs";
import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";

// Native fetch has a 300s header deadline; the host answers after executing B's
// tool, so the rollout and tool deadlines must own the wait instead.
const postJson = (url, secret, payload) =>
  new Promise((resolve, reject) => {
    const request = (url.startsWith("https:") ? httpsRequest : httpRequest)(
      url,
      {
        method: "POST",
        headers: {
          Authorization: "Bearer " + secret,
          "Content-Type": "application/json",
        },
      },
      (response) => {
        const chunks = [];
        response.on("data", (chunk) => chunks.push(chunk));
        response.on("error", reject);
        response.on("end", () => {
          if (response.statusCode < 200 || response.statusCode >= 300) {
            reject(new Error(`tool gate returned HTTP ${response.statusCode}`));
            return;
          }
          try {
            resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
          } catch (error) {
            reject(error);
          }
        });
      },
    );
    request.on("error", reject);
    request.end(JSON.stringify(payload));
  });

export default {
  id: "execution-gate",
  name: "Execution gate",
  register(api) {
    const native = new Set(__NATIVE_TOOLS__);
    api.on("before_tool_call", async (event) => {
      try {
        const decision = await postJson(__URL__, __SECRET__, {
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
        if (decision.action !== "deny" && decision.action !== "stop") {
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
