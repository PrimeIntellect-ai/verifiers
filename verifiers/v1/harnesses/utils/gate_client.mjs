// The config is private to this harness. Never embed credentials in plugin source.
import { once } from "node:events";
import { readFileSync, writeFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";

const { url, secret, readyFile } = JSON.parse(readFileSync(new URL("./gate.json", import.meta.url)));
const client = url.startsWith("https:") ? https : http;
const agent = new client.Agent({ keepAlive: true });
const headers = { Authorization: `Bearer ${secret}`, "Content-Type": "application/json" };

export const ready = () => writeFileSync(readyFile, "ready");
export const asText = (content) => typeof content === "string" ? content : JSON.stringify(content ?? "");

// Native fetch has a 300s header deadline. A policy hook or a paused checkpoint can
// take longer. Retry a stale keep-alive socket once with the same call ID.
export async function gate(tool_call_id, name, args, codex_thread_id) {
  const body = JSON.stringify({ tool_call_id, name, arguments: args, codex_thread_id });
  for (let retry = false; ; retry = true) {
    const req = client.request(url, { method: "POST", agent, headers });
    const response = once(req, "response");
    req.end(body);
    let res;
    try {
      [res] = await response;
    } catch (error) {
      if (!retry && req.reusedSocket) continue;
      throw error;
    }
    const chunks = [];
    for await (const chunk of res) chunks.push(chunk);
    if (res.statusCode < 200 || res.statusCode >= 300) {
      throw new Error(`tool gate returned HTTP ${res.statusCode}`);
    }
    const { action, message, reason } = JSON.parse(Buffer.concat(chunks));
    if (action === "allow") return { action };
    if (action === "deny") return { action, content: message?.content };
    if (action === "stop") return { action, content: reason };
    throw new Error(`unexpected tool gate action ${action} for ${name}`);
  }
}
