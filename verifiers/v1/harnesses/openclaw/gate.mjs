import { asText, gate, ready } from "./gate_client.mjs";

export default {
  id: "execution-gate",
  name: "Execution gate",
  register(api) {
    api.on("before_tool_call", async (event) => {
      try {
        const { action, content } = await gate(event.toolCallId, event.toolName, event.params);
        if (action !== "allow") return { block: true, blockReason: asText(content) };
      } catch (error) {
        return { block: true, blockReason: `tool gate unavailable: ${error}` };
      }
    }, { timeoutMs: 86_400_000 });
    // The launcher waits for registration before starting the ACP client.
    ready();
  },
};
