import { Context, Effect } from "effect";

export default {
  id: "verifiers.mcp-ready",
  effect: Effect.fn(function* (ctx) {
    // ACP registrations bypass OpenCode's configured MCP server timeout defaults.
    yield* ctx.mcp.transform((editor) => {
      for (const name of ctx.options.servers) {
        editor.update(name, (server) => {
          server.timeout = { ...server.timeout, execution: ctx.options.timeout };
        });
      }
    });
    yield* ctx.session.hook(
      "prompt",
      Effect.fn(function* () {
        // Read the prompt's local MCP service, including servers with no tools.
        const mcp = yield* Context.Service()("@opencode/MCP");
        const configured = new Set(ctx.options.servers);
        const servers = new Map();
        for (const server of yield* mcp.servers()) {
          if (!servers.has(server.name)) servers.set(server.name, server);
        }
        for (const name of configured) {
          const server = servers.get(name);
          if (server?.status.status !== "connected") {
            return yield* Effect.die(
              new Error(`MCP server ${name} is not connected: ${JSON.stringify(server?.status)}`),
            );
          }
        }
        const expected = (yield* mcp.tools())
          .filter((tool) => configured.has(tool.server))
          .map((tool) => `${tool.server}_${tool.name}`.replace(/[^a-zA-Z0-9_-]/g, "_"));
        // ACP session/new awaits connection, but OpenCode refreshes its tool
        // registry asynchronously. Do not let the prompt snapshot an old catalog.
        yield* Effect.gen(function* () {
          while (true) {
            const missing = new Set(expected);
            for (const tool of yield* ctx.tool.list()) {
              missing.delete(tool.id);
              if (!missing.size) break;
            }
            if (!missing.size) return;
            yield* Effect.sleep("10 millis");
          }
        }).pipe(Effect.timeout(ctx.options.timeout), Effect.orDie);
      }),
    );
  }),
};
