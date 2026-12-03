import { Effect, Schema } from "effect";
import { writeFileSync } from "node:fs";
import { Agent as HttpAgent, request as httpRequest } from "node:http";
import { Agent as HttpsAgent, request as httpsRequest } from "node:https";

const httpAgent = new HttpAgent({ keepAlive: true, noDelay: true });
const httpsAgent = new HttpsAgent({ keepAlive: true, noDelay: true });

// The plugin runtime exposes Effect, but not the private schema package.
// Native hooks identify this recoverable error by its public Tool.Error tag.
class ToolError extends Schema.TaggedError()("Tool.Error", { message: Schema.String }) {}

const postGate = (url, secret, payload) => {
  const attempt = (retrying) =>
    new Promise((resolve, reject) => {
      // Native fetch has a header deadline. The host answers after executing B's
      // tool, so the rollout and tool deadlines must own the wait instead.
      const isHttps = url.startsWith("https:");
      const request = (isHttps ? httpsRequest : httpRequest)(
        url,
        {
          method: "POST",
          agent: isHttps ? httpsAgent : httpAgent,
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${secret}`,
          },
        },
        (response) => {
          if (response.statusCode !== 200) {
            response.resume();
            reject(new Error(`Tool gate failed (${response.statusCode})`));
            return;
          }
          const chunks = [];
          response.on("data", (chunk) => chunks.push(chunk));
          response.on("error", reject);
          response.on("end", () => {
            try {
              resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
            } catch (error) {
              reject(error);
            }
          });
        },
      );
      request.on("error", (error) => {
        if (!retrying && request.reusedSocket) {
          resolve(attempt(true));
          return;
        }
        reject(error);
      });
      request.end(JSON.stringify(payload));
    });
  return attempt(false);
};

// A transform replaces every executor, including subsequently registered MCP
// tools. A split rollout never delegates an allowed call back to the local tool.
export default {
  id: "verifiers.tool-gate",
  effect: Effect.fn(function* (ctx) {
    const gate = (id, name, input) =>
      Effect.tryPromise(() =>
        postGate(ctx.options.url, ctx.options.secret, {
          tool_call_id: id,
          name,
          arguments: input,
        }),
      ).pipe(Effect.orDie);
    const failResult = (verdict) => {
      const content = verdict.message?.content;
      return Effect.fail(new ToolError({
        message: typeof content === "string" ? content : JSON.stringify(content),
      }));
    };
    const native = new Set(ctx.options.nativeTools ?? []);
    const wrappedExecutors = new Map();
    const gatedByHook = new Set();
    yield* ctx.tool.transform((editor) => {
      for (const registered of editor.list()) {
        editor.update(registered.id, (tool) => {
          const execute = tool.execute;
          const wrapped = (input, context) => Effect.gen(function* () {
            if (gatedByHook.delete(context.id)) {
              return yield* execute(input, context);
            }
            const verdict = yield* gate(context.id, registered.id, input);
            if (verdict.action === "deny") {
              const content = verdict.message?.content;
              if (typeof content !== "string") {
                return { content: (content ?? []).map((part) => part.type === "text"
                  ? part : { type: "file", uri: part.image_url.url, mime: part.image_url.url.split(";")[0].slice(5) }) };
              }
              return { content };
            }
            if (verdict.action !== "allow" || native.has(registered.id)) {
              return yield* Effect.die(new Error("Tool gate did not return a remote result"));
            }
            return yield* execute(input, context);
          });
          tool.execute = wrapped;
          wrappedExecutors.set(registered.id, wrapped);
        });
      }
    });
    // Gate every call in execute.before as well so an overwritten native executor
    // cannot bypass `/tool`, and fail closed on Code Mode `execute`.
    yield* ctx.tool.hook("execute.before", Effect.fn(function* (event) {
      if (event.tool === "execute") {
        return yield* Effect.die(new Error("OpenCode Code Mode (`execute`) is unavailable in split execution"));
      }
      if (wrappedExecutors.has(event.tool) && event.execute === wrappedExecutors.get(event.tool)) {
        return;
      }
      const verdict = yield* gate(event.id, event.tool, event.input);
      if (verdict.action === "deny") {
        // Native tools return rich results from wrapped tool.execute (not ToolError);
        // let wrapped execute return them if still installed, otherwise fail via hook.
        if (native.has(event.tool) && wrappedExecutors.has(event.tool) && event.execute === undefined) {
          return;
        }
        return yield* failResult(verdict);
      }
      if (verdict.action === "allow" && native.size > 0 && !native.has(event.tool)) {
        if (wrappedExecutors.has(event.tool)) gatedByHook.add(event.id);
        return;
      }
      return yield* Effect.die(new Error("Tool gate did not return a remote result"));
    }));
    writeFileSync(ctx.options.readyFile, "ready");
  }),
};
