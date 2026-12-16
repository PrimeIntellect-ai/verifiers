import { Effect, Schema } from "effect";
import { asText, gate, isNative, ready } from "./gate_client.mjs";

// The plugin runtime exposes Effect, but not the private schema package.
// Native hooks identify this recoverable error by its public Tool.Error tag.
class ToolError extends Schema.TaggedError()("Tool.Error", { message: Schema.String }) {}

const check = (...args) => Effect.tryPromise(() => gate(...args)).pipe(Effect.orDie);

function toolResult(content) {
  if (typeof content === "string") return { content };
  return { content: (content ?? []).map((part) => part.type === "text"
    ? part : { type: "file", uri: part.image_url.url, mime: part.image_url.url.split(";")[0].slice(5) }) };
}

export default {
  id: "verifiers.tool-gate",
  effect: Effect.fn(function* (ctx) {
    const executors = new Map();
    const checked = new Map();
    yield* ctx.tool.transform((editor) => {
      for (const { id } of editor.list()) {
        editor.update(id, (tool) => {
          const execute = tool.execute;
          // The workspace shell returns content, with no local OpenCode job.
          if (isNative(id)) delete tool.output;
          tool.execute = Effect.fn(function* (input, context) {
            const verdict = checked.get(context.id) ?? (yield* check(context.id, id, input));
            checked.delete(context.id);
            if (verdict.action === "allow") return yield* execute(input, context);
            if (verdict.action === "stop") return yield* Effect.die(new Error(asText(verdict.content)));
            return toolResult(verdict.content);
          });
          executors.set(id, tool.execute);
        });
      }
    });
    // Code Mode and other plugins can replace an executor after the transform.
    // Check any replacement before execution, even when its tool ID is familiar.
    yield* ctx.tool.hook("execute.before", Effect.fn(function* (event) {
      if (event.tool === "execute") {
        return yield* Effect.die(new Error("OpenCode Code Mode (`execute`) is unavailable in split execution"));
      }
      const wrapped = executors.get(event.tool);
      if (wrapped && event.execute === wrapped) return;
      const verdict = yield* check(event.id, event.tool, event.input);
      if (verdict.action === "stop") return yield* Effect.die(new Error(asText(verdict.content)));
      // Some hooks omit the executor. Pass the workspace result to the
      // transformed tool to preserve its content without a second request.
      if (wrapped && event.execute === undefined &&
          (verdict.action === "allow" || (verdict.action === "result" && isNative(event.tool)))) {
        checked.set(event.id, verdict);
      } else if (verdict.action !== "allow") {
        return yield* Effect.fail(new ToolError({ message: asText(verdict.content) }));
      }
    }));
    ready();
  }),
};
