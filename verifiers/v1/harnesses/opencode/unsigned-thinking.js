import { Effect } from "effect";

export default {
  id: "verifiers.unsigned-thinking",
  effect: Effect.fn(function* (ctx) {
    yield* ctx.model.transform((editor) => {
      editor.update(ctx.options.provider, ctx.options.model, (model) => {
        model.compatibility = { ...model.compatibility, requireSignature: false };
      });
    });
  }),
};
