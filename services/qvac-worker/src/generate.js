/** Generates answers one at a time, and stops the ones that hang or are abandoned. */
import { WorkerError } from "./errors.js";

// The SDK gives most of these errors no code.
function translate(error) {
  if (error.name === "CONTEXT_OVERFLOW") return new WorkerError("context_overflow", error.message);
  if (error.message.includes("JSON schema conversion failed")) return new WorkerError("unsupported_schema", error.message);
  if (error.message.includes("Unexpected empty grammar stack")) return new WorkerError("schema_dead_end", error.message);
  return error;
}

function parameters(modelId, { messages, temperature, thinking, seed, max_output_tokens: predict, schema }) {
  return {
    modelId,
    // The tokenizer would read `<|im_end|>` as the end of the message.
    history: messages.map(({ role, content }) => ({ role, content: content.replaceAll("<|", "< |") })),
    stream: true,
    captureThinking: true,
    generationParams: { temperature, seed, reasoningBudget: thinking && !schema ? -1 : 0, ...(predict && { predict }) },
    ...(schema && { responseFormat: { type: "json_schema", jsonSchema: { name: "answer", schema } } }),
  };
}

/**
 * Returns a function that yields the `text` and `done` events of one request.
 *
 * @param stallMs the only limit of time: how long the model may be silent. It has to cover the
 *   longest prompt, because the model is silent while it reads one.
 */
export function createGenerate(sdk, models, stallMs) {
  let last = Promise.resolve();

  return async function* generate(request, signal) {
    const turn = Promise.withResolvers();
    const previous = last;
    last = turn.promise;
    try {
      await previous;
      signal.throwIfAborted(); // abandoned while it waited
      yield* run(parameters(models.id("llm"), request), signal);
    } finally {
      turn.resolve();
    }
  };

  async function* run(params, signal) {
    const completion = sdk.completion(params);
    completion.final.catch(() => {}); // the events carry the same error
    const interrupted = Promise.withResolvers();
    interrupted.promise.catch(() => {});
    const abandon = () => interrupted.reject(signal.reason);
    const stall = () => interrupted.reject(new WorkerError("model_stalled", "The model stopped responding."));
    signal.addEventListener("abort", abandon);
    let timer = setTimeout(stall, stallMs);
    let running = true;
    const next = () =>
      completion.events.next().catch((error) => {
        running = false;
        throw translate(error);
      });
    try {
      for (;;) {
        const { done, value: event } = await Promise.race([next(), interrupted.promise]);
        clearTimeout(timer);
        timer = setTimeout(stall, stallMs);
        if (done) throw new Error("The model ended without a result.");
        if (event.type === "contentDelta") yield { type: "text", text: event.text };
        if (event.type === "completionDone") {
          running = false;
          if (["error", "cancelled"].includes(event.stopReason)) {
            throw translate(new Error(event.error?.message ?? `The model was stopped: ${event.stopReason}`));
          }
          yield { type: "done", stop_reason: event.stopReason === "length" ? "length" : "complete" };
          return;
        }
      }
    } finally {
      clearTimeout(timer);
      signal.removeEventListener("abort", abandon);
      // Not awaited: a runtime that hangs never replies.
      if (running) sdk.cancel({ requestId: completion.requestId }).catch(() => {});
    }
  }
}
