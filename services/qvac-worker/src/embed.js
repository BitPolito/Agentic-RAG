/** Embeds the texts of one request. Aborting the signal cancels them. */
import { WorkerError } from "./errors.js";

export async function embed(sdk, modelId, texts, signal) {
  const run = sdk.embedBatch({ modelId, inputs: texts });
  const stop = () => sdk.cancel({ requestId: run.requestId }).catch(() => {});
  signal.addEventListener("abort", stop);
  try {
    return (await run).embedding;
  } catch (error) {
    if (error.message.includes("context overflow")) throw new WorkerError("text_too_long", error.message);
    throw error;
  } finally {
    signal.removeEventListener("abort", stop);
  }
}
