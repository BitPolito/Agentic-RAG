/** Embeds one request at a time: the SDK refuses a batch while another one runs. */
import { WorkerError } from "./errors.js";
import { createLane } from "./lane.js";

/** Returns a function that embeds texts. Aborting the signal cancels them. */
export function createEmbed(sdk, models, stallMs) {
  const enter = createLane();

  return async function embed(texts, signal) {
    const leave = await enter(signal);
    let timer;
    let stop;
    try {
      const run = sdk.embedBatch({ modelId: models.id("embedding"), inputs: texts });
      timer = setTimeout(() => models.restart(), stallMs); // this also ends the run
      stop = () => sdk.cancel({ requestId: run.requestId }).catch(() => {});
      signal.addEventListener("abort", stop);
      return (await run).embedding;
    } catch (error) {
      if (error.message.includes("context overflow")) throw new WorkerError("text_too_long", error.message);
      throw error;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener("abort", stop);
      leave();
    }
  };
}
