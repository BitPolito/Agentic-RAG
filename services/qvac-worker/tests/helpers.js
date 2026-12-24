/** A worker on a free port, over an SDK whose models are driven by the test. */
import assert from "node:assert/strict";
import { once } from "node:events";
import { request } from "node:http";

import { check } from "../src/contract.js";
import { createWorker } from "../src/server.js";

const realSetTimeout = setTimeout;
/** Lets the HTTP round trips and promise chains in progress finish. */
export const settle = () => new Promise((resolve) => realSetTimeout(resolve, 30));

/** Follows the SDK: cancel() ends the run, and the events end with completionDone or an error. */
export class FakeSdk {
  runs = [];
  embedded = [];
  loads = [];
  cancelled = [];
  embedError = null;
  modelLost = false;
  cancelWorks = true;
  /** Set to true to settle each load from the test. */
  slowLoads = false;

  loadModel(params) {
    const load = Promise.withResolvers();
    this.loads.push({ params, ...load });
    if (!this.slowLoads) load.resolve(`${params.modelType}-${this.loads.length}`);
    return load.promise;
  }

  async getLoadedModelInfo() {
    if (this.modelLost) throw new Error("no such model");
    return {};
  }

  async embed() {
    return { embedding: [1, 0], stats: { ctxSize: 512 } };
  }

  embedBatch({ inputs }) {
    this.embedded.push(inputs);
    const result = this.embedError
      ? Promise.reject(this.embedError)
      : (this.embedGate ?? Promise.resolve()).then(() => ({ embedding: inputs.map((text) => [text.length, 0.5]) }));
    return Object.assign(result, { requestId: `embed-${this.embedded.length}` });
  }

  completion(params) {
    const queue = [];
    let wake = () => {};
    const put = (item) => { queue.push(item); wake(); };
    const final = Promise.withResolvers();
    const run = {
      params,
      requestId: `run-${this.runs.length}`,
      final: final.promise,
      say: (text) => put({ type: "contentDelta", text }),
      think: (text) => put({ type: "thinkingDelta", text }),
      end: (stopReason = "eos") => { put({ type: "completionDone", stopReason }); put(null); final.resolve({}); },
      fail: (error) => { put(error); final.reject(error); },
      events: (async function* () {
        for (;;) {
          while (queue.length === 0) await new Promise((resolve) => (wake = resolve));
          const item = queue.shift();
          if (item === null) return;
          if (item instanceof Error) throw item;
          yield item;
        }
      })(),
    };
    if (params.generationParams.predict === 1) run.end("length"); // the warmup
    else this.runs.push(run);
    return run;
  }

  async cancel({ requestId }) {
    this.cancelled.push(requestId);
    if (!this.cancelWorks) return new Promise(() => {}); // a hung runtime never replies
    this.runs.find((run) => run.requestId === requestId)?.fail(new Error("cancelled"));
  }
}

export async function start(t, sdk = new FakeSdk(), settings = {}) {
  const worker = createWorker(sdk, {
    embedding: { modelSrc: "embedding.gguf" },
    llm: { modelSrc: "llm.gguf", contextTokens: 2048 },
    stallMs: 100_000,
    ...settings,
  });
  worker.listen(0, "127.0.0.1");
  await once(worker, "listening");
  t.after(async () => { worker.close(); worker.closeAllConnections(); await settle(); });
  await settle();

  /** Sends a request, records the answer and checks it against the contract. */
  async function call(path, body, { method = body === undefined ? "GET" : "POST", headers } = {}) {
    const seen = { status: null, text: "", done: false };
    const req = request({ port: worker.address().port, path, method, headers: { "Content-Type": "application/json", ...headers } }, (res) => {
      seen.status = res.statusCode;
      seen.type = res.headers["content-type"];
      res.on("data", (chunk) => (seen.text += chunk));
      res.on("end", () => (seen.done = true));
      res.on("error", () => {});
    });
    req.on("error", () => {});
    req.end(typeof body === "string" ? body : JSON.stringify(body));
    seen.leave = async () => { req.destroy(); await settle(); };
    Object.defineProperty(seen, "events", { get: () => seen.text.split("\n").filter(Boolean).map((line) => check("GenerateEvent", JSON.parse(line))) });
    Object.defineProperty(seen, "error", { get: () => check("ErrorResponse", JSON.parse(seen.text)).error });
    Object.defineProperty(seen, "answer", { get: () => seen.events.filter((e) => e.type === "text").map((e) => e.text).join("") });
    await settle();
    return seen;
  }
  return { sdk, call, generate: (more = {}) => call("/v1/generate", { messages: [{ role: "user", content: "Hi" }], ...more }) };
}

export const assertError = (seen, status, code) => {
  assert.deepEqual([seen.status, seen.error.code], [status, code]);
  assert.ok(seen.error.message);
};
