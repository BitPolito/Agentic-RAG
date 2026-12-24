/** A worker on a free port, over an SDK whose models are driven by the test. */
import assert from "node:assert/strict";
import { once } from "node:events";
import { request } from "node:http";

import { check } from "../src/contract.js";
import { createWorker } from "../src/server.js";

const realSetTimeout = setTimeout;
/** Lets the HTTP round trips and promise chains in progress finish. */
export const settle = () => new Promise((resolve) => realSetTimeout(resolve, 30));

/**
 * Follows the SDK: cancel() ends the run, the events end with completionDone or an error, a second
 * batch of embeddings is refused, and close() ends the runtime with everything in it.
 */
export class FakeSdk {
  runs = [];
  embedded = [];
  loads = [];
  cancelled = [];
  embedError = null;
  closed = 0;
  /** The models that the runtime still has, by id. */
  alive = new Set();
  cancelWorks = true;
  /** Set to true to settle each load from the test. */
  slowLoads = false;

  loadModel(params) {
    const load = Promise.withResolvers();
    this.loads.push({ params, ...load });
    if (!this.slowLoads) load.resolve(`${params.modelType}-${this.loads.length}`);
    return load.promise.then((id) => { this.alive.add(id); return id; });
  }

  async getLoadedModelInfo({ modelId }) {
    if (!this.alive.has(modelId)) throw new Error("no such model");
    return {};
  }

  async embed() {
    return { embedding: [1, 0], stats: { ctxSize: 512 } };
  }

  embedBatch({ modelId, inputs }) {
    if (this.batch) return Promise.reject(new Error("the model is busy"));
    if (!this.alive.has(modelId)) return Promise.reject(new Error("no such model"));
    this.embedded.push(inputs);
    const requestId = `embed-${this.embedded.length}`;
    const stopped = Promise.withResolvers();
    this.batch = { requestId, fail: stopped.reject };
    const result = this.embedError
      ? Promise.reject(this.embedError)
      : Promise.race([stopped.promise, this.embedGate]).then(() => ({ embedding: inputs.map((text) => [text.length, 0.5]) }));
    return Object.assign(result.finally(() => (this.batch = null)), { requestId });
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
    [...this.runs, this.batch].find((run) => run?.requestId === requestId)?.fail(new Error("cancelled"));
  }

  crash() {
    this.alive.clear();
    this.batch?.fail(new Error("the runtime ended"));
  }

  async close() {
    this.closed++;
    this.crash();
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
