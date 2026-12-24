import assert from "node:assert/strict";
import { mock, test } from "node:test";

import { check } from "../src/contract.js";
import { assertError, FakeSdk, settle, start } from "./helpers.js";

const health = async (call) => {
  const seen = await call("/health");
  return [seen.status, check("Health", JSON.parse(seen.text)).models];
};

test("health gives the limits of the models that are ready", async (t) => {
  const { sdk, call } = await start(t);
  assert.deepEqual(await health(call), [200, {
    embedding: { status: "ready", dimension: 2, max_tokens: 512 },
    llm: { status: "ready", context_tokens: 2048 },
  }]);
  assert.deepEqual(sdk.loads.map(({ params }) => [params.modelSrc, params.modelType]), [
    ["embedding.gguf", "embeddings"],
    ["llm.gguf", "llamacpp-completion"],
  ]);
  assert.equal(sdk.loads[1].params.modelConfig.ctxSize, 2048);
});

test("each route waits only for its own model", async (t) => {
  const sdk = new FakeSdk();
  sdk.slowLoads = true;
  const { call, generate } = await start(t, sdk);
  assert.deepEqual(await health(call), [503, { embedding: { status: "loading" }, llm: { status: "loading" } }]);
  assertError(await call("/v1/embed", { texts: ["a"] }), 503, "model_loading");
  assertError(await generate(), 503, "model_loading");

  sdk.loads[0].resolve("embedding-1");
  await settle();
  assert.equal((await call("/v1/embed", { texts: ["a"] })).status, 200);
  assertError(await generate(), 503, "model_loading");
});

test("a failed load is reported and retried", async (t) => {
  mock.timers.enable({ apis: ["setTimeout"] });
  t.after(() => mock.timers.reset());
  t.mock.method(console, "error", () => {});
  const sdk = new FakeSdk();
  sdk.slowLoads = true;
  const { call } = await start(t, sdk);
  sdk.loads[0].reject(new Error("download interrupted"));
  await settle();
  assertError(await call("/v1/embed", { texts: ["a"] }), 503, "model_failed");
  assert.equal((await health(call))[0], 503);

  mock.timers.tick(30_000);
  await settle();
  sdk.loads[2].resolve("embedding-2");
  await settle();
  assert.equal((await call("/v1/embed", { texts: ["a"] })).status, 200);
});

test("without a language model the worker is healthy and says why it cannot generate", async (t) => {
  const { sdk, call, generate } = await start(t, new FakeSdk(), { llm: null });
  assert.deepEqual((await health(call))[1].llm, { status: "disabled" });
  assert.equal((await health(call))[0], 200);
  assertError(await generate(), 503, "llm_disabled");
  assert.equal(sdk.loads.length, 1);
});

test("a model that the runtime lost is loaded again", async (t) => {
  t.mock.method(console, "error", () => {});
  const { sdk, call } = await start(t);
  sdk.embedError = new Error("the runtime crashed");
  assertError(await call("/v1/embed", { texts: ["a"] }), 500, "internal");
  assert.equal(sdk.loads.length, 2, "the model is still loaded, so the error was of this request");

  // Both models are in the runtime that crashed.
  sdk.crash();
  await call("/v1/embed", { texts: ["a"] });
  sdk.embedError = null;
  await settle();
  assert.deepEqual(sdk.loads.slice(2).map(({ params }) => params.modelType).sort(), ["embeddings", "llamacpp-completion"]);
  assert.equal((await call("/v1/embed", { texts: ["a"] })).status, 200);
});

test("two failures at once load each model once", async (t) => {
  t.mock.method(console, "error", () => {});
  const { sdk, call, generate } = await start(t);
  sdk.embedGate = new Promise(() => {});
  await call("/v1/embed", { texts: ["a"] });
  await generate();
  sdk.slowLoads = true;
  sdk.crash();
  sdk.runs[0].fail(new Error("the runtime ended"));
  await settle();
  assert.equal(sdk.loads.length, 4);
  assert.deepEqual((await health(call))[1], { embedding: { status: "loading" }, llm: { status: "loading" } });
});

test("a batch that hangs restarts the runtime", async (t) => {
  mock.timers.enable({ apis: ["setTimeout"] });
  t.after(() => mock.timers.reset());
  t.mock.method(console, "error", () => {});
  const { sdk, call } = await start(t);
  sdk.embedGate = new Promise(() => {});
  const hung = await call("/v1/embed", { texts: ["a"] });
  sdk.embedGate = null;
  const queued = await call("/v1/embed", { texts: ["b"] });
  sdk.slowLoads = true;
  mock.timers.tick(100_000);
  await settle();
  assertError(hung, 500, "internal");
  assertError(queued, 503, "model_loading");
  assert.equal(sdk.closed, 1);
  assert.equal(sdk.loads.length, 4);
  sdk.loads.findLast(({ params }) => params.modelType === "embeddings").resolve("embedding-2");
  await settle();
  assert.equal((await call("/v1/embed", { texts: ["c"] })).status, 200);
});

test("names of this machine and addresses are accepted", async (t) => {
  const { call } = await start(t);
  for (const Host of ["localhost:3001", "127.0.0.1", "[::1]:3001", "192.168.1.5:3001"]) {
    assert.equal((await call("/health", undefined, { headers: { Host } })).status, 200);
  }
  assertError(await call("/health", undefined, { headers: { Host: "evil.example" } }), 400, "invalid_request");
});
