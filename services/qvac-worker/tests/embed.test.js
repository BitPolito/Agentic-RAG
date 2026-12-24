import assert from "node:assert/strict";
import { test } from "node:test";

import { check } from "../src/contract.js";
import { assertError, settle, start } from "./helpers.js";

test("one vector for each text, in order", async (t) => {
  const { call } = await start(t);
  const seen = await call("/v1/embed", { texts: ["a", "perché", "ccc"] });
  assert.equal(seen.status, 200);
  assert.deepEqual(check("EmbedResponse", JSON.parse(seen.text)).vectors, [[1, 0.5], [6, 0.5], [3, 0.5]]);
});

test("a text over the limit of the model has its own error", async (t) => {
  const { sdk, call } = await start(t);
  sdk.embedError = new Error("tokenizeInput: context overflow: number of tokens in prompt 0 (513) exceeds 512");
  assertError(await call("/v1/embed", { texts: ["long"] }), 400, "text_too_long");
});

test("the batch of a client that leaves is cancelled", async (t) => {
  const { sdk, call } = await start(t);
  sdk.embedGate = new Promise(() => {});
  const seen = await call("/v1/embed", { texts: ["a"] });
  await seen.leave();
  assert.deepEqual(sdk.cancelled, ["embed-1"]);

  sdk.embedGate = null;
  await call("/v1/embed", { texts: ["b"] });
  await settle();
  assert.equal(sdk.cancelled.length, 1, "a finished batch is not cancelled");
});

for (const [name, body, options, status, code] of [
  ["no texts", { texts: [] }, {}, 400, "invalid_request"],
  ["an empty text", { texts: [""] }, {}, 400, "invalid_request"],
  ["too many texts", { texts: Array(33).fill("a") }, {}, 400, "invalid_request"],
  ["an unknown field", { texts: ["a"], model: "x" }, {}, 400, "invalid_request"],
  ["no JSON", "{", {}, 400, "invalid_request"],
  ["another content type", { texts: ["a"] }, { headers: { "Content-Type": "text/plain" } }, 400, "invalid_request"],
  ["a body over 8 MiB", { texts: ["a".repeat(8 * 1024 * 1024)] }, {}, 413, "body_too_large"],
  ["another method", { texts: ["a"] }, { method: "PUT" }, 404, "not_found"],
]) {
  test(`refuses ${name}`, async (t) => {
    const { sdk, call } = await start(t);
    assertError(await call("/v1/embed", body, options), status, code);
    assert.equal(sdk.embedded.length, 0);
  });
}
