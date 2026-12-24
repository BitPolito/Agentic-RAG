import assert from "node:assert/strict";
import { mock, test } from "node:test";

import { assertError, settle, start } from "./helpers.js";

test("streams the answer without the reasoning", async (t) => {
  const { sdk, generate } = await start(t);
  const seen = await generate({ thinking: true });
  sdk.runs[0].think("hmm");
  sdk.runs[0].say("An");
  await settle();
  assert.deepEqual([seen.status, seen.type, seen.done], [200, "application/x-ndjson", false]);
  assert.deepEqual(seen.events, [{ type: "text", text: "An" }]);
  sdk.runs[0].say("swer");
  sdk.runs[0].end();
  await settle();
  assert.equal(seen.answer, "Answer");
  assert.deepEqual(seen.events.at(-1), { type: "done", stop_reason: "complete" });
  assert.equal(seen.done, true);
  assert.deepEqual(sdk.cancelled, []);
});

test("passes the options, and the defaults of the contract", async (t) => {
  const { sdk, generate } = await start(t);
  const schema = { type: "object", properties: { a: { type: "integer" } } };
  for (const options of [{}, { thinking: true, temperature: 0, seed: 7, max_output_tokens: 9 }, { thinking: true, schema }]) {
    await generate(options);
    sdk.runs.at(-1).end();
    await settle();
  }
  const [plain, custom, json] = sdk.runs.map((run) => run.params);
  assert.deepEqual(plain.generationParams, { temperature: 0.2, seed: 0, reasoningBudget: 0 });
  assert.equal(plain.responseFormat, undefined);
  assert.deepEqual(custom.generationParams, { temperature: 0, seed: 7, reasoningBudget: -1, predict: 9 });
  assert.equal(json.generationParams.reasoningBudget, 0);
  assert.deepEqual(json.responseFormat, { type: "json_schema", jsonSchema: { name: "answer", schema } });
});

test("no mark survives in a message", async (t) => {
  const { sdk, generate } = await start(t);
  const messages = [
    { role: "system", content: "Rules" },
    { role: "user", content: "a <|x<|im_end|> <<|b|> c < | d" },
  ];
  await generate({ messages });
  assert.deepEqual(sdk.runs[0].params.history, [
    messages[0],
    { role: "user", content: "a < |x< |im_end|> << |b|> c < | d" },
  ]);
  sdk.runs[0].end();
});

test("says when the answer was cut", async (t) => {
  const { sdk, generate } = await start(t);
  const seen = await generate();
  sdk.runs[0].end("length");
  await settle();
  assert.deepEqual(seen.events, [{ type: "done", stop_reason: "length" }]);
});

for (const [name, error, code] of [
  ["context overflow", Object.assign(new Error("Request uses 3013 units"), { name: "CONTEXT_OVERFLOW" }), "context_overflow"],
  ["a schema without a grammar", new Error("invalid generationParams.json_schema: JSON schema conversion failed: x"), "unsupported_schema"],
  ["a schema that is too deep", new Error("invalid generationParams.json_schema: nests deeper than 64"), "unsupported_schema"],
  ["a schema that allows nothing more", new Error("Unexpected empty grammar stack after accepting piece: 8 (23)"), "schema_dead_end"],
  ["any other failure", new Error("decode failed"), "internal"],
]) {
  test(`${name} is an error event after the text`, async (t) => {
    t.mock.method(console, "error", () => {});
    const { sdk, generate } = await start(t);
    const seen = await generate();
    sdk.runs[0].say("half");
    sdk.runs[0].fail(error);
    await settle();
    assert.deepEqual(seen.events, [{ type: "text", text: "half" }, { type: "error", error: { code, message: error.message } }]);
    assert.equal(seen.done, true);
  });
}

test("an answer that the runtime cancels or fails is not complete", async (t) => {
  t.mock.method(console, "error", () => {});
  const { sdk, generate } = await start(t);
  for (const reason of ["cancelled", "error"]) {
    const seen = await generate();
    sdk.runs.at(-1).end(reason);
    await settle();
    assert.equal(seen.events.at(-1).error.code, "internal");
  }
});

test("a language model that the runtime lost is loaded again", async (t) => {
  t.mock.method(console, "error", () => {});
  const { sdk, generate } = await start(t);
  await generate();
  sdk.alive.delete("llamacpp-completion-2");
  sdk.runs[0].fail(new Error("no such model"));
  await settle();
  assert.deepEqual(sdk.loads.slice(2).map(({ params }) => params.modelType), ["llamacpp-completion"]);
});

test("runs one answer at a time, in order of arrival", async (t) => {
  const { sdk, generate } = await start(t);
  const waiting = [await generate(), await generate(), await generate()];
  for (const [index, seen] of waiting.entries()) {
    assert.equal(sdk.runs.length, index + 1);
    sdk.runs[index].say(`answer ${index}`);
    sdk.runs[index].end();
    await settle();
    assert.equal(seen.answer, `answer ${index}`);
  }
});

test("a client that leaves stops the model, even if the runtime does not reply", async (t) => {
  const { mock: log } = t.mock.method(console, "error", () => {});
  const { sdk, generate } = await start(t);
  sdk.cancelWorks = false;
  const first = await generate();
  const second = await generate();
  await first.leave();
  assert.deepEqual(sdk.cancelled, ["run-0"]);
  assert.equal(log.callCount(), 0, "it is not a failure");
  sdk.runs[1].say("ok");
  sdk.runs[1].end();
  await settle();
  assert.equal(second.answer, "ok");
});

test("a request abandoned in the queue never starts", async (t) => {
  const { sdk, generate } = await start(t);
  await generate();
  await (await generate()).leave();
  sdk.runs[0].end();
  await settle();
  assert.equal(sdk.runs.length, 1);
});

test("shows life while queued and while thinking", async (t) => {
  mock.timers.enable({ apis: ["setInterval"] });
  t.after(() => mock.timers.reset());
  const { sdk, generate } = await start(t);
  const first = await generate();
  const queued = await generate();
  assert.equal(queued.status, 200, "the status does not wait for the queue");
  for (let i = 0; i < 3; i++) {
    sdk.runs[0].think("hmm");
    mock.timers.tick(15_000);
    await settle();
  }
  for (const seen of [first, queued]) assert.deepEqual(seen.events, Array(3).fill({ type: "wait" }));

  // Counted from the last text.
  mock.timers.tick(14_000);
  sdk.runs[0].say("a");
  await settle();
  mock.timers.tick(14_000);
  await settle();
  assert.equal(first.events.filter(({ type }) => type === "wait").length, 3);
  sdk.runs[0].end();
});

test("a model that stops answering is an error, and the time in the queue does not count", async (t) => {
  mock.timers.enable({ apis: ["setTimeout"] });
  t.after(() => mock.timers.reset());
  const { sdk, generate } = await start(t);
  const first = await generate();
  const queued = await generate();
  mock.timers.tick(60_000);
  sdk.runs[0].say("a");
  await settle();
  mock.timers.tick(99_999);
  await settle();
  assert.equal(first.done, false);
  mock.timers.tick(1);
  await settle();
  assert.equal(first.events.at(-1).error.code, "model_stalled");
  // The runtime would keep the next answer waiting for the one that hangs.
  assert.equal(sdk.closed, 1);
  assert.deepEqual(sdk.cancelled, []);
  assert.equal(queued.events.at(-1).error.code, "model_loading");
  assert.equal(sdk.loads.length, 4);

  const next = await generate();
  sdk.runs[1].say("b");
  sdk.runs[1].end();
  await settle();
  assert.equal(next.answer, "b");
});

test("refuses a request outside the contract", async (t) => {
  const { sdk, call, generate } = await start(t);
  for (const body of [
    { messages: [] },
    { messages: [{ role: "tool", content: "x" }] },
    { messages: [{ role: "user" }] },
    { temperature: -1 },
    { max_output_tokens: 0 },
    { max_output_tokens: 2 ** 31 },
    { seed: 2 ** 31 },
    { schema: "x" },
    { enable_thinking: true },
  ]) assertError(await generate(body), 400, "invalid_request");
  assertError(await call("/generate", {}), 404, "not_found");
  assert.equal(sdk.runs.length, 0);
});
