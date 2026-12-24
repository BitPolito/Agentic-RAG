/**
 * The whole worker as its own process, with real models. Runs when these variables are set to
 * the paths of two GGUF files: QVAC_EMBEDDING_MODEL and QVAC_LLM_MODEL.
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { after, before, describe, it } from "node:test";

import { check } from "../src/contract.js";

const { QVAC_EMBEDDING_MODEL, QVAC_LLM_MODEL } = process.env;
const PORT = 3917;
const base = `http://127.0.0.1:${PORT}`;

const post = (path, body, signal) =>
  fetch(base + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });

async function generate(body) {
  const response = await post("/v1/generate", { temperature: 0, ...body });
  assert.equal(response.status, 200);
  const events = (await response.text()).trim().split("\n").map((line) => check("GenerateEvent", JSON.parse(line)));
  const text = events.filter((event) => event.type === "text").map((event) => event.text).join("");
  return { text, last: events.at(-1) };
}
const say = (content, more) => generate({ messages: [{ role: "user", content }], ...more });
const answer = (properties) => ({ type: "object", properties: { answer: properties }, required: ["answer"] });

describe("with real models", { skip: !(QVAC_EMBEDDING_MODEL && QVAC_LLM_MODEL), timeout: 300_000 }, () => {
  let worker;
  let health;

  before(async () => {
    worker = spawn(process.execPath, ["src/main.js"], {
      cwd: new URL("..", import.meta.url),
      env: { ...process.env, QVAC_PORT: String(PORT), QVAC_LLM_CONTEXT: "2048" },
      stdio: "inherit",
    });
    for (;;) {
      assert.equal(worker.exitCode, null, "the worker ended while loading");
      const response = await fetch(`${base}/health`).catch(() => null);
      if (response) health = check("Health", await response.json()).models;
      if (response?.status === 200) return;
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  });

  after(async () => {
    const ended = new Promise((resolve) => worker.once("exit", resolve));
    worker.kill("SIGTERM");
    assert.equal(await ended, 0, "the worker stops cleanly");
  });

  it("embeds each text as if it were alone", async () => {
    const texts = ["A private key signs transactions.", "Una frase è qui."];
    const embed = async (some) => check("EmbedResponse", await (await post("/v1/embed", { texts: some })).json()).vectors;
    const together = await embed(texts);
    for (const [index, text] of texts.entries()) {
      const [alone] = await embed([text]);
      assert.equal(alone.length, health.embedding.dimension);
      assert.ok(alone.every((value, i) => Math.abs(value - together[index][i]) < 1e-3));
    }
  });

  it("refuses a text over the declared limit, and accepts one at the limit", async () => {
    const words = health.embedding.max_tokens - 2; // the tokenizer adds one token at each end
    assert.equal((await post("/v1/embed", { texts: ["cat ".repeat(words)] })).status, 200);
    const refused = await post("/v1/embed", { texts: ["cat", "cat ".repeat(words + 1)] });
    assert.equal(refused.status, 400);
    assert.equal(check("ErrorResponse", await refused.json()).error.code, "text_too_long");
  });

  it("embeds for many clients at once, also right after one leaves", async () => {
    const texts = Array(32).fill("A private key signs transactions. ".repeat(20));
    const left = new AbortController();
    const abandoned = post("/v1/embed", { texts }, left.signal).catch(() => {});
    await new Promise((resolve) => setTimeout(resolve, 300));
    left.abort();
    await abandoned;
    const answers = await Promise.all(["a", "b", "c", "d"].map((text) => post("/v1/embed", { texts: [text] })));
    assert.deepEqual(answers.map(({ status }) => status), [200, 200, 200, 200]);
  });

  it("answers, reasons without showing it, and stops at the limit", async () => {
    assert.deepEqual((await say("Say hello.")).last, { type: "done", stop_reason: "complete" });
    const reasoned = await say("What is 3+4?", { thinking: true });
    assert.ok(reasoned.text.trim());
    assert.doesNotMatch(reasoned.text, /think>/);
    assert.equal((await say("Count to one hundred.", { max_output_tokens: 5 })).last.stop_reason, "length");
  });

  it("follows a schema, and names each way in which it cannot", async () => {
    const { text } = await say("How old is a child in primary school?", { schema: answer({ type: "integer", minimum: 6, maximum: 11 }) });
    assert.ok(Number.isInteger(JSON.parse(text).answer));
    assert.equal((await say("Hi", { schema: answer({ type: "banana" }) })).last.error.code, "unsupported_schema");
    let deep = { type: "string" };
    for (let i = 0; i < 2000; i++) deep = { type: "array", items: deep };
    assert.equal((await say("Hi", { schema: answer(deep) })).last.error.code, "unsupported_schema");
    const stuck = await say("Hi", { schema: answer({ type: "integer", minimum: 1, maximum: 0 }) });
    assert.equal(stuck.last.error.code, "schema_dead_end");
    assert.match(stuck.text, /answer/);
    assert.equal((await say("cat ".repeat(3000))).last.error.code, "context_overflow");
  });

  it("is free again as soon as a client leaves", async () => {
    const left = new AbortController();
    const response = await post("/v1/generate", { messages: [{ role: "user", content: "Write a very long story." }] }, left.signal);
    await response.body.getReader().read();
    left.abort();
    const start = performance.now();
    await say("Say hello.", { max_output_tokens: 5 });
    assert.ok(performance.now() - start < 10_000);
  });
});
