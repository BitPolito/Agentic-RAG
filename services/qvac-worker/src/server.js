/** The HTTP server of contract/openapi.json. */
import { createServer } from "node:http";

import { check } from "./contract.js";
import { embed } from "./embed.js";
import { WorkerError } from "./errors.js";
import { createGenerate } from "./generate.js";
import { Models } from "./models.js";

const MAX_BODY_BYTES = 8 * 1024 * 1024;
const WAIT_MS = 15_000;
// Of the errors that can happen before the answer starts.
const STATUS = {
  invalid_request: 400,
  text_too_long: 400,
  not_found: 404,
  body_too_large: 413,
  llm_disabled: 503,
  model_loading: 503,
  model_failed: 503,
};

async function readRequest(req, schema) {
  // A web page cannot send this type to another site without asking first.
  if (!req.headers["content-type"]?.startsWith("application/json")) {
    throw new WorkerError("invalid_request", "The content type is not application/json.");
  }
  const chunks = [];
  let size = 0;
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) throw new WorkerError("body_too_large", `The body has over ${MAX_BODY_BYTES} bytes.`);
    chunks.push(chunk);
  }
  let body;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString());
  } catch (error) {
    throw new WorkerError("invalid_request", error.message);
  }
  return check(schema, body);
}

function send(res, status, body) {
  // The rest of a body that is too large is never read, so the connection cannot be used again.
  if (status === 413) res.setHeader("Connection", "close");
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

/**
 * Starts loading the models and returns the server, which is not listening yet.
 *
 * @param settings those of `Models`, and `stallMs` of `createGenerate`
 */
export function createWorker(sdk, settings) {
  const models = new Models(sdk, settings);
  const generate = createGenerate(sdk, models, settings.stallMs);

  function errorOf(error, model) {
    if (error instanceof WorkerError) return { code: error.code, message: error.message };
    console.error("[qvac]", error);
    models.recover(model);
    return { code: "internal", message: error.message };
  }

  async function answer(res, request, signal) {
    models.id("llm"); // before the queue, while the status can still tell
    res.writeHead(200, { "Content-Type": "application/x-ndjson" });
    res.flushHeaders();
    const write = (event) => res.write(`${JSON.stringify(event)}\n`);
    const timer = setInterval(() => write({ type: "wait" }), WAIT_MS);
    try {
      for await (const event of generate(request, signal)) {
        write(event);
        timer.refresh();
      }
    } catch (error) {
      if (!signal.aborted) write({ type: "error", error: errorOf(error, "llm") });
    } finally {
      clearInterval(timer);
      res.end();
    }
  }

  return createServer(async (req, res) => {
    const left = new AbortController();
    res.on("close", () => left.abort());
    try {
      switch (`${req.method} ${req.url}`) {
        case "GET /health": {
          const health = { models: models.health() };
          const ready = Object.values(health.models).every(({ status }) => ["ready", "disabled"].includes(status));
          return send(res, ready ? 200 : 503, health);
        }
        case "POST /v1/embed": {
          const { texts } = await readRequest(req, "EmbedRequest");
          return send(res, 200, { vectors: await embed(sdk, models.id("embedding"), texts, left.signal) });
        }
        case "POST /v1/generate":
          return await answer(res, await readRequest(req, "GenerateRequest"), left.signal);
        default:
          throw new WorkerError("not_found", `There is no ${req.method} ${req.url}.`);
      }
    } catch (error) {
      if (left.signal.aborted) return; // nobody is left to answer
      const body = errorOf(error, "embedding");
      send(res, STATUS[body.code] ?? 500, { error: body });
    }
  });
}
