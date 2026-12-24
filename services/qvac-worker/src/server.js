/** The HTTP server of contract/openapi.json. */
import { createServer } from "node:http";
import { BlockList, isIP } from "node:net";

import { check } from "./contract.js";
import { createEmbed } from "./embed.js";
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

const LOOPBACK = new BlockList();
LOOPBACK.addSubnet("127.0.0.0", 8);
LOOPBACK.addAddress("::1", "ipv6");

/**
 * Refuses a web page whose site points its own name to this machine: the browser would let it read
 * the answers. An address in `Host` cannot come from such a page.
 */
function checkHost({ headers, socket }) {
  if (!LOOPBACK.check(socket.localAddress, isIP(socket.localAddress) === 6 ? "ipv6" : "ipv4")) return;
  const name = (headers.host ?? "").replace(/:\d+$/, "").replace(/^\[(.*)\]$/, "$1");
  if (name !== "localhost" && !isIP(name)) {
    throw new WorkerError("invalid_request", `Use localhost or an address to reach the worker, not ${name}.`);
  }
}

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
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

/**
 * Starts loading the models and returns the server, which is not listening yet.
 *
 * @param settings those of `Models`, and `stallMs`, how long a model may be silent
 */
export function createWorker(sdk, settings) {
  const models = new Models(sdk, settings);
  const embed = createEmbed(sdk, models, settings.stallMs);
  const generate = createGenerate(sdk, models, settings.stallMs);

  function errorOf(error) {
    if (error instanceof WorkerError) return { code: error.code, message: error.message };
    console.error("[qvac]", error);
    models.recover();
    return { code: "internal", message: error.message };
  }

  async function answer(res, request, signal) {
    models.id("llm"); // before the queue, while the status can still tell
    res.writeHead(200, { "Content-Type": "application/x-ndjson" });
    res.flushHeaders();
    const write = (event) => res.write(`${JSON.stringify(event)}\n`);
    const startTimer = () => setInterval(() => write({ type: "wait" }), WAIT_MS);
    let timer = startTimer();
    try {
      for await (const event of generate(request, signal)) {
        write(event);
        clearInterval(timer);
        timer = startTimer();
      }
    } catch (error) {
      if (!signal.aborted) write({ type: "error", error: errorOf(error) });
    } finally {
      clearInterval(timer);
      res.end();
    }
  }

  return createServer(async (req, res) => {
    const left = new AbortController();
    res.on("close", () => left.abort());
    try {
      checkHost(req);
      switch (`${req.method} ${req.url}`) {
        case "GET /health": {
          const health = { models: models.health() };
          const ready = Object.values(health.models).every(({ status }) => ["ready", "disabled"].includes(status));
          return send(res, ready ? 200 : 503, health);
        }
        case "POST /v1/embed": {
          const { texts } = await readRequest(req, "EmbedRequest");
          return send(res, 200, { vectors: await embed(texts, left.signal) });
        }
        case "POST /v1/generate":
          return await answer(res, await readRequest(req, "GenerateRequest"), left.signal);
        default:
          throw new WorkerError("not_found", `There is no ${req.method} ${req.url}.`);
      }
    } catch (error) {
      if (left.signal.aborted) return; // nobody is left to answer
      const body = errorOf(error);
      send(res, STATUS[body.code] ?? 500, { error: body });
    }
  });
}
