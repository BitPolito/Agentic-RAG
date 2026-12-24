/** Loads the models, and says which of them can be used. */
import { WorkerError } from "./errors.js";

const RETRY_MS = 30_000;
const LABELS = { embedding: "embedding", llm: "language" };

export class Models {
  #sdk;
  #loaders;
  #states;

  /** @param settings `embedding: { modelSrc }` and `llm: { modelSrc, contextTokens }`, or null to run without it */
  constructor(sdk, { embedding, llm }) {
    this.#sdk = sdk;
    this.#loaders = { embedding: () => this.#loadEmbedding(embedding), llm: () => this.#loadLlm(llm) };
    this.#states = { llm: { status: "disabled" } };
    this.#load("embedding");
    if (llm) this.#load("llm");
  }

  health() {
    const { embedding, llm } = this.#states;
    return { embedding: { status: embedding.status, ...embedding.limits }, llm: { status: llm.status, ...llm.limits } };
  }

  /** Returns the id of a model that is ready, or throws the reason why it is not. */
  id(name) {
    const { status, id } = this.#states[name];
    if (status === "ready") return id;
    if (status === "disabled") throw new WorkerError("llm_disabled", "The worker runs without a language model.");
    if (status === "failed") {
      throw new WorkerError("model_failed", `The ${LABELS[name]} model failed to load, see the log of the worker.`);
    }
    throw new WorkerError("model_loading", `The ${LABELS[name]} model is still loading.`);
  }

  /** Loads again the models that the runtime lost, for example because it crashed. */
  recover() {
    for (const name of this.#ready()) this.#recover(name);
  }

  async #recover(name) {
    const state = this.#states[name];
    try {
      await this.#sdk.getLoadedModelInfo({ modelId: state.id });
    } catch {
      if (this.#states[name] === state) await this.#load(name);
    }
  }

  /** Ends the runtime, with everything that runs in it, and loads the models again. */
  async restart() {
    const names = this.#ready();
    console.error("[qvac] the runtime does not respond, restarting it");
    for (const name of names) this.#states[name] = { status: "loading" };
    await this.#sdk.close().catch((error) => console.error("[qvac] closing the runtime failed:", error));
    for (const name of names) this.#load(name);
  }

  #ready() {
    return Object.keys(this.#states).filter((name) => this.#states[name].status === "ready");
  }

  /** Never rejects: a failed load, often an interrupted download, is reported and tried again. */
  async #load(name) {
    this.#states[name] = { status: "loading" };
    for (;;) {
      try {
        this.#states[name] = { status: "ready", ...(await this.#loaders[name]()) };
        console.log(`[qvac] the ${LABELS[name]} model is ready`);
        return;
      } catch (error) {
        this.#states[name] = { status: "failed" };
        console.error(`[qvac] loading the ${LABELS[name]} model failed, next try in ${RETRY_MS / 1000} s:`, error.message);
        await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
      }
    }
  }

  // Both models run once here. The first run is slow, and a model that cannot run is not ready.

  async #loadEmbedding({ modelSrc }) {
    const id = await this.#sdk.loadModel({ modelSrc, modelType: "embeddings" });
    const { embedding, stats } = await this.#sdk.embed({ modelId: id, text: "warmup" });
    return { id, limits: { dimension: embedding.length, max_tokens: stats.ctxSize } };
  }

  async #loadLlm({ modelSrc, contextTokens }) {
    const id = await this.#sdk.loadModel({
      modelSrc,
      modelType: "llamacpp-completion",
      modelConfig: { ctxSize: contextTokens },
    });
    await this.#sdk.completion({
      modelId: id,
      history: [{ role: "user", content: "Hi" }],
      stream: true,
      generationParams: { predict: 1 },
    }).final;
    return { id, limits: { context_tokens: contextTokens } };
  }
}
