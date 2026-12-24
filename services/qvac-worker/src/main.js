/** Starts the worker with the settings of the environment, listed in the README. */
import * as sdk from "@qvac/sdk";

import { createWorker } from "./server.js";

const { env } = process;
const host = env.QVAC_HOST ?? "127.0.0.1";
const port = Number(env.QVAC_PORT ?? 3001);

const worker = createWorker(sdk, {
  embedding: { modelSrc: env.QVAC_EMBEDDING_MODEL ?? sdk.GTE_LARGE_FP16 },
  llm: env.QVAC_LLM_ENABLED === "false" ? null : {
    modelSrc: env.QVAC_LLM_MODEL ?? sdk.QWEN3_4B_INST_Q4_K_M,
    contextTokens: Number(env.QVAC_LLM_CONTEXT ?? 8192),
  },
  stallMs: Number(env.QVAC_STALL_SECONDS ?? 600) * 1000,
});

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.once(signal, async () => {
    worker.close();
    await sdk.close();
    process.exit(0);
  });
}

worker.listen(port, host, () => console.log(`[qvac] listening on http://${host}:${port}, loading the models`));
