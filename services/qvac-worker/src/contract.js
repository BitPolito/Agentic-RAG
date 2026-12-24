/** Checks values against the schemas of contract/openapi.json. */
import { readFileSync } from "node:fs";
import Ajv from "ajv/dist/2020.js";

import { WorkerError } from "./errors.js";

const contract = JSON.parse(readFileSync(new URL("../contract/openapi.json", import.meta.url), "utf8"));
// Not strict: an OpenAPI document has keywords that are not of JSON Schema.
const ajv = new Ajv({ strict: false, useDefaults: true }).addSchema(contract, "contract");

/** Returns the value with the defaults of its schema, or throws `invalid_request`. */
export function check(schema, value) {
  const validate = ajv.getSchema(`contract#/components/schemas/${schema}`);
  if (!validate(value)) throw new WorkerError("invalid_request", ajv.errorsText(validate.errors, { dataVar: schema }));
  return value;
}
