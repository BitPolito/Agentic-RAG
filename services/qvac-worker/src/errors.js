/** An error whose code is part of the contract. */
export class WorkerError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}
