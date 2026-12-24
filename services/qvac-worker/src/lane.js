/** Returns a function that waits for its turn, in order of arrival, and gives the function that ends it. */
export function createLane() {
  let last = Promise.resolve();
  return async function enter(signal) {
    const { promise, resolve: leave } = Promise.withResolvers();
    const previous = last;
    last = promise;
    await previous;
    if (signal.aborted) leave(); // abandoned while it waited
    signal.throwIfAborted();
    return leave;
  };
}
