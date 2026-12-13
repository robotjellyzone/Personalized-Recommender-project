import test from "node:test";
import assert from "node:assert/strict";
import {
  apiRequest,
  buildQuery,
  createRequestId,
  ApiError,
} from "../js/api.js";

test("buildQuery omits empty values and encodes remaining parameters", () => {
  assert.equal(
    buildQuery({ k: 8, exclude: "", user: "u 1", none: null }),
    "?k=8&user=u+1",
  );
  assert.equal(buildQuery({}), "");
});

test("createRequestId returns a non-empty identifier", () => {
  assert.ok(createRequestId().length > 5);
});

test("apiRequest sends request id and parses JSON success payload", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
  let captured;
  globalThis.fetch = async (url, options) => {
    captured = { url, options };
    return new Response(JSON.stringify({ status: "ok" }), {
      status: 200,
      headers: {
        "Content-Type": "application/json",
        "X-Request-ID": "backend-trace",
      },
    });
  };
  const result = await apiRequest("/health", { requestId: "frontend-trace" });
  assert.equal(captured.url, "/api/health");
  assert.equal(captured.options.headers.get("X-Request-ID"), "frontend-trace");
  assert.deepEqual(result.data, { status: "ok" });
  assert.equal(result.requestId, "backend-trace");
});

test("apiRequest serializes JSON bodies", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
  let captured;
  globalThis.fetch = async (_url, options) => {
    captured = options;
    return new Response(JSON.stringify({ accepted: true }), {
      status: 202,
      headers: { "Content-Type": "application/json" },
    });
  };
  await apiRequest("/events/interactions", {
    method: "POST",
    body: { event_type: "click" },
  });
  assert.equal(captured.headers.get("Content-Type"), "application/json");
  assert.deepEqual(JSON.parse(captured.body), { event_type: "click" });
});

test("apiRequest throws ApiError with status and detail on backend errors", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ detail: "Kafka is unavailable" }), {
      status: 503,
      headers: {
        "Content-Type": "application/json",
        "X-Request-ID": "trace-503",
      },
    });
  await assert.rejects(
    () => apiRequest("/events/interactions"),
    (error) =>
      error instanceof ApiError &&
      error.status === 503 &&
      error.message === "Kafka is unavailable" &&
      error.requestId === "trace-503",
  );
});

test("apiRequest turns connection failures into ApiError with status zero", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
  globalThis.fetch = async () => {
    throw new Error("network down");
  };
  await assert.rejects(
    () => apiRequest("/health"),
    (error) =>
      error instanceof ApiError &&
      error.status === 0 &&
      error.message === "network down",
  );
});
