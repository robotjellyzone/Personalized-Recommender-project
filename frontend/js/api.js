const API_BASE = (
  globalThis.window?.PERSONALIZERECOMMENDER_API_BASE || "/api"
).replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, status, requestId = null, payload = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.requestId = requestId;
    this.payload = payload;
  }
}

export function createRequestId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `web-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function buildQuery(params = {}) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === "") continue;
    query.set(key, String(value));
  }
  const value = query.toString();
  return value ? `?${value}` : "";
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return response.json();
  }
  return response.text();
}

export async function apiRequest(path, options = {}) {
  const requestId = options.requestId || createRequestId();
  const headers = new Headers(options.headers || {});
  headers.set("X-Request-ID", requestId);
  if (options.body !== undefined && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response;
  try {
    response = await fetch(
      `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`,
      {
        ...options,
        headers,
        body:
          options.body === undefined ? undefined : JSON.stringify(options.body),
        signal: options.signal,
      },
    );
  } catch (error) {
    throw new ApiError(
      error instanceof Error
        ? error.message
        : "Unable to reach the PersonalizeRecommender API.",
      0,
      requestId,
    );
  }

  const payload = await parseResponse(response);
  const responseRequestId = response.headers.get("X-Request-ID") || requestId;
  if (!response.ok) {
    const detail =
      typeof payload === "object" && payload !== null
        ? payload.detail || payload.message || JSON.stringify(payload)
        : payload;
    throw new ApiError(
      String(detail || `Request failed (${response.status}).`),
      response.status,
      responseRequestId,
      payload,
    );
  }
  return {
    data: payload,
    requestId: responseRequestId,
    status: response.status,
  };
}

export const api = {
  health: () => apiRequest("/health"),
  readiness: () => apiRequest("/ready"),
  copilotHealth: () => apiRequest("/copilot/health"),
  recommendations: (userId, k = 8, exclude = "") =>
    apiRequest(
      `/recommendations/${encodeURIComponent(userId)}${buildQuery({ k, exclude })}`,
    ),
  profile: (userId) =>
    apiRequest(`/users/${encodeURIComponent(userId)}/profile`),
  newUser: (k = 8, exclude = []) =>
    apiRequest("/recommendations/cold-start/new-user", {
      method: "POST",
      body: { k, exclude },
    }),
  newArticle: (title, category, k = 8) =>
    apiRequest("/recommendations/cold-start/new-article", {
      method: "POST",
      body: { title, category, k },
    }),
  similar: (newsId, k = 8) =>
    apiRequest(
      `/recommendations/similar/${encodeURIComponent(newsId)}${buildQuery({ k })}`,
    ),
  interaction: (userId, newsId, eventType) =>
    apiRequest("/events/interactions", {
      method: "POST",
      body: { user_id: userId, news_id: newsId, event_type: eventType },
    }),
  copilot: (userId, question) =>
    apiRequest("/copilot", {
      method: "POST",
      body: { user_id: userId, question },
    }),
  metrics: async () => {
    const result = await apiRequest("/metrics");
    return result;
  },
};
