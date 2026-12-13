import { api, ApiError } from "./api.js";
import { escapeHtml, icon, toast } from "./ui.js";
import {
  articleCards,
  discoverView,
  newUserView,
  articleLabView,
  similarView,
  copilotView,
  systemView,
} from "./views.js";

const page = document.querySelector("#page-container");
const sectionTitle = document.querySelector("#topbar-section");
const state = {
  route: location.hash.replace(/^#/, "") || "discover",
  userId: "",
  topK: 8,
  similarNewsId: "",
  lastRecommendations: null,
  lastColdUser: null,
  lastNewArticle: null,
  lastSimilar: null,
  lastRequestId: "",
  lastRequestAt: "",
  health: null,
  readiness: null,
  copilotHealth: null,
  metricsText: "",
  statusCheckedAt: "",
  chatMessages: [],
  profile: null,
};

const routeLabels = {
  discover: "Discover",
  "new-user": "New audience",
  "article-lab": "Article studio",
  similar: "Similar stories",
  copilot: "AI copilot",
  system: "System health",
};

function setButtonLoading(button, loading, label = "Working…") {
  if (!button) return;
  if (loading) {
    button.dataset.originalHtml = button.innerHTML;
    button.disabled = true;
    button.innerHTML = `<span class="spinner"></span>${label}`;
  } else {
    button.disabled = false;
    if (button.dataset.originalHtml)
      button.innerHTML = button.dataset.originalHtml;
  }
}

function setRequestMetadata(result) {
  if (!result) return;
  state.lastRequestId = result.requestId || "";
  state.lastRequestAt = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}

function render() {
  const renderer =
    {
      discover: discoverView,
      "new-user": newUserView,
      "article-lab": articleLabView,
      similar: similarView,
      copilot: copilotView,
      system: systemView,
    }[state.route] || discoverView;
  sectionTitle.textContent = routeLabels[state.route] || "Discover";
  document.querySelectorAll("[data-route]").forEach((button) => {
    button.classList.toggle("active", button.dataset.route === state.route);
    if (button.dataset.route === state.route)
      button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  page.innerHTML = renderer(state);
  bindPageEvents();
  scrollChatToBottom();
}

function navigate(route) {
  if (!routeLabels[route]) return;
  state.route = route;
  if (location.hash !== `#${route}`)
    history.replaceState(null, "", `#${route}`);
  render();
}

async function runWithButton(button, callback, label) {
  setButtonLoading(button, true, label);
  try {
    await callback();
  } catch (error) {
    showError(error);
  } finally {
    setButtonLoading(button, false);
  }
}

function showError(error) {
  if (error instanceof ApiError) {
    const detail = error.requestId
      ? `HTTP ${error.status || "network"} · Request ${error.requestId}`
      : `HTTP ${error.status || "network"}`;
    toast(
      error.status === 0
        ? "API connection failed"
        : "Request could not be completed",
      "error",
      `${error.message} · ${detail}`,
    );
  } else {
    toast(
      "Something went wrong",
      "error",
      error instanceof Error ? error.message : String(error),
    );
  }
}

function handleProfile() {
  if (!state.userId.trim()) return;
  api
    .profile(state.userId.trim())
    .then(({ data, requestId }) => {
      setRequestMetadata({ requestId });
      state.profile = data;
      openProfileDrawer(data);
    })
    .catch(showError);
}

function openProfileDrawer(profile) {
  const overlay = document.querySelector("#overlay-root");
  const history = Array.isArray(profile.history) ? profile.history : [];
  overlay.innerHTML = `<div class="drawer-backdrop" data-close-drawer></div><aside class="profile-drawer" role="dialog" aria-modal="true" aria-label="User profile"><div class="drawer-header"><div><span class="eyebrow">USER PROFILE</span><h2>${escapeHtml(profile.user_id || state.userId)}</h2></div><button class="icon-button" data-close-drawer aria-label="Close profile">${icon("x", 18)}</button></div><div class="profile-state ${profile.known_user ? "known" : "unknown"}"><span class="status-dot ${profile.known_user ? "status-online" : "status-checking"}"></span>${profile.known_user ? "Known user · personalized retrieval" : "New user · cold-start route"}</div><div class="profile-stat-grid"><div><small>HISTORY ITEMS</small><strong>${Number(profile.history_count || history.length)}</strong></div><div><small>RETRIEVAL MODE</small><strong>${escapeHtml(profile.retrieval_mode || "cold start")}</strong></div></div><div class="drawer-section"><span class="eyebrow">RECENT ARTICLE IDS</span>${
    history.length
      ? `<div class="history-list">${history
          .slice()
          .reverse()
          .map(
            (id, i) =>
              `<div><span>${String(i + 1).padStart(2, "0")}</span><code>${escapeHtml(id)}</code></div>`,
          )
          .join("")}</div>`
      : `<p class="muted-copy">No historical article interactions are available for this user.</p>`
  }</div></aside>`;
  overlay.querySelectorAll("[data-close-drawer]").forEach((el) =>
    el.addEventListener("click", () => {
      overlay.innerHTML = "";
    }),
  );
}

function bindPageEvents() {
  document
    .querySelector("#discover-form")
    ?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const data = new FormData(form);
      const button = form.querySelector("button[type=submit]");
      await runWithButton(
        button,
        async () => {
          state.userId = String(data.get("user_id")).trim();
          state.topK = Number(data.get("k"));
          const result = await api.recommendations(state.userId, state.topK);
          setRequestMetadata(result);
          state.lastRecommendations = result.data;
          render();
          toast(
            "Personalized feed is ready",
            "success",
            `${result.data.count} recommendations · ${result.data.mode}`,
          );
        },
        "Retrieving feed…",
      );
    });

  document
    .querySelector("#profile-button")
    ?.addEventListener("click", handleProfile);

  document
    .querySelector("#new-user-form")
    ?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const data = new FormData(form);
      const button = form.querySelector("button[type=submit]");
      await runWithButton(
        button,
        async () => {
          state.topK = Number(data.get("k"));
          state.userId =
            String(data.get("visitor_id") || "").trim() ||
            `visitor_${Date.now()}`;
          const exclude = String(data.get("exclude") || "")
            .split(",")
            .map((x) => x.trim())
            .filter(Boolean);
          const result = await api.newUser(state.topK, exclude);
          setRequestMetadata(result);
          state.lastColdUser = result.data;
          render();
          toast(
            "Starter feed created",
            "success",
            `${result.data.count} stories · popularity + exploration`,
          );
        },
        "Building starter feed…",
      );
    });

  document
    .querySelector("#new-article-form")
    ?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const data = new FormData(form);
      const title = String(data.get("title") || "").trim();
      const category = String(data.get("category") || "").trim();
      state.topK = Number(data.get("k"));
      const button = form.querySelector("button[type=submit]");
      await runWithButton(
        button,
        async () => {
          const result = await api.newArticle(title, category, state.topK);
          setRequestMetadata(result);
          state.lastNewArticle = result.data;
          render();
          toast(
            "Content neighbors retrieved",
            "success",
            `${result.data.count} related stories`,
          );
        },
        "Embedding article…",
      );
    });

  document
    .querySelector("#similar-form")
    ?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const data = new FormData(form);
      state.similarNewsId = String(data.get("news_id")).trim();
      state.topK = Number(data.get("k"));
      const button = form.querySelector("button[type=submit]");
      await runWithButton(
        button,
        async () => {
          const result = await api.similar(state.similarNewsId, state.topK);
          setRequestMetadata(result);
          state.lastSimilar = result.data;
          render();
          toast(
            "Similar stories found",
            "success",
            `${result.data.count} content neighbors`,
          );
        },
        "Searching content index…",
      );
    });

  document
    .querySelector("#copilot-form")
    ?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const data = new FormData(form);
      const userId = String(data.get("user_id")).trim();
      const question = String(data.get("question")).trim();
      if (!userId || !question) return;
      state.userId = userId;
      state.chatMessages.push({ role: "user", text: question });
      render();
      const button = document.querySelector(
        "#copilot-form button[type=submit]",
      );
      const questionInput = document.querySelector(
        '#copilot-form textarea[name="question"]',
      );
      if (questionInput) questionInput.disabled = true;
      setButtonLoading(button, true, "Thinking…");
      try {
        const result = await api.copilot(userId, question);
        setRequestMetadata(result);
        const response = result.data;
        state.chatMessages.push({
          role: "assistant",
          text: response.answer || "No answer returned.",
          provider: response.provider || "unknown",
          sources: response.sources || [],
        });
        render();
        toast(
          "Copilot response received",
          "success",
          `Provider · ${response.provider || "unknown"}`,
        );
      } catch (error) {
        state.chatMessages.pop();
        render();
        showError(error);
      }
    });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = document.querySelector(
        '#copilot-form textarea[name="question"]',
      );
      if (input) {
        input.value = button.dataset.prompt;
        input.focus();
      }
    });
  });

  document.querySelectorAll("[data-action='similar']").forEach((button) => {
    button.addEventListener("click", () => {
      state.similarNewsId = button.dataset.newsId || "";
      navigate("similar");
      const input = document.querySelector(
        '#similar-form input[name="news_id"]',
      );
      if (input) input.value = state.similarNewsId;
      if (state.similarNewsId)
        document.querySelector("#similar-form")?.requestSubmit();
    });
  });

  document.querySelectorAll("[data-track-open]").forEach((link) => {
    link.addEventListener("click", () => {
      if (!state.userId.trim()) return;
      api
        .interaction(state.userId.trim(), link.dataset.newsId, "click")
        .catch((error) => {
          console.warn("Could not record article-open event", error);
        });
    });
  });

  document.querySelectorAll("[data-action='event']").forEach((button) => {
    button.addEventListener("click", async () => {
      const userId = state.userId.trim();
      if (!userId) {
        toast(
          "Add a user ID first",
          "info",
          "Open Discover and run a recommendation query before recording interactions.",
        );
        return;
      }
      await runWithButton(
        button,
        async () => {
          const result = await api.interaction(
            userId,
            button.dataset.newsId,
            button.dataset.event,
          );
          setRequestMetadata(result);
          toast(
            "Interaction recorded",
            "success",
            `Kafka event accepted · ${result.data.event_id}`,
          );
        },
        "Sending…",
      );
    });
  });

  document
    .querySelector("#system-refresh")
    ?.addEventListener("click", refreshSystemStatus);
}

function scrollChatToBottom() {
  const area = document.querySelector("#chat-area");
  if (area) area.scrollTop = area.scrollHeight;
}

async function refreshSystemStatus() {
  const results = await Promise.allSettled([
    api.health(),
    api.readiness(),
    api.copilotHealth(),
    api.metrics(),
  ]);
  const [health, readiness, copilotHealth, metrics] = results;
  state.health = health.status === "fulfilled" ? health.value.data : null;
  state.readiness =
    readiness.status === "fulfilled" ? readiness.value.data : null;
  state.copilotHealth =
    copilotHealth.status === "fulfilled" ? copilotHealth.value.data : null;
  state.metricsText =
    metrics.status === "fulfilled"
      ? String(metrics.value.data)
          .split("\n")
          .filter(
            (line) =>
              line && !line.startsWith("# HELP") && !line.startsWith("# TYPE"),
          )
          .slice(0, 32)
          .join("\n")
      : `Metrics unavailable: ${metrics.reason?.message || "unknown error"}`;
  state.statusCheckedAt = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const apiOnline = state.health?.status === "ok";
  const ready = state.readiness?.status === "ready";
  updateStatusIndicators(apiOnline, ready);
  if (state.route === "system") render();
}

function updateStatusIndicators(apiOnline, ready) {
  const dot = document.querySelector("#sidebar-status-dot");
  const title = document.querySelector("#sidebar-status-title");
  const caption = document.querySelector("#sidebar-status-caption");
  const pill = document.querySelector("#api-pill");
  if (dot)
    dot.className = `status-dot ${apiOnline ? "status-online" : "status-offline"}`;
  if (title)
    title.textContent = apiOnline
      ? ready
        ? "API ready"
        : "API online"
      : "API unavailable";
  if (caption)
    caption.textContent = apiOnline
      ? ready
        ? "Model artifacts loaded"
        : "Waiting for model artifacts"
      : "Check backend connection";
  if (pill) {
    pill.innerHTML = `<span class="status-dot ${apiOnline ? "status-online" : "status-offline"}"></span><span>${apiOnline ? (ready ? "API ready" : "API online") : "API offline"}</span>`;
  }
}

function attachNavigation() {
  document
    .querySelectorAll("[data-route]")
    .forEach((button) =>
      button.addEventListener("click", () => navigate(button.dataset.route)),
    );
  window.addEventListener("hashchange", () => {
    const route = location.hash.replace(/^#/, "");
    if (routeLabels[route]) {
      state.route = route;
      render();
    }
  });
  document
    .querySelector("#refresh-status")
    ?.addEventListener("click", async () => {
      await refreshSystemStatus();
      toast(
        "Service status refreshed",
        "success",
        "Backend health endpoints checked.",
      );
    });
}

attachNavigation();
render();
refreshSystemStatus();
window.setInterval(refreshSystemStatus, 45000);
