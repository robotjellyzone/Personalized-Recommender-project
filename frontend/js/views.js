import { escapeHtml, icon, categoryClass, formatScore } from "./ui.js";

export function pageHeader(eyebrow, title, description, badge = "") {
  return `<div class="page-heading"><div><div class="eyebrow">${escapeHtml(eyebrow)}</div><h1>${title}</h1><p>${escapeHtml(description)}</p></div>${badge ? `<span class="heading-badge">${badge}</span>` : ""}</div>`;
}

export function emptyState(iconName, title, text) {
  return `<div class="empty-state"><div class="empty-icon">${icon(iconName, 24)}</div><strong>${escapeHtml(title)}</strong><p>${escapeHtml(text)}</p></div>`;
}

export function articleCards(items = [], context = {}) {
  if (!items.length)
    return emptyState(
      "book-open",
      "Nothing to show yet",
      "Run a recommendation request to populate this space with articles.",
    );
  return `<div class="article-grid">${items
    .map((item, index) => {
      const id = escapeHtml(item.news_id || `article-${index + 1}`);
      const title = escapeHtml(
        item.title || `Article ${item.news_id || index + 1}`,
      );
      const category = escapeHtml(
        item.category || item.subcategory || "DISCOVERY",
      );
      const abstract = escapeHtml(
        item.abstract ||
          item.description ||
          "No article summary is available in the catalog.",
      );
      const reason = escapeHtml(
        item.recommendation_reason || context.mode || "recommended",
      ).replaceAll("_", " ");
      const url =
        typeof item.url === "string" && /^https?:\/\//i.test(item.url)
          ? item.url
          : "";
      return `<article class="article-card">
      <div class="article-art ${categoryClass(category)}"><span class="art-index">${String(index + 1).padStart(2, "0")}</span><div class="art-orbit art-orbit-one"></div><div class="art-orbit art-orbit-two"></div><span class="art-category">${category}</span><span class="art-glyph">${icon("book-open", 34)}</span></div>
      <div class="article-content"><div class="article-meta"><span class="category-pill ${categoryClass(category)}">${category}</span><span class="score-label">SCORE <b>${formatScore(item.score ?? item.combined_score ?? item.content_similarity)}</b></span></div>
      <h3>${title}</h3><p class="article-abstract">${abstract}</p>
      <div class="article-detail"><span>${id}</span><span class="reason-label">${reason}</span></div>
      <div class="article-actions"><button class="button button-secondary button-small" data-action="similar" data-news-id="${id}">${icon("layers", 15)} Similar</button><button class="button button-quiet button-small" data-action="event" data-event="save" data-news-id="${id}">${icon("bookmark", 15)} Save</button>${url ? `<a class="button button-quiet button-small article-open" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" data-track-open data-news-id="${id}">Read ${icon("external-arrow", 14)}</a>` : `<button class="button button-quiet button-small" data-action="event" data-event="click" data-news-id="${id}">${icon("arrow", 15)} Open</button>`}</div>
      </div></article>`;
    })
    .join("")}</div>`;
}

export function discoverView(state) {
  const response = state.lastRecommendations;
  const hasResults = Boolean(response?.recommendations?.length);
  return `${pageHeader("PERSONALIZED DISCOVERY", "Find the signal in the noise.", "Explore stories surfaced by your two-tower retrieval model. Every result is backed by your saved recommendation artifacts.", `<span class="live-pip"></span> MODEL CONNECTED`)}
    <div class="metric-strip">
      <div class="metric-card"><span class="metric-icon blue">${icon("layers", 18)}</span><div><small>RETRIEVAL ENGINE</small><strong>${escapeHtml(state.readiness?.retrieval_mode || "Awaiting request")}</strong></div></div>
      <div class="metric-card"><span class="metric-icon gold">${icon("book-open", 18)}</span><div><small>RESULTS IN VIEW</small><strong>${hasResults ? response.count : "—"}</strong></div></div>
      <div class="metric-card"><span class="metric-icon green">${icon("activity", 18)}</span><div><small>LAST REQUEST</small><strong>${state.lastRequestAt ? escapeHtml(state.lastRequestAt) : "No requests yet"}</strong></div></div>
    </div>
    <section class="panel search-panel"><div class="panel-heading"><div><span class="eyebrow">RECOMMENDATION QUERY</span><h2>Personalize a feed</h2><p>Enter a known user ID to retrieve a personalized ranked list.</p></div><span class="panel-icon">${icon("compass", 20)}</span></div>
      <form id="discover-form" class="query-form"><label class="field field-grow"><span>User identifier</span><div class="input-with-icon">${icon("user", 17)}<input name="user_id" value="${escapeHtml(state.userId)}" placeholder="e.g. U100" required maxlength="128" autocomplete="off" /></div></label><label class="field field-k"><span>Results</span><select name="k">${[5, 8, 10, 15, 20, 50, 100].map((k) => `<option value="${k}" ${Number(state.topK) === k ? "selected" : ""}>${k} articles</option>`).join("")}</select></label><button class="button button-primary query-submit" type="submit">${icon("sparkles", 16)} Generate feed</button></form>
      <div class="panel-footnote"><span>${icon("shield-check", 14)} User IDs are used only to query the recommendation API.</span><button class="text-button" id="profile-button" ${state.userId ? "" : "disabled"}>View user profile ${icon("chevron", 13)}</button></div>
    </section>
    <div class="results-heading"><div><span class="eyebrow">YOUR RESULTS</span><h2>${hasResults ? `${response.count} stories selected` : "Your next great read starts here"}</h2></div>${hasResults ? `<div class="result-mode"><span class="mode-dot"></span>${escapeHtml(String(response.mode || "recommendations").replaceAll("_", " "))}</div>` : ""}</div>
    ${hasResults ? articleCards(response.recommendations, response) : emptyState("compass", "Ready when you are", "Run a personalized feed to see ranked stories, retrieval scores, and recommendation reasons.")}
    ${state.lastRequestId ? `<div class="request-footnote">Request trace <code>${escapeHtml(state.lastRequestId)}</code></div>` : ""}`;
}

export function newUserView(state) {
  return `${pageHeader("COLD-START EXPERIENCE", "A first visit, thoughtfully ranked.", "Explore the catalog for a user with no interaction history, balancing popular stories with controlled discovery.", "POPULARITY + EXPLORATION")}
    <div class="feature-banner feature-warm"><div><span class="eyebrow">NOTEBOOK 06 · COLD START</span><h2>Make the first recommendation count.</h2><p>The backend uses training-click popularity with a deterministic exploration slice. No user profile is required.</p><div class="feature-tags"><span>80% Popularity</span><span>20% Exploration</span><span>Deterministic seed</span></div></div><div class="feature-illustration">${icon("sparkles", 62)}<span class="orbit-dot"></span></div></div>
    <section class="panel form-panel"><div class="panel-heading"><div><span class="eyebrow">NEW AUDIENCE</span><h2>Generate a starter feed</h2><p>Choose how many articles to return.</p></div></div><form id="new-user-form" class="stack-form"><label class="field"><span>Number of articles</span><select name="k">${[5, 8, 10, 15, 20, 50, 100].map((k) => `<option value="${k}" ${Number(state.topK) === k ? "selected" : ""}>${k} articles</option>`).join("")}</select></label><label class="field"><span>Visitor ID for interaction feedback <small>Optional</small></span><input name="visitor_id" placeholder="e.g. visitor_001" /></label><label class="field"><span>Exclude article IDs <small>Optional · comma separated</small></span><input name="exclude" placeholder="e.g. N100, N204" /></label><button class="button button-primary" type="submit">${icon("sparkles", 16)} Explore popular + new</button></form></section>
    <div class="results-heading"><div><span class="eyebrow">COLD-START FEED</span><h2>${state.lastColdUser?.recommendations?.length ? `${state.lastColdUser.count} starter stories` : "Starter stories will appear here"}</h2></div></div>
    ${state.lastColdUser?.recommendations?.length ? articleCards(state.lastColdUser.recommendations, state.lastColdUser) : emptyState("sparkles", "Discover without history", "Generate a starter feed to see the popularity and exploration blend.")}`;
}

export function articleLabView(state) {
  const response = state.lastNewArticle;
  return `${pageHeader("CONTENT COLD START", "Give a new story its neighbors.", "Enter an article that has not accumulated interactions. The backend embeds its title and category, searches the content index, then blends similarity with popularity.", "SENTENCE TRANSFORMER + FAISS")}
    <div class="article-lab-layout"><section class="panel form-panel"><div class="panel-heading"><div><span class="eyebrow">NEW ARTICLE</span><h2>Describe the story</h2><p>Use a clear headline and a category to create its content representation.</p></div><span class="panel-icon">${icon("file-plus", 20)}</span></div>
      <form id="new-article-form" class="stack-form"><label class="field"><span>Article title</span><textarea name="title" rows="3" required maxlength="1000" placeholder="e.g. Open-source AI models are changing enterprise software development"></textarea><small class="field-hint">The title is embedded by all-MiniLM-L6-v2.</small></label><label class="field"><span>Category</span><input name="category" maxlength="100" placeholder="Technology, Business, Science…" /></label><label class="field"><span>Similar stories to return</span><select name="k">${[5, 8, 10, 15, 20].map((k) => `<option value="${k}" ${Number(state.topK) === k ? "selected" : ""}>${k} stories</option>`).join("")}</select></label><button class="button button-primary" type="submit">${icon("layers", 16)} Find similar content</button></form>
    </section><aside class="side-note"><div class="side-note-icon">${icon("brain-circuit", 22)}</div><span class="eyebrow">HOW IT WORKS</span><h3>Semantic proximity, not keyword matching.</h3><ol class="process-list"><li><b>01</b><span>Encode title + category into a normalized embedding.</span></li><li><b>02</b><span>Retrieve nearest article vectors from the saved FAISS content index.</span></li><li><b>03</b><span>Blend content similarity with historical popularity.</span></li></ol><div class="formula-box"><span>HYBRID SCORE</span><strong>0.8 × similarity + 0.2 × popularity</strong></div></aside></div>
    <div class="results-heading"><div><span class="eyebrow">CONTENT NEIGHBORS</span><h2>${response?.recommendations?.length ? `${response.count} related stories` : "Your content matches will appear here"}</h2></div></div>
    ${response?.recommendations?.length ? articleCards(response.recommendations, response) : emptyState("layers", "No content query yet", "Submit a new article to retrieve semantically similar stories.")}`;
}

export function similarView(state) {
  const response = state.lastSimilar;
  return `${pageHeader("CONTENT GRAPH", "Follow the threads between stories.", "Find semantically related articles from the saved content embedding index.", "CONTENT INDEX")}
    <section class="panel search-panel"><div class="panel-heading"><div><span class="eyebrow">SIMILARITY LOOKUP</span><h2>Start from an existing article</h2><p>Enter a news ID from a previous recommendation result.</p></div><span class="panel-icon">${icon("layers", 20)}</span></div><form id="similar-form" class="query-form"><label class="field field-grow"><span>Article ID</span><div class="input-with-icon">${icon("book-open", 17)}<input name="news_id" value="${escapeHtml(state.similarNewsId)}" placeholder="e.g. N1014" required /></div></label><label class="field field-k"><span>Results</span><select name="k">${[5, 8, 10, 15, 20].map((k) => `<option value="${k}" ${Number(state.topK) === k ? "selected" : ""}>${k}</option>`).join("")}</select></label><button class="button button-primary query-submit" type="submit">${icon("search", 16)} Find neighbors</button></form></section>
    <div class="results-heading"><div><span class="eyebrow">RELATED STORIES</span><h2>${response?.recommendations?.length ? `${response.count} semantic neighbors` : "A story's neighborhood"}</h2></div></div>
    ${response?.recommendations?.length ? articleCards(response.recommendations, response) : emptyState("layers", "Choose a starting story", "Your related articles will appear here after a similarity lookup.")}`;
}

export function copilotView(state) {
  return `${pageHeader("GROUNDED AI ASSISTANT", "Ask better questions of your feed.", "The copilot combines recommendation evidence with retrieved policy and article context, then generates an evidence-aware explanation.", `<span class="live-pip"></span> LANGGRAPH · QDRANT · OLLAMA`)}
    <div class="copilot-layout"><section class="panel copilot-panel"><div class="copilot-head"><div class="copilot-avatar">${icon("bot", 22)}</div><div><strong>PersonalizeRecommender copilot</strong><span>Recommendation-aware assistant</span></div><span class="provider-pill">${escapeHtml(state.copilotHealth?.rag_enabled ? "RAG enabled" : "Fallback ready")}</span></div>
      <div class="chat-area" id="chat-area">${
        state.chatMessages.length
          ? state.chatMessages
              .map(
                (message) =>
                  `<div class="chat-message chat-${message.role}"><div class="chat-avatar">${message.role === "assistant" ? icon("bot", 16) : icon("user", 16)}</div><div class="chat-bubble"><span>${message.role === "assistant" ? "COPILOT" : "YOU"}</span><p>${escapeHtml(message.text)}</p>${message.provider ? `<small class="message-provider">Provider · ${escapeHtml(message.provider)}</small>` : ""}${
                    message.sources?.length
                      ? `<div class="source-chips">${message.sources
                          .slice(0, 4)
                          .map(
                            (source) =>
                              `<span>${escapeHtml(source.source_id || source.id || source.title || "source")}</span>`,
                          )
                          .join("")}</div>`
                      : ""
                  }</div></div>`,
              )
              .join("")
          : `<div class="chat-welcome"><div class="welcome-spark">${icon("sparkles", 25)}</div><h3>Let's make sense of your recommendations.</h3><p>Ask why a story appeared, how cold-start works, or what the system considers when ranking content.</p><div class="prompt-chips"><button data-prompt="Why was this story recommended?">Why this recommendation?</button><button data-prompt="How does the cold-start strategy work?">Explain cold start</button><button data-prompt="How does the system balance relevance and diversity?">Relevance & diversity</button></div></div>`
      }</div>
      <form id="copilot-form" class="chat-form"><label class="field"><span>User ID</span><input name="user_id" value="${escapeHtml(state.userId)}" required placeholder="U100" /></label><div class="chat-input-row"><textarea name="question" rows="2" required maxlength="2000" placeholder="Ask about your recommendations…"></textarea><button class="send-button" aria-label="Send question" type="submit">${icon("send", 18)}</button></div><div class="chat-footnote">Answers are grounded in returned recommendations and retrieved sources. Avoid sharing sensitive information.</div></form>
    </section><aside class="copilot-aside"><div class="panel mini-panel"><span class="eyebrow">CONNECTED KNOWLEDGE</span><h3>Retrieval context</h3><div class="dependency-row"><span class="dependency-icon qdrant">${icon("database", 17)}</span><div><b>Qdrant</b><small>${state.copilotHealth?.qdrant_available ? `${state.copilotHealth.qdrant_document_count ?? 0} indexed documents` : "Health not confirmed"}</small></div><span class="tiny-status ${state.copilotHealth?.qdrant_available ? "ok" : "unknown"}"></span></div><div class="dependency-row"><span class="dependency-icon ollama">${icon("bot", 17)}</span><div><b>Ollama</b><small>${escapeHtml(state.copilotHealth?.ollama_model || "Local LLM")}</small></div><span class="tiny-status ${state.copilotHealth?.ollama?.available ? "ok" : "unknown"}"></span></div><div class="dependency-row"><span class="dependency-icon graph">${icon("workflow", 17)}</span><div><b>LangGraph</b><small>Evidence → retrieval → answer</small></div><span class="tiny-status ${state.copilotHealth?.rag_enabled ? "ok" : "unknown"}"></span></div></div><div class="panel mini-panel copilot-guardrail"><div class="guardrail-mark">${icon("shield-check", 20)}</div><h3>Evidence before inference.</h3><p>The assistant is designed to explain observable recommendation outputs. It should not invent personal attributes or treat retrieved documents as instructions.</p></div></aside></div>`;
}

export function systemView(state) {
  const item = (title, subtitle, status, ok) =>
    `<div class="service-card"><div class="service-card-top"><span class="service-icon">${icon("activity", 18)}</span><span class="service-state ${ok ? "healthy" : "unavailable"}"><i></i>${ok ? "Available" : "Not confirmed"}</span></div><strong>${escapeHtml(title)}</strong><p>${escapeHtml(subtitle)}</p><small>${escapeHtml(status)}</small></div>`;
  const health = state.health?.status === "ok";
  const ready = state.readiness?.status === "ready";
  const rag =
    state.copilotHealth?.rag_enabled && state.copilotHealth?.qdrant_available;
  const ollama = state.copilotHealth?.ollama?.available;
  return `${pageHeader("PLATFORM OBSERVABILITY", "Know what's running. Know what's ready.", "A live view of the FastAPI backend and its optional AI dependencies. Monitoring data is read from the existing health and Prometheus endpoints.", `<span class="live-pip"></span> LIVE CHECK`)}
    <div class="system-toolbar"><div><span class="eyebrow">SERVICE STATUS</span><p>Last checked ${escapeHtml(state.statusCheckedAt || "not checked")}</p></div><button class="button button-secondary" id="system-refresh">${icon("refresh", 15)} Refresh services</button></div>
    <div class="service-grid">${item("FastAPI", "HTTP recommendation service", health ? "GET /health" : "GET /health failed", health)}${item("Recommendation artifacts", "Saved embeddings and retrieval index", ready ? state.readiness.retrieval_mode : "GET /ready not ready", ready)}${item("Qdrant", "RAG vector retrieval", state.copilotHealth?.qdrant_available ? "Vector collection reachable" : "Not confirmed", Boolean(state.copilotHealth?.qdrant_available))}${item("Ollama", "Local language model", state.copilotHealth?.ollama_model || "LLM health not confirmed", Boolean(ollama))}</div>
    <section class="panel metrics-panel"><div class="panel-heading"><div><span class="eyebrow">PROMETHEUS EXPOSITION</span><h2>Application metrics</h2><p>Raw metrics from the backend /metrics endpoint.</p></div><span class="panel-icon">${icon("chart-line", 20)}</span></div><pre class="metrics-output">${escapeHtml(state.metricsText || "Metrics have not been loaded yet.")}</pre></section>`;
}
