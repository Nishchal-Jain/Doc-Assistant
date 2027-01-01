/**
 * Document Q&A Assistant — Frontend Logic & API Integration
 * Complete Implementation: Steps 1 to 15
 */

// Sample Curated Questions mapped directly to the 5 evaluation categories
const CURATED_QUESTIONS = [
  {
    category: "Direct Fact",
    text: "How many days in advance must commercial airfare tickets be purchased according to Trinity travel policy?"
  },
  {
    category: "Direct Fact",
    text: "What is the maximum allowable gratuity percentage for taxi, rideshare, or shuttle services under Trinity policy?"
  },
  {
    category: "Direct Fact",
    text: "What is the official local travel radius mileage definition that requires an approved Travel Authorization in the US Department of Education handbook?"
  },
  {
    category: "Direct Fact",
    text: "Who is the designated town official that issues the travel procedures to implement the Chapel Hill travel policy?"
  },
  {
    category: "Multi-Section Synthesis",
    text: "Who is eligible for a travel advance under Trinity policy, when must the request be submitted, and how far in advance of the trip is it disbursed?"
  },
  {
    category: "Multi-Section Synthesis",
    text: "What are the rules regarding the earning and expiration of compensatory time off for travel in the US Department of Education handbook?"
  },
  {
    category: "Multi-Section Synthesis",
    text: "What is the employee's liability regarding cancellation fees when converting official tickets to personal travel in the US ED handbook?"
  },
  {
    category: "Anti-Hallucination",
    text: "Can university travel expenses be reimbursed in cryptocurrency or Bitcoin?"
  },
  {
    category: "Anti-Hallucination",
    text: "What is the daily reimbursement allowance for pet boarding and dog daycare while traveling on official business?"
  },
  {
    category: "False Premise Check",
    text: "Does Trinity travel policy allow employees to claim a 50% tip for luxury limousine rides?"
  },
  {
    category: "False Premise Check",
    text: "Can alcohol purchases be expensed and charged directly to federal research grants according to Trinity policy?"
  },
  {
    category: "False Premise Check",
    text: "Does Chapel Hill policy permit purchasing first-class airfare for all standard domestic staff travel?"
  }
];

// Global State
let currentDocs = [];
let activeScopeId = null;
let pendingUploadFile = null;
let conversationHistory = []; // Tracks multi-turn chat turns {role, content}
let activeSessionId = localStorage.getItem("docassist_active_session") || null;
let savedConversations = [];

// Viewer State
let viewerCurrentFile = null;
let viewerCurrentPage = 1;
let viewerTotalPages = 1;
let viewerCurrentMode = "page"; // 'page' or 'pdf'

document.addEventListener("DOMContentLoaded", async () => {
  initHealthCheck();
  refreshFeedbackStats();
  initSidebarTabs();
  await initDocumentRegistry();
  await loadConversationsList();
  if (activeSessionId) {
    await loadConversationSession(activeSessionId);
  }
  initPromptChips();
  initChatForm();
  initNewChat();
  initVoiceInput();
  initUploadModal();
  initPdfViewerModal();
  initScopeBar();
});

/* -------------------------------------------------------------
 * 1. Health, LLM Status & User Satisfaction Stats
 * ------------------------------------------------------------- */
async function initHealthCheck() {
  const statusPill = document.getElementById("health-status-text");
  const pulseDot = document.getElementById("health-pulse");
  const llmPillText = document.getElementById("llm-status-text");

  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Health API error");
    const data = await res.json();

    const vectorCount = data.chroma_vectors || 0;
    statusPill.textContent = `ChromaDB: ${vectorCount} vectors`;
    pulseDot.style.background = data.status === "healthy" ? "#10b981" : "#06b6d4";
    pulseDot.style.boxShadow = `0 0 10px ${data.status === "healthy" ? "#10b981" : "#06b6d4"}`;

    if (llmPillText) {
      const prov = data.llm_provider || "Grounded Engine";
      const model = data.active_model || "";
      llmPillText.textContent = data.cloud_configured ? `⚡ ${prov}` : (data.ollama_connected ? `🦙 ${model}` : `🛡️ ${prov}`);
    }
  } catch (err) {
    statusPill.textContent = "API Offline";
    pulseDot.style.background = "#ef4444";
    pulseDot.style.boxShadow = "0 0 10px #ef4444";
  }
}

async function refreshFeedbackStats() {
  const satText = document.getElementById("satisfaction-text");
  if (!satText) return;
  try {
    const res = await fetch("/feedback/stats");
    if (!res.ok) return;
    const stats = await res.json();
    if (stats.total_feedback > 0) {
      satText.textContent = `${stats.satisfaction_rate}% (${stats.total_feedback})`;
    } else {
      satText.textContent = "0 ratings";
    }
  } catch (err) {
    // non-fatal
  }
}

/* -------------------------------------------------------------
 * Sidebar Tab Switcher (Documents <-> Conversation History)
 * ------------------------------------------------------------- */
function initSidebarTabs() {
  const tabBtns = document.querySelectorAll(".sidebar-tab-btn");
  const panelDocs = document.getElementById("panel-docs");
  const panelHistory = document.getElementById("panel-history");

  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabBtns.forEach(b => {
        const isActive = b.dataset.tab === target;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", isActive ? "true" : "false");
      });
      if (panelDocs) panelDocs.style.display = target === "docs" ? "flex" : "none";
      if (panelHistory) panelHistory.style.display = target === "history" ? "flex" : "none";
    });
  });
}

/* -------------------------------------------------------------
 * 2. Document Registry & Scoped Filtering
 * ------------------------------------------------------------- */
async function initDocumentRegistry() {
  const docListContainer = document.getElementById("doc-list-container");
  const filterSelect = document.getElementById("doc-filter-select");

  try {
    const res = await fetch("/documents");
    if (!res.ok) throw new Error("Documents API error");
    const data = await res.json();
    currentDocs = data.documents || [];

    // Clear previous items
    docListContainer.innerHTML = "";
    filterSelect.innerHTML = `<option value="">🌐 All Documents (Full Knowledge Base)</option>`;

    if (currentDocs.length === 0) {
      docListContainer.innerHTML = `<div style="color: var(--text-subtle); font-size: 0.8rem; text-align: center; padding: 1rem;">No documents uploaded yet.</div>`;
      updateActiveScopeUI(null);
      return;
    }

    currentDocs.forEach(doc => {
      // Add to select filter
      const opt = document.createElement("option");
      opt.value = doc.document_id;
      opt.textContent = `${doc.document_id} — ${doc.filename}`;
      if (activeScopeId === doc.document_id) opt.selected = true;
      filterSelect.appendChild(opt);

      // Render document card
      const card = document.createElement("div");
      card.className = "doc-card" + (activeScopeId === doc.document_id ? " active" : "");
      card.dataset.docId = doc.document_id;
      card.innerHTML = `
        <div class="doc-card-header">
          <div class="doc-icon">📄</div>
          <div class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
        </div>
        <div class="doc-meta-row">
          <span class="doc-tag">${doc.document_id}</span>
          <span>${doc.page_count} pages</span>
          <span>•</span>
          <span>${doc.chunk_count} chunks</span>
        </div>
        <div class="doc-card-actions">
          <button type="button" class="btn-card-action btn-card-preview" title="Preview PDF document from Page 1">
            👁️ Preview
          </button>
          <button type="button" class="btn-card-action btn-card-scope ${activeScopeId === doc.document_id ? 'active-scope' : ''}" title="Filter questions to this document">
            ${activeScopeId === doc.document_id ? '✓ Scoped' : '🔍 Scope'}
          </button>
          <button type="button" class="btn-card-action btn-card-delete" title="Delete document and remove all vectors">
            🗑️
          </button>
        </div>
      `;

      // Preview button click
      const previewBtn = card.querySelector(".btn-card-preview");
      previewBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        openPdfModal(doc.filename, 1);
      });

      // Scope button click
      const scopeBtn = card.querySelector(".btn-card-scope");
      scopeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleScope(doc.document_id);
      });

      // Delete button click
      const deleteBtn = card.querySelector(".btn-card-delete");
      deleteBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const confirmed = confirm(`Are you sure you want to delete "${doc.filename}" (${doc.document_id})?\n\nThis will remove all ${doc.chunk_count} indexed vectors from ChromaDB and delete the file.`);
        if (!confirmed) return;

        try {
          deleteBtn.disabled = true;
          deleteBtn.textContent = "⏳";
          const res = await fetch(`/documents/${encodeURIComponent(doc.document_id)}`, {
            method: "DELETE"
          });
          if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: "Failed to delete" }));
            throw new Error(err.detail || "Delete request failed");
          }

          if (activeScopeId === doc.document_id) {
            activeScopeId = null;
          }

          await initDocumentRegistry();
          await initHealthCheck();
        } catch (err) {
          alert(`Error deleting document: ${err.message}`);
          deleteBtn.disabled = false;
          deleteBtn.textContent = "🗑️";
        }
      });

      // Card body click toggles scope
      card.addEventListener("click", () => {
        toggleScope(doc.document_id);
      });

      docListContainer.appendChild(card);
    });

    filterSelect.onchange = (e) => {
      const selectedId = e.target.value || null;
      activeScopeId = selectedId;
      updateActiveScopeUI(activeScopeId);
    };

    updateActiveScopeUI(activeScopeId);

  } catch (err) {
    docListContainer.innerHTML = `<div style="color: #ef4444; font-size: 0.8rem; padding: 1rem;">Failed to load documents.</div>`;
  }
}

function toggleScope(docId) {
  if (activeScopeId === docId) {
    activeScopeId = null; // Toggle off back to All Documents
  } else {
    activeScopeId = docId;
  }
  updateActiveScopeUI(activeScopeId);
}

function initScopeBar() {
  const clearBtn = document.getElementById("btn-clear-scope");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      activeScopeId = null;
      updateActiveScopeUI(null);
    });
  }
}

function updateActiveScopeUI(scopeId) {
  const filterSelect = document.getElementById("doc-filter-select");
  const scopeBar = document.getElementById("active-scope-bar");
  const scopeIcon = document.getElementById("scope-icon");
  const scopeText = document.getElementById("scope-text");
  const clearBtn = document.getElementById("btn-clear-scope");

  if (filterSelect) {
    filterSelect.value = scopeId || "";
  }

  // Update sidebar cards
  document.querySelectorAll(".doc-card").forEach(card => {
    const isThis = card.dataset.docId === scopeId;
    card.classList.toggle("active", isThis);
    const scopeBtn = card.querySelector(".btn-card-scope");
    if (scopeBtn) {
      scopeBtn.classList.toggle("active-scope", isThis);
      scopeBtn.textContent = isThis ? "✓ Scoped" : "🔍 Scope";
    }
  });

  if (!scopeBar || !scopeText || !clearBtn) return;

  if (scopeId) {
    const doc = currentDocs.find(d => d.document_id === scopeId);
    const docTitle = doc ? `${doc.filename} (${doc.document_id})` : scopeId;
    scopeBar.classList.add("is-filtered");
    if (scopeIcon) scopeIcon.textContent = "🎯";
    scopeText.innerHTML = `Scoped search to: <strong>${escapeHtml(docTitle)}</strong>`;
    clearBtn.style.display = "inline-block";
  } else {
    scopeBar.classList.remove("is-filtered");
    if (scopeIcon) scopeIcon.textContent = "🌐";
    scopeText.innerHTML = `Searching: <strong>All Documents (Full Knowledge Base)</strong>`;
    clearBtn.style.display = "none";
  }
}

/* -------------------------------------------------------------
 * 3. Render Sample Prompts
 * ------------------------------------------------------------- */
function initPromptChips() {
  const container = document.getElementById("prompt-chips-container");
  container.innerHTML = "";

  CURATED_QUESTIONS.forEach(item => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "prompt-chip";
    chip.innerHTML = `
      <span class="prompt-chip-badge">${escapeHtml(item.category)}</span>
      <span class="prompt-chip-text">${escapeHtml(item.text)}</span>
    `;

    chip.addEventListener("click", () => {
      const qLower = item.text.toLowerCase();

      // If active filter conflicts with the sample prompt, reset scope to All Documents
      if (activeScopeId) {
        const curDoc = currentDocs.find(d => d.document_id === activeScopeId);
        if (curDoc) {
          const fn = curDoc.filename.toLowerCase();
          if (qLower.includes("trinity") && !fn.includes("trinity")) {
            activeScopeId = null;
            updateActiveScopeUI(null);
          } else if (qLower.includes("chapel") && !fn.includes("chapel")) {
            activeScopeId = null;
            updateActiveScopeUI(null);
          } else if ((qLower.includes("us ed") || qLower.includes("education")) && !fn.includes("us_ed")) {
            activeScopeId = null;
            updateActiveScopeUI(null);
          }
        }
      }

      const chatInput = document.getElementById("chat-input");
      chatInput.value = item.text;
      chatInput.focus();
      document.getElementById("chat-form").dispatchEvent(new Event("submit", { cancelable: true }));
    });

    container.appendChild(chip);
  });
}

/* -------------------------------------------------------------
 * 4. Chat Form & Messaging
 * ------------------------------------------------------------- */
function initChatForm() {
  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("btn-send");

  // Auto-resize textarea
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 120) + "px";
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.dispatchEvent(new Event("submit", { cancelable: true }));
    }
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = input.value.trim();
    if (!query) return;

    const topK = parseInt(document.getElementById("top-k-select").value, 10) || 5;
    const docId = activeScopeId;

    // Reset input
    input.value = "";
    input.style.height = "auto";
    sendBtn.disabled = true;

    // 1. Dismiss welcome hero when conversation begins, add User Message
    const hero = document.getElementById("welcome-hero");
    if (hero) hero.remove();
    appendUserMessage(query);
    conversationHistory.push({ role: "user", content: query });

    // 2. Add Loading Indicator
    const loadingId = appendLoadingMessage();
    const startTime = performance.now();

    try {
      const payload = {
        question: query,
        top_k: topK,
        document_id: docId,
        history: conversationHistory.slice(-6),
        session_id: activeSessionId
      };

      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({ detail: "API Error" }));
        throw new Error(errData.detail || "Error querying assistant.");
      }

      const data = await res.json();
      const elapsedMs = Math.round(performance.now() - startTime);

      // Persist active session ID & update sidebar history
      if (data.session_id) {
        activeSessionId = data.session_id;
        localStorage.setItem("docassist_active_session", activeSessionId);
      }
      conversationHistory.push({ role: "assistant", content: data.answer });

      // Replace loading message with full LangGraph assistant reply
      replaceLoadingWithAnswer(
        loadingId,
        query,
        data.answer,
        data.sources,
        data.evaluation,
        data.follow_up_questions || [],
        elapsedMs,
        {
          messageId: data.message_id,
          sessionId: data.session_id,
          standaloneQuestion: data.standalone_question,
          responseType: data.response_type || "answer",
          improved: Boolean(data.improved),
          feedback: null
        }
      );

      loadConversationsList();

    } catch (err) {
      replaceLoadingWithError(loadingId, err.message);
    } finally {
      sendBtn.disabled = false;
    }
  });
}

function appendUserMessage(text) {
  const container = document.getElementById("chat-messages");
  const row = document.createElement("div");
  row.className = "message-row user";
  row.innerHTML = `
    <div class="avatar user-avatar">U</div>
    <div class="message-bubble">
      <div class="answer-body">${escapeHtml(text)}</div>
    </div>
  `;
  container.appendChild(row);
  scrollToBottom();
}

function appendLoadingMessage() {
  const container = document.getElementById("chat-messages");
  const row = document.createElement("div");
  const id = "loading-" + Date.now();
  row.id = id;
  row.className = "message-row assistant";
  row.innerHTML = `
    <div class="avatar ai-avatar">AI</div>
    <div class="message-bubble">
      <div style="display: flex; align-items: center; gap: 0.6rem; color: var(--text-muted); font-size: 0.85rem;">
        <div class="spinner"></div>
        <span>Retrieving relevant chunks & synthesizing answer...</span>
      </div>
    </div>
  `;
  container.appendChild(row);
  scrollToBottom();
  return id;
}

function renderSafeMarkdown(text) {
  if (!text) return "";
  // 1. Escape HTML first for 100% XSS safety
  let safe = escapeHtml(text);

  // 2. Inline code, bold, italic
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  safe = safe.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

  // 3. Process line-by-line into paragraphs & bullet/numbered lists
  const lines = safe.split(/\r?\n/);
  const blocks = [];
  let listItems = [];
  let listTag = null;

  const flushList = () => {
    if (listItems.length > 0 && listTag) {
      blocks.push(`<${listTag}>${listItems.join("")}</${listTag}>`);
      listItems = [];
      listTag = null;
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushList();
      continue;
    }
    const ulMatch = trimmed.match(/^[-•*]\s+(.*)$/);
    const olMatch = trimmed.match(/^\d+[\.\)]\s+(.*)$/);

    if (ulMatch) {
      if (listTag !== "ul") {
        flushList();
        listTag = "ul";
      }
      listItems.push(`<li>${ulMatch[1]}</li>`);
    } else if (olMatch) {
      if (listTag !== "ol") {
        flushList();
        listTag = "ol";
      }
      listItems.push(`<li>${olMatch[1]}</li>`);
    } else {
      flushList();
      blocks.push(`<p>${trimmed}</p>`);
    }
  }
  flushList();

  return blocks.join("") || `<p>${safe}</p>`;
}

function renderAssistantBubbleIntoRow(row, query, answer, sources, evaluation, followUps, elapsedMs, meta = {}) {
  const responseType = meta.responseType || (evaluation && evaluation.verdict === "Conversational" ? "conversational" : "answer");
  const isConversational = responseType === "conversational";
  const hasSources = sources && sources.length > 0;
  let citationsHtml = "";

  if (isConversational) {
    citationsHtml = "";
  } else if (hasSources) {
    const list = sources.map(s => `
      <button type="button" class="citation-card" data-doc="${escapeHtml(s.document)}" data-page="${s.page}" title="Click to view Page ${s.page} of ${escapeHtml(s.document)}">
        <span>📄 ${escapeHtml(s.document)}</span>
        <span class="citation-page-badge">Page ${s.page}</span>
        <span class="citation-open-hint">↗ Open Page</span>
      </button>
    `).join("");

    citationsHtml = `
      <div class="citations-wrapper">
        <div class="citations-label">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
          Grounded Sources & Citations (${sources.length}):
        </div>
        <div class="citations-list">${list}</div>
      </div>
    `;
  } else {
    citationsHtml = `
      <div class="citations-wrapper">
        <span class="empty-sources-note">No matching document sources found — answered safely without speculation.</span>
      </div>
    `;
  }

  let evalHtml = "";
  if (evaluation && !isConversational) {
    const relPct = Math.round((evaluation.context_relevance ?? 0) * 100);
    const grnPct = Math.round((evaluation.groundedness ?? 0) * 100);
    const faiPct = Math.round((evaluation.faithfulness ?? evaluation.groundedness ?? 0) * 100);
    const citPct = Math.round((evaluation.citation_accuracy ?? 0) * 100);
    const cmpLenPct = Math.round((evaluation.completeness ?? 1.0) * 100);
    const cmpPct = Math.round((evaluation.composite_score ?? 0) * 100);
    const verdict = evaluation.verdict || "Pass";
    const verdictClass = (verdict === "Pass" || verdict === "High Confidence")
      ? "pass"
      : (verdict.includes("Refusal") || verdict.includes("Conflict") ? "refusal" : "review");
    const evalNotesHtml = evaluation.evaluation_notes
      ? `<div class="eval-diagnostic-note">ℹ️ ${escapeHtml(evaluation.evaluation_notes)}</div>`
      : "";

    evalHtml = `
      <div class="rag-eval-wrapper">
        <div class="rag-eval-header">
          <span>⚡ Real-Time RAG Verification</span>
          <span class="eval-verdict-badge ${verdictClass}">${escapeHtml(verdict)}</span>
        </div>
        <div class="rag-eval-badge-bar">
          <div class="eval-pill eval-relevance" title="Context Relevance: Vector cosine similarity + query concept coverage">
            <span class="eval-pill-label">Relevance:</span>
            <span class="eval-pill-value">${relPct}%</span>
          </div>
          <div class="eval-pill eval-groundedness" title="Groundedness: Sentence-level semantic & lexical support in retrieved chunks">
            <span class="eval-pill-label">Grounded:</span>
            <span class="eval-pill-value">${grnPct}%</span>
          </div>
          <div class="eval-pill eval-faithfulness" title="Faithfulness: Numerical, percentage & entity entailment accuracy">
            <span class="eval-pill-label">Faithful:</span>
            <span class="eval-pill-value">${faiPct}%</span>
          </div>
          <div class="eval-pill eval-citations" title="Citation Accuracy: Verified page overlap with generated claims">
            <span class="eval-pill-label">Citations:</span>
            <span class="eval-pill-value">${citPct}%</span>
          </div>
          <div class="eval-pill eval-completeness" title="Completeness: Coverage of all user question sub-intents">
            <span class="eval-pill-label">Complete:</span>
            <span class="eval-pill-value">${cmpLenPct}%</span>
          </div>
          <div class="eval-pill eval-composite" title="Weighted Composite Score across all 5 evaluation dimensions">
            <span class="eval-pill-label">Score:</span>
            <span class="eval-pill-value">${cmpPct}%</span>
          </div>
        </div>
        ${evalNotesHtml}
      </div>
    `;
  }

  // Only render 3 follow-up questions when the question was genuinely answered from documents
  let followupsHtml = "";
  if (!isConversational && followUps && followUps.length > 0 && hasSources) {
    const chipsHtml = followUps.map(fq => `
      <button type="button" class="followup-chip" data-query="${escapeHtml(fq)}" title="Click to ask this follow-up question">
        <span>${escapeHtml(fq)}</span>
        <span class="followup-arrow">↗</span>
      </button>
    `).join("");

    followupsHtml = `
      <div class="followup-suggestions">
        <span class="followup-label">💡 Follow-up Questions You Can Ask Next:</span>
        <div class="followup-chips-row">${chipsHtml}</div>
      </div>
    `;
  }

  const engineLabel = isConversational ? "Conversational Assistant • RAG Ready" : "LangGraph + LangChain RAG";

  const improvedBadgeHtml = meta.improved
    ? `<div class="improved-answer-banner">✨ <span><strong>Improved Answer</strong> — regenerated with deeper retrieval & verification</span></div>`
    : "";

  const standaloneHtml = meta.standaloneQuestion
    ? `<div class="standalone-query-banner">🔄 <span>Resolved from conversation context: <strong>${escapeHtml(meta.standaloneQuestion)}</strong></span></div>`
    : "";

  const prevFeedback = meta.feedback || "";
  const likeActiveClass = prevFeedback === "like" ? " active" : "";
  const dislikeActiveClass = prevFeedback === "dislike" ? " active" : "";
  const likeLabel = prevFeedback === "like" ? "👍 Liked" : "👍 Like";
  const dislikeLabel = prevFeedback === "dislike" ? "👎 Disliked" : "👎 Dislike";

  const improvePanelHtml = !isConversational ? `
      <div class="dislike-reason-bar" style="display: none;">
        <div class="improve-bar-top">
          <span class="improve-bar-title">👎 Why wasn't this helpful? Pick one to <strong>automatically improve</strong> this answer:</span>
        </div>
        <div class="improve-actions-row">
          <button type="button" class="btn-reason-tag btn-auto-improve" data-reason="Make the answer more complete, detailed, and clearly structured">✨ Auto-Improve Answer</button>
          <button type="button" class="btn-reason-tag" data-reason="Incomplete answer — include all missing rules, dollar limits, and exceptions">📝 Incomplete</button>
          <button type="button" class="btn-reason-tag" data-reason="Wrong or missing citation — verify exact document and page references">📄 Fix Citations</button>
          <button type="button" class="btn-reason-tag" data-reason="Off-topic or unclear — focus strictly on answering the exact question">🎯 Re-focus</button>
        </div>
        <div class="improve-custom-row">
          <input type="text" class="improve-custom-input" placeholder="Optional: tell DocAssist what to fix (e.g. include cancellation fees)..." />
          <button type="button" class="btn-improve-submit">Re-answer ↻</button>
        </div>
      </div>
  ` : "";

  row.innerHTML = `
    <div class="avatar ai-avatar">AI</div>
    <div class="message-bubble">
      ${improvedBadgeHtml}
      ${standaloneHtml}
      <div class="answer-body">${renderSafeMarkdown(answer)}</div>
      ${citationsHtml}
      ${evalHtml}
      ${followupsHtml}
      <div class="message-meta-footer">
        <div class="message-footer-left">
          <span>${elapsedMs != null ? `${elapsedMs}ms • ` : ""}${engineLabel}</span>
          <div class="feedback-actions"
               data-question="${escapeHtml(query)}"
               data-answer="${escapeHtml(answer)}"
               data-message-id="${escapeHtml(meta.messageId || "")}"
               data-session-id="${escapeHtml(meta.sessionId || activeSessionId || "")}"
               data-current-rating="${escapeHtml(prevFeedback)}">
            <button type="button" class="btn-feedback btn-like${likeActiveClass}" title="Mark answer as helpful (Like)">
              ${likeLabel}
            </button>
            <button type="button" class="btn-feedback btn-dislike${dislikeActiveClass}" title="Dislike & improve this answer">
              ${dislikeLabel}
            </button>
          </div>
        </div>
        <button type="button" class="btn-copy" onclick="copyAnswerText(this)" title="Copy answer">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          Copy
        </button>
      </div>
      ${improvePanelHtml}
    </div>
  `;

  // Attach click listeners to citation cards
  row.querySelectorAll(".citation-card").forEach(btn => {
    btn.addEventListener("click", () => {
      const docName = btn.dataset.doc;
      const pageNum = parseInt(btn.dataset.page, 10) || 1;
      openPdfModal(docName, pageNum);
    });
  });

  // Attach click listeners to follow-up chips
  row.querySelectorAll(".followup-chip").forEach(btn => {
    btn.addEventListener("click", () => {
      askFollowup(btn);
    });
  });

  // Attach click listeners to Like / Dislike feedback & Auto-Improve controls
  const feedbackGroup = row.querySelector(".feedback-actions");
  const reasonBar = row.querySelector(".dislike-reason-bar");
  if (feedbackGroup) {
    const likeBtn = feedbackGroup.querySelector(".btn-like");
    const dislikeBtn = feedbackGroup.querySelector(".btn-dislike");
    if (likeBtn) likeBtn.addEventListener("click", () => handleFeedback(feedbackGroup, "like", reasonBar));
    if (dislikeBtn) dislikeBtn.addEventListener("click", () => handleFeedback(feedbackGroup, "dislike", reasonBar));
  }
  if (reasonBar && feedbackGroup) {
    reasonBar.querySelectorAll(".btn-reason-tag").forEach(tagBtn => {
      tagBtn.addEventListener("click", async () => {
        reasonBar.querySelectorAll(".btn-reason-tag").forEach(b => b.classList.remove("selected"));
        tagBtn.classList.add("selected");
        await triggerImproveAnswer(row, feedbackGroup, tagBtn.dataset.reason);
      });
    });

    const customInput = reasonBar.querySelector(".improve-custom-input");
    const customSubmitBtn = reasonBar.querySelector(".btn-improve-submit");
    if (customSubmitBtn && customInput) {
      const submitCustom = async () => {
        const customText = customInput.value.trim() || "Make the answer clearer, more complete, and properly cited";
        await triggerImproveAnswer(row, feedbackGroup, customText);
      };
      customSubmitBtn.addEventListener("click", submitCustom);
      customInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          submitCustom();
        }
      });
    }
  }
}

function replaceLoadingWithAnswer(loadingId, query, answer, sources, evaluation, followUps, elapsedMs, meta = {}) {
  const row = document.getElementById(loadingId);
  if (!row) return;
  renderAssistantBubbleIntoRow(row, query, answer, sources, evaluation, followUps, elapsedMs, meta);
  scrollToBottom();
}

function appendPersistedAssistantMessage(turn) {
  const container = document.getElementById("chat-messages");
  const row = document.createElement("div");
  row.className = "message-row assistant";
  renderAssistantBubbleIntoRow(
    row,
    turn.question,
    turn.answer,
    turn.sources || [],
    turn.evaluation || null,
    turn.follow_up_questions || [],
    turn.elapsed_ms,
    {
      messageId: turn.message_id,
      sessionId: activeSessionId,
      standaloneQuestion: turn.standalone_question,
      responseType: turn.response_type || "answer",
      improved: Boolean(turn.improved),
      feedback: turn.feedback
    }
  );
  container.appendChild(row);
}

/* -------------------------------------------------------------
 * Feedback Submission Handler (Toggleable Like & Dislike)
 * ------------------------------------------------------------- */
async function sendFeedbackRequest(container, rating, comment = null) {
  const question = container.dataset.question || "";
  const answer = container.dataset.answer || "";
  const messageId = container.dataset.messageId || null;
  const sessionId = container.dataset.sessionId || activeSessionId || null;

  try {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question,
        answer: answer,
        rating: rating,
        message_id: messageId,
        session_id: sessionId,
        document_id: activeScopeId,
        comment: comment
      })
    });
    if (res.ok) {
      refreshFeedbackStats();
    }
  } catch (err) {
    console.error("Feedback logging error:", err);
  }
}

async function handleFeedback(container, rating, reasonBar) {
  const likeBtn = container.querySelector(".btn-like");
  const dislikeBtn = container.querySelector(".btn-dislike");

  container.dataset.currentRating = rating;
  likeBtn.classList.toggle("active", rating === "like");
  dislikeBtn.classList.toggle("active", rating === "dislike");
  likeBtn.textContent = rating === "like" ? "👍 Liked" : "👍 Like";
  dislikeBtn.textContent = rating === "dislike" ? "👎 Disliked" : "👎 Dislike";

  if (reasonBar) {
    reasonBar.style.display = rating === "dislike" ? "flex" : "none";
  }

  await sendFeedbackRequest(container, rating);
}

async function triggerImproveAnswer(row, feedbackContainer, reason) {
  const question = feedbackContainer.dataset.question || "";
  const previousAnswer = feedbackContainer.dataset.answer || "";
  const messageId = feedbackContainer.dataset.messageId || null;
  const sessionId = feedbackContainer.dataset.sessionId || activeSessionId || null;
  const topK = Math.max((parseInt(document.getElementById("top-k-select")?.value, 10) || 5) + 3, 8);

  const bubble = row.querySelector(".message-bubble");
  if (bubble) {
    bubble.innerHTML = `
      <div style="display: flex; align-items: center; gap: 0.65rem; color: var(--accent-cyan); font-size: 0.85rem; padding: 0.35rem 0;">
        <div class="spinner"></div>
        <span>🔄 Re-retrieving deeper document pages &amp; improving answer (${escapeHtml(reason)})...</span>
      </div>
    `;
  }

  const startTime = performance.now();
  try {
    const res = await fetch("/ask/improve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question,
        previous_answer: previousAnswer,
        reason: reason,
        top_k: topK,
        document_id: activeScopeId,
        session_id: sessionId,
        message_id: messageId
      })
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({ detail: "Improve failed" }));
      throw new Error(errData.detail || "Unable to regenerate improved answer.");
    }
    const data = await res.json();
    const elapsedMs = Math.round(performance.now() - startTime);

    // Sync local conversationHistory entry with improved answer
    for (let i = conversationHistory.length - 1; i >= 0; i--) {
      if (conversationHistory[i].role === "assistant" && conversationHistory[i].content === previousAnswer) {
        conversationHistory[i].content = data.answer;
        break;
      }
    }

    renderAssistantBubbleIntoRow(
      row,
      question,
      data.answer,
      data.sources || [],
      data.evaluation || null,
      data.follow_up_questions || [],
      elapsedMs,
      {
        messageId: data.message_id || messageId,
        sessionId: data.session_id || sessionId,
        standaloneQuestion: data.standalone_question,
        responseType: data.response_type || "answer",
        improved: true,
        feedback: null
      }
    );

    refreshFeedbackStats();
    loadConversationsList();
  } catch (err) {
    renderAssistantBubbleIntoRow(
      row,
      question,
      previousAnswer + `\n\n*(Could not auto-improve: ${err.message})*`,
      [],
      null,
      [],
      null,
      { messageId, sessionId, feedback: "dislike" }
    );
  }
}

/* -------------------------------------------------------------
 * Follow-up Question Handler
 * ------------------------------------------------------------- */
function askFollowup(button) {
  const query = button.dataset.query;
  if (!query) return;

  const chatInput = document.getElementById("chat-input");
  chatInput.value = query;
  chatInput.focus();
  document.getElementById("chat-form").dispatchEvent(new Event("submit", { cancelable: true }));
}

/* -------------------------------------------------------------
 * Conversation History Management & Persistence
 * ------------------------------------------------------------- */
function showWelcomeHero() {
  const container = document.getElementById("chat-messages");
  container.innerHTML = `
    <article class="welcome-hero" id="welcome-hero">
      <h2>Strict Grounded Document Q&A</h2>
      <p>
        Powered by <strong>LangGraph + LangChain</strong>. Ask any question regarding travel regulations, flight bookings, per diem limits, gratuities, or cancellation fees. Every response includes real-time 5-dimensional evaluation, exact page citations, and 3 contextual follow-up questions.
      </p>
      <div class="suggested-prompts-section">
        <span class="section-label">Select a Curated Sample Question:</span>
        <div class="prompt-chips-grid" id="prompt-chips-container"></div>
      </div>
    </article>
  `;
  initPromptChips();
}

function startFreshChat() {
  conversationHistory = [];
  activeSessionId = null;
  localStorage.removeItem("docassist_active_session");
  showWelcomeHero();
  renderConversationsList();
  const chatInput = document.getElementById("chat-input");
  if (chatInput) chatInput.focus();
}

function initNewChat() {
  const newChatBtn = document.getElementById("btn-new-chat");
  const sidebarNewChatBtn = document.getElementById("sidebar-new-chat-btn");
  if (newChatBtn) newChatBtn.addEventListener("click", startFreshChat);
  if (sidebarNewChatBtn) sidebarNewChatBtn.addEventListener("click", startFreshChat);
}

async function loadConversationsList() {
  try {
    const res = await fetch("/conversations");
    if (!res.ok) return;
    const data = await res.json();
    savedConversations = data.conversations || [];
    const badge = document.getElementById("history-count-badge");
    if (badge) badge.textContent = String(savedConversations.length);
    renderConversationsList();
  } catch (err) {
    console.error("Failed to fetch conversation list:", err);
  }
}

function renderConversationsList() {
  const container = document.getElementById("history-list-container");
  if (!container) return;

  container.innerHTML = "";
  if (savedConversations.length === 0) {
    container.innerHTML = `<div style="color: var(--text-subtle); font-size: 0.8rem; text-align: center; padding: 1.5rem 0.75rem;">No saved chats yet. Ask a question to start a conversation thread!</div>`;
    return;
  }

  savedConversations.forEach(sess => {
    const card = document.createElement("div");
    card.className = "history-card" + (activeSessionId === sess.session_id ? " active" : "");
    const dateStr = sess.updated_at ? new Date(sess.updated_at).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";

    card.innerHTML = `
      <div class="history-card-top">
        <div class="history-card-title">${escapeHtml(sess.title)}</div>
        <button type="button" class="btn-history-delete" title="Delete conversation">🗑️</button>
      </div>
      <div class="history-card-meta">
        <span>${sess.turn_count} turn${sess.turn_count === 1 ? "" : "s"}${sess.document_id ? ` • ${escapeHtml(sess.document_id)}` : ""}</span>
        <span>${escapeHtml(dateStr)}</span>
      </div>
    `;

    card.querySelector(".btn-history-delete").addEventListener("click", async (e) => {
      e.stopPropagation();
      await deleteConversationSession(sess.session_id);
    });

    card.addEventListener("click", async () => {
      await loadConversationSession(sess.session_id);
    });

    container.appendChild(card);
  });
}

async function loadConversationSession(sessionId) {
  try {
    const res = await fetch(`/conversations/${encodeURIComponent(sessionId)}`);
    if (!res.ok) {
      // Session no longer exists on server
      if (activeSessionId === sessionId) {
        activeSessionId = null;
        localStorage.removeItem("docassist_active_session");
      }
      return;
    }
    const data = await res.json();
    activeSessionId = data.session_id;
    localStorage.setItem("docassist_active_session", activeSessionId);

    // Restore saved document scope if the conversation used one
    if (data.document_id !== undefined) {
      activeScopeId = data.document_id || null;
      updateActiveScopeUI(activeScopeId);
    }

    const chatContainer = document.getElementById("chat-messages");
    chatContainer.innerHTML = "";
    conversationHistory = [];

    if (!data.turns || data.turns.length === 0) {
      showWelcomeHero();
    } else {
      data.turns.forEach(turn => {
        appendUserMessage(turn.question);
        appendPersistedAssistantMessage(turn);
        conversationHistory.push({ role: "user", content: turn.question });
        conversationHistory.push({ role: "assistant", content: turn.answer });
      });
      scrollToBottom();
    }

    renderConversationsList();
  } catch (err) {
    console.error("Failed to load session:", err);
  }
}

async function deleteConversationSession(sessionId) {
  try {
    const res = await fetch(`/conversations/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
    if (!res.ok) return;
    if (activeSessionId === sessionId) {
      startFreshChat();
    }
    await loadConversationsList();
  } catch (err) {
    console.error("Error deleting conversation:", err);
  }
}

function replaceLoadingWithError(loadingId, errorMsg) {
  const row = document.getElementById(loadingId);
  if (!row) return;

  row.innerHTML = `
    <div class="avatar ai-avatar" style="background: rgba(239, 68, 68, 0.2); color: #f87171;">!</div>
    <div class="message-bubble" style="border-color: rgba(239, 68, 68, 0.3);">
      <div style="color: #fca5a5; font-size: 0.85rem;">
        <strong>Error:</strong> ${escapeHtml(errorMsg)}
      </div>
    </div>
  `;
  scrollToBottom();
}

function scrollToBottom() {
  const container = document.getElementById("chat-messages");
  container.scrollTop = container.scrollHeight;
}

function copyAnswerText(button) {
  const bubble = button.closest(".message-bubble");
  const text = bubble.querySelector(".answer-body")?.innerText || "";
  navigator.clipboard.writeText(text).then(() => {
    const originalText = button.innerHTML;
    button.innerHTML = "✓ Copied";
    setTimeout(() => { button.innerHTML = originalText; }, 1500);
  });
}

/* -------------------------------------------------------------
 * 5. Voice Input (Speech-to-Text via Web Speech API)
 * ------------------------------------------------------------- */
function initVoiceInput() {
  const voiceBtn = document.getElementById("btn-voice");
  const chatInput = document.getElementById("chat-input");
  if (!voiceBtn || !chatInput) return;

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    voiceBtn.title = "Speech-to-Text not supported in this browser (Use Chrome or Edge)";
    voiceBtn.style.opacity = "0.5";
    voiceBtn.addEventListener("click", () => {
      alert("Voice input is not natively supported in your browser. Please use Google Chrome, Edge, or Safari for voice commands.");
    });
    return;
  }

  const recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = true;
  recognition.lang = "en-US";

  let isListening = false;

  voiceBtn.addEventListener("click", () => {
    if (isListening) {
      recognition.stop();
    } else {
      try {
        recognition.start();
      } catch (err) {
        recognition.stop();
      }
    }
  });

  recognition.onstart = () => {
    isListening = true;
    voiceBtn.classList.add("listening");
    voiceBtn.title = "Listening... Speak your question now (Click again to stop)";
    chatInput.placeholder = "🎙️ Listening to your voice... Speak your question now";
  };

  recognition.onresult = (event) => {
    let transcript = "";
    for (let i = event.resultIndex; i < event.results.length; ++i) {
      transcript += event.results[i][0].transcript;
    }
    chatInput.value = transcript;
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
  };

  recognition.onerror = (event) => {
    isListening = false;
    voiceBtn.classList.remove("listening");
    chatInput.placeholder = "Ask a question about the travel policies (e.g. What is the advance airfare booking rule?)...";
    if (event.error === "not-allowed") {
      alert("Microphone access was denied. Please allow microphone permissions in your browser address bar.");
    }
  };

  recognition.onend = () => {
    isListening = false;
    voiceBtn.classList.remove("listening");
    voiceBtn.title = "Ask question with voice (Speech-to-Text)";
    chatInput.placeholder = "Ask a question about the travel policies (e.g. What is the advance airfare booking rule?)...";
    chatInput.focus();
  };
}

/* -------------------------------------------------------------
 * 6. PDF Viewer Modal (Exact Page Navigation & Citations)
 * ------------------------------------------------------------- */
function initPdfViewerModal() {
  const modal = document.getElementById("pdf-viewer-modal");
  const closeBtn = document.getElementById("close-pdf-viewer-btn");
  const prevBtn = document.getElementById("btn-prev-page");
  const nextBtn = document.getElementById("btn-next-page");
  const modePageBtn = document.getElementById("btn-mode-page");
  const modePdfBtn = document.getElementById("btn-mode-pdf");

  if (closeBtn) {
    closeBtn.addEventListener("click", () => modal.classList.remove("open"));
  }

  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("open");
    });
  }

  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (viewerCurrentPage > 1) {
        loadViewerPage(viewerCurrentPage - 1);
      }
    });
  }

  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (viewerCurrentPage < viewerTotalPages) {
        loadViewerPage(viewerCurrentPage + 1);
      }
    });
  }

  if (modePageBtn && modePdfBtn) {
    modePageBtn.addEventListener("click", () => switchViewerMode("page"));
    modePdfBtn.addEventListener("click", () => switchViewerMode("pdf"));
  }

  document.addEventListener("keydown", (e) => {
    if (!modal.classList.contains("open")) return;
    if (e.key === "Escape") {
      modal.classList.remove("open");
    } else if (e.key === "ArrowLeft" && viewerCurrentPage > 1) {
      loadViewerPage(viewerCurrentPage - 1);
    } else if (e.key === "ArrowRight" && viewerCurrentPage < viewerTotalPages) {
      loadViewerPage(viewerCurrentPage + 1);
    }
  });
}

function switchViewerMode(mode) {
  viewerCurrentMode = mode;
  const modePageBtn = document.getElementById("btn-mode-page");
  const modePdfBtn = document.getElementById("btn-mode-pdf");
  const imageContainer = document.getElementById("pdf-image-container");
  const iframeContainer = document.getElementById("pdf-iframe-container");
  const iframe = document.getElementById("pdf-modal-frame");

  if (mode === "page") {
    if (modePageBtn) modePageBtn.classList.add("active");
    if (modePdfBtn) modePdfBtn.classList.remove("active");
    if (imageContainer) imageContainer.style.display = "flex";
    if (iframeContainer) iframeContainer.style.display = "none";
  } else {
    if (modePdfBtn) modePdfBtn.classList.add("active");
    if (modePageBtn) modePageBtn.classList.remove("active");
    if (imageContainer) imageContainer.style.display = "none";
    if (iframeContainer) iframeContainer.style.display = "block";
    if (viewerCurrentFile && iframe) {
      iframe.src = `/documents/file/${encodeURIComponent(viewerCurrentFile)}#page=${viewerCurrentPage}`;
    }
  }
}

function openPdfModal(filename, pageNumber) {
  const modal = document.getElementById("pdf-viewer-modal");
  const titleElem = document.getElementById("pdf-viewer-title");

  viewerCurrentFile = filename;
  viewerCurrentPage = parseInt(pageNumber, 10) || 1;

  // Find doc in registry to get total page count
  const found = currentDocs.find(d => d.filename.toLowerCase() === filename.toLowerCase());
  viewerTotalPages = found ? found.page_count : 20;

  if (titleElem) titleElem.textContent = filename;

  switchViewerMode("page"); // default to exact high-res page image view
  loadViewerPage(viewerCurrentPage);

  if (modal) modal.classList.add("open");
}

function loadViewerPage(pageNum) {
  viewerCurrentPage = Math.max(1, Math.min(pageNum, viewerTotalPages));
  const pageIndicator = document.getElementById("pdf-viewer-page-indicator");
  const pageImg = document.getElementById("pdf-page-image");
  const prevBtn = document.getElementById("btn-prev-page");
  const nextBtn = document.getElementById("btn-next-page");
  const externalLink = document.getElementById("btn-open-external");
  const iframe = document.getElementById("pdf-modal-frame");

  if (pageIndicator) {
    pageIndicator.textContent = `Page ${viewerCurrentPage} of ${viewerTotalPages}`;
  }

  if (prevBtn) prevBtn.disabled = viewerCurrentPage <= 1;
  if (nextBtn) nextBtn.disabled = viewerCurrentPage >= viewerTotalPages;

  const fullPdfUrl = `/documents/file/${encodeURIComponent(viewerCurrentFile)}#page=${viewerCurrentPage}`;
  if (externalLink) externalLink.href = fullPdfUrl;

  if (pageImg) {
    pageImg.style.opacity = "0.3";
    pageImg.src = `/documents/file/${encodeURIComponent(viewerCurrentFile)}/page/${viewerCurrentPage}/image`;
    pageImg.onload = () => { pageImg.style.opacity = "1"; };
  }

  if (viewerCurrentMode === "pdf" && iframe) {
    iframe.src = fullPdfUrl;
  }
}

/* -------------------------------------------------------------
 * 7. Upload Modal with Live PDF File Preview
 * ------------------------------------------------------------- */
function initUploadModal() {
  const modal = document.getElementById("upload-modal");
  const openBtn = document.getElementById("open-upload-modal-btn");
  const closeBtn = document.getElementById("close-modal-btn");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const previewContainer = document.getElementById("upload-preview-container");
  const previewName = document.getElementById("preview-file-name");
  const previewSize = document.getElementById("preview-file-size");
  const previewFrame = document.getElementById("upload-pdf-preview-frame");
  const removePreviewBtn = document.getElementById("btn-remove-preview");
  const confirmUploadBtn = document.getElementById("btn-confirm-upload");
  const statusBox = document.getElementById("upload-status-box");

  openBtn.addEventListener("click", () => {
    modal.classList.add("open");
    resetUploadModal();
  });

  closeBtn.addEventListener("click", () => modal.classList.remove("open"));
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.remove("open");
  });

  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      showFilePreview(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      showFilePreview(fileInput.files[0]);
    }
  });

  removePreviewBtn.addEventListener("click", () => {
    resetUploadModal();
  });

  confirmUploadBtn.addEventListener("click", () => {
    if (pendingUploadFile) {
      executeUpload(pendingUploadFile);
    }
  });

  function showFilePreview(file) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      statusBox.style.display = "block";
      statusBox.innerHTML = `<div style="color: #fda4af; font-size: 0.82rem;">Only PDF documents (.pdf) are supported.</div>`;
      return;
    }

    pendingUploadFile = file;
    dropzone.style.display = "none";
    previewContainer.style.display = "flex";
    statusBox.style.display = "none";

    previewName.textContent = file.name;
    previewSize.textContent = formatBytes(file.size);

    const objectUrl = URL.createObjectURL(file);
    previewFrame.src = objectUrl;
  }

  function resetUploadModal() {
    pendingUploadFile = null;
    fileInput.value = "";
    dropzone.style.display = "block";
    previewContainer.style.display = "none";
    statusBox.style.display = "none";
    statusBox.innerHTML = "";
    previewFrame.src = "about:blank";
  }

  async function executeUpload(file) {
    confirmUploadBtn.disabled = true;
    confirmUploadBtn.textContent = "Processing & Indexing...";

    statusBox.style.display = "block";
    statusBox.innerHTML = `
      <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border-subtle); border-radius: 8px; padding: 0.75rem; font-size: 0.82rem;">
        <div style="display: flex; align-items: center; gap: 0.6rem; color: var(--accent-cyan); margin-bottom: 0.5rem;">
          <div class="spinner"></div>
          <strong>Executing RAG Indexing Pipeline (Steps 2–7)...</strong>
        </div>
        <div style="color: var(--text-muted); font-size: 0.75rem; line-height: 1.6;">
          • Step 2: Assigning sequential Document ID<br>
          • Step 3: Extracting page-by-page text with PyMuPDF<br>
          • Step 4: Cleaning text whitespace & control characters<br>
          • Step 5: Recursive chunking (600 chars, 120 overlap)<br>
          • Step 6: Generating MiniLM vector embeddings<br>
          • Step 7: Storing vectors & metadata in ChromaDB
        </div>
      </div>
    `;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/documents/upload", {
        method: "POST",
        body: formData
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Upload failed" }));
        throw new Error(err.detail || "Upload error");
      }

      const data = await res.json();
      statusBox.innerHTML = `
        <div style="color: #a7f3d0; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 0.75rem; font-size: 0.85rem; line-height: 1.5;">
          <strong>✓ Document Uploaded & Indexed Successfully!</strong><br>
          Assigned ID: <code style="background: rgba(0,0,0,0.3); padding: 0.1rem 0.35rem; border-radius: 4px;">${data.document_id}</code><br>
          Filename: <strong>${escapeHtml(data.filename)}</strong><br>
          <span style="font-size: 0.75rem; color: #6ee7b7;">Document is now indexed in ChromaDB and ready for Q&A search.</span>
        </div>
      `;

      // Auto-scope to newly uploaded document
      activeScopeId = data.document_id;

      // Refresh registry & health
      await initDocumentRegistry();
      await initHealthCheck();

      setTimeout(() => {
        modal.classList.remove("open");
        resetUploadModal();
      }, 2200);

    } catch (err) {
      statusBox.innerHTML = `<div style="color: #fda4af; font-size: 0.82rem; margin-top: 0.5rem;">Upload failed: ${escapeHtml(err.message)}</div>`;
    } finally {
      confirmUploadBtn.disabled = false;
      confirmUploadBtn.textContent = "⚡ Upload & Index Document (Steps 2–7)";
    }
  }
}

function formatBytes(bytes) {
  if (bytes === 0) return "0 Bytes";
  const k = 1024;
  const sizes = ["Bytes", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
}

function escapeHtml(str) {
  if (!str) return "";
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
