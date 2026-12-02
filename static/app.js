(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const els = {
    healthText: byId("health-text"),
    statusDot: byId("status-dot"),
    docCount: byId("doc-count"),
    chunkCount: byId("chunk-count"),
    maxUpload: byId("max-upload"),
    modelBadge: byId("model-badge"),
    dropzone: byId("dropzone"),
    fileInput: byId("file-input"),
    uploadProgress: byId("upload-progress"),
    documentList: byId("document-list"),
    reindexButton: byId("reindex-button"),
    conversation: byId("conversation"),
    askForm: byId("ask-form"),
    question: byId("question"),
    topK: byId("top-k"),
    useLlm: byId("use-llm"),
    askButton: byId("ask-button"),
    askSpinner: byId("ask-spinner"),
    toast: byId("toast"),
  };

  const state = {
    asking: false,
    uploading: false,
  };

  let toastTimer = null;

  function formatNumber(value) {
    return new Intl.NumberFormat().format(Number(value) || 0);
  }

  function showToast(message, type = "info") {
    if (!els.toast) return;
    window.clearTimeout(toastTimer);
    els.toast.textContent = message;
    els.toast.className = `toast ${type}`;
    els.toast.hidden = false;
    toastTimer = window.setTimeout(() => {
      els.toast.hidden = true;
    }, 5200);
  }

  function setHealth(ok, text) {
    if (els.statusDot) {
      els.statusDot.className = `status-dot ${ok ? "ok" : "error"}`;
    }
    if (els.healthText) {
      els.healthText.textContent = text;
    }
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let data = {};
    try {
      data = await response.json();
    } catch (_error) {
      data = {};
    }
    if (!response.ok) {
      throw new Error(data.detail || `Request failed (${response.status})`);
    }
    return data;
  }

  function encodePath(path) {
    return String(path)
      .split("/")
      .map((part) => encodeURIComponent(part))
      .join("/");
  }

  function renderDocuments(documents) {
    if (!els.documentList) return;
    els.documentList.replaceChildren();

    if (!documents.length) {
      const empty = document.createElement("li");
      empty.className = "empty";
      empty.textContent = "No documents indexed yet.";
      els.documentList.append(empty);
      return;
    }

    for (const doc of documents) {
      const item = document.createElement("li");
      item.className = "doc-item";

      const main = document.createElement("div");
      main.className = "doc-main";

      const name = document.createElement("span");
      name.className = "doc-name";
      name.textContent = doc.file_name;
      name.title = doc.source_path;

      const meta = document.createElement("span");
      meta.className = "doc-meta";
      const pages = Number(doc.pages) || 1;
      const chunks = Number(doc.chunks) || 0;
      meta.textContent = `${pages} page${pages === 1 ? "" : "s"} · ${chunks} chunk${
        chunks === 1 ? "" : "s"
      }`;

      main.append(name, meta);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "doc-delete";
      remove.textContent = "×";
      remove.title = `Remove ${doc.file_name}`;
      remove.setAttribute("aria-label", `Remove ${doc.file_name}`);
      remove.addEventListener("click", () => deleteDocument(doc));

      item.append(main, remove);
      els.documentList.append(item);
    }
  }

  async function loadStats() {
    try {
      const data = await api("/api/stats");
      els.docCount.textContent = formatNumber(data.documents);
      els.chunkCount.textContent = formatNumber(data.chunks);
      els.maxUpload.textContent = data.max_upload_mb || 25;
      els.modelBadge.textContent = String(data.embedding_model || "bge-small").split("/").pop();
      renderDocuments(data.documents_detail || []);
      setHealth(
        true,
        `${formatNumber(data.documents)} docs · ${formatNumber(data.chunks)} chunks`
      );
      return data;
    } catch (error) {
      setHealth(false, "API offline");
      showToast(error.message, "error");
      return null;
    }
  }

  async function deleteDocument(doc) {
    const confirmed = window.confirm(`Remove "${doc.file_name}" and its indexed chunks?`);
    if (!confirmed) return;
    try {
      await api(`/api/documents/${encodePath(doc.source_path)}`, { method: "DELETE" });
      showToast(`Removed ${doc.file_name}.`, "success");
      await loadStats();
    } catch (error) {
      showToast(error.message, "error");
    }
  }

  function finishUpload() {
    state.uploading = false;
    els.uploadProgress.hidden = true;
    els.uploadProgress.value = 0;
    els.fileInput.value = "";
  }

  function uploadFiles(files) {
    const allowed = new Set([".pdf", ".md", ".markdown", ".txt"]);
    const incoming = Array.from(files || []);
    const valid = incoming.filter((file) => {
      const dot = file.name.lastIndexOf(".");
      return dot >= 0 && allowed.has(file.name.slice(dot).toLowerCase());
    });

    if (valid.length !== incoming.length) {
      showToast("Skipped unsupported files. Use PDF, Markdown, or TXT.", "warning");
    }
    if (!valid.length || state.uploading) return;

    state.uploading = true;
    els.uploadProgress.hidden = false;
    els.uploadProgress.value = 0;

    const form = new FormData();
    valid.forEach((file) => form.append("files", file));

    const request = new XMLHttpRequest();
    request.open("POST", "/api/upload");

    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) {
        els.uploadProgress.value = Math.round((event.loaded / event.total) * 100);
      }
    });

    request.addEventListener("load", () => {
      let payload = {};
      try {
        payload = JSON.parse(request.responseText || "{}");
      } catch (_error) {
        payload = {};
      }

      if (request.status >= 200 && request.status < 300) {
        const ingest = payload.ingest || {};
        const errors = Array.isArray(ingest.errors) ? ingest.errors : [];
        const message = `Indexed ${formatNumber(ingest.indexed_files)} file(s), ${
          formatNumber(ingest.chunks_added)
        } new chunk(s); ${formatNumber(ingest.skipped_files)} unchanged.`;
        showToast(message, errors.length ? "warning" : "success");
        if (errors.length) {
          showToast(`${errors.length} file(s) could not be indexed: ${errors[0].error}`, "error");
        }
        loadStats();
      } else {
        showToast(payload.detail || `Upload failed (${request.status}).`, "error");
      }
      finishUpload();
    });

    request.addEventListener("error", () => {
      showToast("Upload failed: network error.", "error");
      finishUpload();
    });

    request.addEventListener("abort", finishUpload);
    request.send(form);
  }

  function removeEmptyState() {
    const empty = byId("empty-state");
    if (empty) empty.remove();
  }

  function scrollConversation() {
    els.conversation.scrollTop = els.conversation.scrollHeight;
  }

  function appendUserMessage(text) {
    const article = document.createElement("article");
    article.className = "message user-message";
    article.textContent = text;
    els.conversation.append(article);
    scrollConversation();
  }

  function appendLoadingMessage() {
    const article = document.createElement("article");
    article.className = "message assistant-message";
    article.setAttribute("aria-label", "Retrieving evidence");

    const dots = document.createElement("div");
    dots.className = "loading-dots";
    dots.append(document.createElement("span"), document.createElement("span"), document.createElement("span"));

    const label = document.createElement("span");
    label.className = "loading-label";
    label.textContent = " Retrieving evidence and checking the citation contract…";

    const row = document.createElement("div");
    row.className = "loading-row";
    row.append(dots, label);
    article.append(row);
    els.conversation.append(article);
    scrollConversation();
    return article;
  }

  function appendTextWithCitations(parent, text) {
    const pattern = /\[([^\[\]]+),\s*p\.\s*(\d+)\]/g;
    let lastIndex = 0;
    let match = pattern.exec(text);

    while (match) {
      if (match.index > lastIndex) {
        parent.append(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const citation = document.createElement("span");
      citation.className = "citation";
      citation.textContent = match[0];
      citation.title = `Source: ${match[1]}, page ${match[2]}`;
      parent.append(citation);
      lastIndex = pattern.lastIndex;
      match = pattern.exec(text);
    }

    if (lastIndex < text.length) {
      parent.append(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function modeLabel(mode) {
    if (mode === "extractive") return "Extractive";
    if (mode === "insufficient") return "Insufficient evidence";
    if (mode === "llm_text") return "Grounded";
    return "Grounded";
  }

  function appendSources(article, sources) {
    const details = document.createElement("details");
    details.className = "sources";

    const summary = document.createElement("summary");
    summary.textContent = `Retrieved sources (${sources.length})`;
    details.append(summary);

    const grid = document.createElement("div");
    grid.className = "source-grid";

    for (const source of sources) {
      const card = document.createElement("div");
      card.className = "source-card";

      const header = document.createElement("header");
      const title = document.createElement("h4");
      title.textContent = source.file_name;
      title.title = source.source_path || source.file_name;
      const page = document.createElement("span");
      page.className = "page";
      page.textContent = `p. ${source.page_number}`;
      header.append(title, page);

      const citation = document.createElement("div");
      citation.className = "citation-line";
      citation.textContent = source.citation;

      const similarity = document.createElement("progress");
      similarity.max = 1;
      similarity.value = Number(source.similarity) || 0;
      similarity.title = `Semantic similarity: ${(Number(source.similarity) || 0).toFixed(3)}`;

      const excerpt = document.createElement("p");
      excerpt.className = "excerpt";
      excerpt.textContent = source.excerpt;

      card.append(header, citation, similarity, excerpt);
      grid.append(card);
    }

    details.append(grid);
    article.append(details);
  }

  function appendAssistantMessage(data) {
    const article = document.createElement("article");
    article.className = "message assistant-message";

    const top = document.createElement("div");
    top.className = "assistant-topline";

    const badge = document.createElement("span");
    badge.className = `mode-badge ${data.insufficient ? "insufficient" : data.mode}`;
    badge.textContent = modeLabel(data.mode);

    const meta = document.createElement("span");
    meta.className = "answer-meta";
    meta.textContent = `${data.retrieved} passage${data.retrieved === 1 ? "" : "s"} · threshold ${Number(
      data.threshold
    ).toFixed(2)} · ${Math.round(data.latency_ms)} ms`;

    top.append(badge, meta);

    const body = document.createElement("div");
    body.className = "answer-body";

    if (data.insufficient) {
      const note = document.createElement("div");
      note.className = "insufficient-note";
      const text = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = "No sufficiently similar evidence";
      const detail = document.createElement("span");
      detail.textContent = data.answer;
      text.append(title, detail);
      note.append(text);
      body.append(note);
    } else {
      const lines = String(data.answer || "")
        .split(/\n+/)
        .map((line) => line.trim())
        .filter(Boolean);
      for (const line of lines) {
        const paragraph = document.createElement("p");
        appendTextWithCitations(paragraph, line);
        body.append(paragraph);
      }
    }

    article.append(top, body);
    if (Array.isArray(data.sources) && data.sources.length) {
      appendSources(article, data.sources);
    }

    els.conversation.append(article);
    scrollConversation();
  }

  function appendErrorMessage(message) {
    const article = document.createElement("article");
    article.className = "message assistant-message";
    const body = document.createElement("div");
    body.className = "answer-body";
    const text = document.createElement("p");
    text.className = "error-text";
    text.textContent = `Request failed: ${message}`;
    body.append(text);
    article.append(body);
    els.conversation.append(article);
    scrollConversation();
  }

  function setAsking(asking) {
    state.asking = asking;
    els.askButton.disabled = asking;
    els.askSpinner.hidden = !asking;
    const label = els.askButton.querySelector(".button-label");
    if (label) label.textContent = asking ? "Thinking…" : "Ask";
  }

  async function askQuestion() {
    if (state.asking) return;
    const question = els.question.value.trim();
    if (question.length < 2) {
      showToast("Enter a question with at least two characters.", "warning");
      els.question.focus();
      return;
    }

    removeEmptyState();
    appendUserMessage(question);
    els.question.value = "";
    setAsking(true);
    const loading = appendLoadingMessage();

    try {
      const data = await api("/api/ask", {
        method: "POST",
        body: JSON.stringify({
          question,
          top_k: Number(els.topK.value),
          use_llm: els.useLlm.checked,
        }),
      });
      loading.remove();
      appendAssistantMessage(data);
    } catch (error) {
      loading.remove();
      appendErrorMessage(error.message);
      showToast(error.message, "error");
    } finally {
      setAsking(false);
      els.question.focus();
    }
  }

  async function reindex() {
    if (els.reindexButton.disabled) return;
    const previous = els.reindexButton.textContent;
    els.reindexButton.disabled = true;
    els.reindexButton.textContent = "Reindexing…";
    try {
      const data = await api("/api/reindex", { method: "POST" });
      const ingest = data.ingest || {};
      showToast(
        `Reindex complete: ${formatNumber(ingest.indexed_files)} updated, ${formatNumber(
          ingest.skipped_files
        )} unchanged, ${formatNumber(ingest.deleted_files)} removed.`,
        "success"
      );
      await loadStats();
    } catch (error) {
      showToast(error.message, "error");
    } finally {
      els.reindexButton.disabled = false;
      els.reindexButton.textContent = previous;
    }
  }

  function init() {
    if (!els.askForm) return;

    els.askForm.addEventListener("submit", (event) => {
      event.preventDefault();
      askQuestion();
    });

    els.question.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        askQuestion();
      }
    });

    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    for (const eventName of ["dragenter", "dragover"]) {
      els.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        els.dropzone.classList.add("dragover");
      });
    }

    for (const eventName of ["dragleave", "dragend"]) {
      els.dropzone.addEventListener(eventName, () => {
        els.dropzone.classList.remove("dragover");
      });
    }

    els.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("dragover");
      uploadFiles(event.dataTransfer.files);
    });

    els.fileInput.addEventListener("change", () => {
      uploadFiles(els.fileInput.files);
    });

    els.reindexButton.addEventListener("click", reindex);

    window.addEventListener("dragover", (event) => event.preventDefault());
    window.addEventListener("drop", (event) => event.preventDefault());

    loadStats();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
