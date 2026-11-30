const apiUrlInput = document.getElementById("apiUrl");
const queryInput = document.getElementById("queryInput");
const searchBtn = document.getElementById("searchBtn");
const statusEl = document.getElementById("status");
const normalizedBox = document.getElementById("normalizedBox");
const resultsEl = document.getElementById("results");

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.className = isError ? "error" : "";
}

async function grabTabSelection() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => (window.getSelection ? window.getSelection().toString().trim() : ""),
    });
    if (result) {
      queryInput.value = result;
      setStatus("Đã lấy nội dung bôi đen từ trang.");
    }
  } catch {
    // Chrome PDF viewer hoặc trang hệ thống chặn script injection; dùng nhập/dán thủ công.
  }
}

function renderResults(data) {
  resultsEl.replaceChildren();
  if (data.normalized_query) {
    normalizedBox.hidden = false;
    normalizedBox.textContent = `EN: ${data.normalized_query}`;
  } else {
    normalizedBox.hidden = true;
  }

  const items = data.results || [];
  if (!items.length) {
    setStatus("Không tìm thấy kết quả phù hợp.");
    return;
  }

  setStatus(`Tìm thấy ${items.length} kết quả.`);
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "card";

    const head = document.createElement("div");
    head.className = "card-head";
    const docSpan = document.createElement("span");
    docSpan.textContent = item.doc_id || "unknown";
    const scoreSpan = document.createElement("span");
    scoreSpan.className = "score";
    const casTag = item.cas_equivalent ? " | CAS ✓" : "";
    scoreSpan.textContent = `Final: ${item.final_score ?? "-"} (N: ${item.neural_score ?? "-"})${casTag}`;
    head.append(docSpan, scoreSpan);

    const latex = document.createElement("div");
    latex.className = "latex";
    latex.textContent = item.latex || "";

    card.append(head, latex);

    if (Array.isArray(item.gate_reasons) && item.gate_reasons.length) {
      const reasons = document.createElement("div");
      reasons.className = "reasons";
      reasons.textContent = item.gate_reasons.join("; ");
      card.append(reasons);
    }

    resultsEl.append(card);
  }
}

async function runSearch() {
  const query = queryInput.value.trim();
  const endpoint = apiUrlInput.value.trim();
  if (!query) {
    setStatus("Vui lòng nhập hoặc bôi đen câu hỏi/công thức.", true);
    return;
  }
  if (!endpoint) {
    setStatus("Thiếu địa chỉ API Endpoint.", true);
    return;
  }

  searchBtn.disabled = true;
  setStatus("Đang tìm kiếm...");
  normalizedBox.hidden = true;
  resultsEl.replaceChildren();

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 10 }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    renderResults(data);
  } catch (err) {
    setStatus(`Lỗi gọi API: ${err.message}`, true);
  } finally {
    searchBtn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  grabTabSelection();
  queryInput.focus();
});

searchBtn.addEventListener("click", runSearch);
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    runSearch();
  }
});
