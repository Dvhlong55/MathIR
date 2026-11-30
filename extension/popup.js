const apiUrlInput = document.getElementById("apiUrl");
const queryInput = document.getElementById("queryInput");
const searchBtn = document.getElementById("searchBtn");
const statusEl = document.getElementById("status");
const normalizedBox = document.getElementById("normalizedBox");
const resultsEl = document.getElementById("results");

function setStatus(text, tone = "") {
  statusEl.textContent = text;
  statusEl.className = tone;
}

function cleanLatexForKatex(raw) {
  const s = (raw || "").trim();
  if (s.startsWith("$$") && s.endsWith("$$") && s.length > 4) return s.slice(2, -2).trim();
  if (s.startsWith("$") && s.endsWith("$") && s.length > 2) return s.slice(1, -1).trim();
  if (s.startsWith("\\(") && s.endsWith("\\)") && s.length > 4) return s.slice(2, -2).trim();
  if (s.startsWith("\\[") && s.endsWith("\\]") && s.length > 4) return s.slice(2, -2).trim();
  return s;
}

function renderLatex(container, rawLatex) {
  const tex = cleanLatexForKatex(rawLatex);
  if (typeof katex !== "undefined" && tex) {
    try {
      katex.render(tex, container, { throwOnError: false, displayMode: false });
      return;
    } catch {
      // Fallback sang text thuần nếu LaTeX không chuẩn
    }
  }
  container.textContent = rawLatex || "";
}

function extractPageSelection() {
  const sel = window.getSelection ? window.getSelection() : null;
  if (!sel || sel.rangeCount === 0) return "";
  const rawText = sel.toString().trim();
  if (!rawText) return "";
  try {
    const frag = sel.getRangeAt(0).cloneContents();
    const mathEls = frag.querySelectorAll(".katex, mjx-container");
    if (mathEls.length > 0) {
      for (const el of mathEls) {
        const ann = el.querySelector('annotation[encoding="application/x-tex"]');
        if (ann && ann.textContent) {
          el.replaceWith(` $${ann.textContent.trim()}$ `);
        }
      }
      const mixed = (frag.textContent || "").replace(/\s+/g, " ").trim();
      if (mixed) return mixed;
    }
  } catch {
    // Bỏ qua nếu DOM selection không hỗ trợ cloneContents
  }
  return rawText;
}

async function grabTabSelection() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    const frames = await chrome.scripting.executeScript({
      target: { tabId: tab.id, allFrames: true },
      func: extractPageSelection,
    });
    const picked = frames.map((f) => f.result).find((t) => typeof t === "string" && t.length > 0);
    if (picked) {
      queryInput.value = picked;
      setStatus("Đã lấy đoạn bôi đen từ trang — đang tìm...", "ok");
      runSearch();
    } else {
      setStatus("Bôi đen trên web rồi mở lại, hoặc nhập/dán công thức.");
    }
  } catch {
    setStatus("Trang PDF/hệ thống chặn đọc tự động — hãy Ctrl+C rồi Ctrl+V vào ô trên.");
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

  setStatus(`Tìm thấy ${items.length} kết quả.`, "ok");
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "card";

    const head = document.createElement("div");
    head.className = "card-head";
    const docSpan = document.createElement("span");
    docSpan.className = "doc-id";
    docSpan.title = item.doc_id || "";
    docSpan.textContent = `#${item.doc_id || "unknown"}`;

    const badges = document.createElement("div");
    badges.className = "badges";
    const scoreBadge = document.createElement("span");
    scoreBadge.className = "badge";
    const pct = typeof item.final_score === "number" ? `${(item.final_score * 100).toFixed(1)}%` : "-";
    scoreBadge.textContent = `Score ${pct}`;
    badges.appendChild(scoreBadge);

    if (item.cas_equivalent) {
      const casBadge = document.createElement("span");
      casBadge.className = "badge cas";
      casBadge.textContent = "CAS ✓";
      badges.appendChild(casBadge);
    }
    head.append(docSpan, badges);

    const mathBox = document.createElement("div");
    mathBox.className = "math-box";
    renderLatex(mathBox, item.latex || "");

    const foot = document.createElement("div");
    foot.className = "card-foot";
    if (Array.isArray(item.gate_reasons) && item.gate_reasons.length) {
      const reasons = document.createElement("span");
      reasons.className = "reasons";
      reasons.textContent = item.gate_reasons.join(", ");
      foot.appendChild(reasons);
    }

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.textContent = "Copy LaTeX";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(item.latex || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy LaTeX"; }, 1200);
      } catch {
        copyBtn.textContent = "Lỗi copy";
      }
    });
    foot.appendChild(copyBtn);

    card.append(head, mathBox, foot);
    resultsEl.appendChild(card);
  }
}

async function runSearch() {
  const query = queryInput.value.trim();
  const endpoint = apiUrlInput.value.trim();
  if (!query) {
    setStatus("Vui lòng nhập hoặc bôi đen câu hỏi/công thức.", "error");
    return;
  }
  if (!endpoint) {
    setStatus("Thiếu địa chỉ API Endpoint.", "error");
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
    setStatus(`Lỗi gọi API: ${err.message}`, "error");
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
