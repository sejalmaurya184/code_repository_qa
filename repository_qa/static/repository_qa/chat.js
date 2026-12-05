// All user/model/repository text is inserted with textContent (never innerHTML) so it cannot inject HTML.
(function () {
  const thread = document.getElementById("thread");
  const form = document.getElementById("ask-form");
  const input = document.getElementById("question");
  const send = document.getElementById("send");

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function sourceCard(ev) {
    const card = el("div", "src-card");
    const head = el("div", "src-head");
    const left = el("span");
    left.appendChild(el("strong", null, ev.file_path));
    left.appendChild(el("span", "text-muted", `  ${ev.symbol_name} (${ev.symbol_type}) · lines ${ev.start_line}-${ev.end_line}`));
    head.appendChild(left);
    const right = el("span");
    if (ev.dense_score !== null && ev.dense_score !== undefined) right.appendChild(el("span", "badge text-bg-light border me-2", `similarity ${Number(ev.dense_score).toFixed(2)}`));
    if (ev.url && ev.url.startsWith("https://github.com/")) {
      const a = el("a", null, "open on GitHub");
      a.href = ev.url; a.target = "_blank"; a.rel = "noopener noreferrer";
      right.appendChild(a);
    }
    head.appendChild(right);
    card.appendChild(head);
    const pre = el("pre", "src-code");
    pre.appendChild(el("code", null, ev.source_text + (ev.truncated ? "\n... [truncated]" : "")));
    card.appendChild(pre);
    return card;
  }

  function render(item) {
    if (item.question) thread.appendChild(el("div", "qa-q", item.question));
    const box = el("div", "qa-a");
    if (item.error) {
      box.appendChild(el("div", "text-danger", item.error));
    } else {
      if (!item.sufficient_evidence) box.appendChild(el("span", "badge text-bg-warning mb-2", "Not enough evidence found"));
      box.appendChild(el("div", "answer", item.answer));
      if (item.warning) box.appendChild(el("div", "alert alert-warning py-1 px-2 mt-2 mb-0 small", item.warning));
      if (item.confidence_note) box.appendChild(el("div", "small text-muted mt-2", "Confidence: " + item.confidence_note));
      if (item.limitations) box.appendChild(el("div", "small text-muted", "Limitations: " + item.limitations));
      if (item.evidence && item.evidence.length) {
        box.appendChild(el("div", "small fw-bold mt-3", "Sources"));
        item.evidence.forEach(ev => box.appendChild(sourceCard(ev)));
      }
    }
    thread.appendChild(box);
    box.scrollIntoView({behavior: "smooth", block: "nearest"});
    return box;
  }

  try {
    JSON.parse(document.getElementById("history-data").textContent).forEach(render);
  } catch (e) { /* no history */ }

  if (!form) return;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    const body = new FormData(form);
    send.disabled = true; input.disabled = true;
    const qBox = el("div", "qa-q", q); thread.appendChild(qBox);
    const wait = el("div", "qa-a text-muted"); wait.appendChild(el("span", "spinner-text", "Searching the code")); thread.appendChild(wait);
    wait.scrollIntoView({behavior: "smooth", block: "nearest"});
    try {
      const resp = await fetch(window.ASK_URL, {method: "POST", body, headers: {"X-CSRFToken": body.get("csrfmiddlewaretoken")}});
      const data = await resp.json();
      wait.remove();
      render(resp.ok ? {answer: data.answer, evidence: data.evidence, warning: data.warning, limitations: data.limitations,
                        confidence_note: data.confidence_note, sufficient_evidence: data.sufficient_evidence}
                     : {error: data.error || "Request failed."});
      if (resp.ok) input.value = "";
    } catch (err) {
      wait.remove(); render({error: "Network error. Is the server still running?"});
    } finally {
      send.disabled = false; input.disabled = false; input.focus();
    }
  });
})();
