// 批注模式：仅在 URL 带 ?review=1 时由 main.js 加载，配合 review_server.py 使用。
// 三种工具：
//   点选：在任意位置点一下放图钉；若先拖选了文字，则批注这段文字。
//   框选：按住鼠标拖出一个矩形区域。
//   浏览：暂停批注，正常浏览页面。
(() => {
  const API = "/api/comments";
  const H2C = "https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js";
  const BLOCKS =
    "p, li, h1, h2, h3, h4, figure, td, th, blockquote, .highlight, .todo, .abstract, .table-wrap, .meta, .links, .hero, main";

  let mode = "point";
  let items = [];

  // ---------- 小工具 ----------
  const make = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const isUI = (el) => !!el?.closest?.(".rv-ui");
  const docRect = (el) => {
    const r = el.getBoundingClientRect();
    return { x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height };
  };
  const clean = (s) => s.replace(/\s+/g, " ").trim();

  function textOf(el) {
    const c = el.cloneNode(true);
    c.querySelectorAll(".katex-mathml").forEach((n) => n.remove());
    let t = clean(c.textContent);
    if (!t && el.querySelector("img")) t = "[图片] " + el.querySelector("img").getAttribute("src");
    return t;
  }

  function cssPath(el) {
    const parts = [];
    while (el && el !== document.body && el !== document.documentElement) {
      if (el.id) {
        parts.unshift("#" + CSS.escape(el.id));
        break;
      }
      let i = 1;
      for (let s = el.previousElementSibling; s; s = s.previousElementSibling) if (s.tagName === el.tagName) i++;
      parts.unshift(`${el.tagName.toLowerCase()}:nth-of-type(${i})`);
      el = el.parentElement;
    }
    return parts.join(" > ");
  }

  function headingText(h) {
    const t = [...h.childNodes].find((n) => n.nodeType === 3 && n.textContent.trim());
    return clean(t ? t.textContent : h.textContent);
  }

  function sectionAt(docY) {
    let found = "页眉";
    document.querySelectorAll("main h2, main h3, main h4").forEach((h) => {
      if (docRect(h).y <= docY + 4) found = headingText(h);
    });
    return found;
  }

  function blockAt(clientX, clientY) {
    const el = document.elementFromPoint(clientX, clientY);
    if (!el || isUI(el)) return null;
    return el.closest(BLOCKS) || el;
  }

  // 锚点：所在块元素 + 相对位置比例，页面重排后仍能定位
  function anchorFor(block, docX, docY) {
    const r = docRect(block);
    return {
      selector: cssPath(block),
      fx: r.w ? (docX - r.x) / r.w : 0,
      fy: r.h ? (docY - r.y) / r.h : 0,
      text: textOf(block).slice(0, 80),
    };
  }

  // 点击处前后文，用于精确定位插入/修改位置
  function caretContext(clientX, clientY, block) {
    let node, off;
    if (document.caretPositionFromPoint) {
      const p = document.caretPositionFromPoint(clientX, clientY);
      if (p) [node, off] = [p.offsetNode, p.offset];
    } else if (document.caretRangeFromPoint) {
      const r = document.caretRangeFromPoint(clientX, clientY);
      if (r) [node, off] = [r.startContainer, r.startOffset];
    }
    if (!node || node.nodeType !== 3 || !block.contains(node)) return null;
    const range = document.createRange();
    range.setStart(block, 0);
    range.setEnd(node, off);
    const full = block.textContent;
    const idx = range.toString().length;
    return { before: clean(full.slice(Math.max(0, idx - 40), idx)), after: clean(full.slice(idx, idx + 40)) };
  }

  function coveredBlocks(page) {
    const hits = [];
    document.querySelectorAll("p, li, h1, h2, h3, h4, figure, th, td, .highlight, .todo, blockquote").forEach((el) => {
      if (isUI(el)) return;
      const r = docRect(el);
      const overlap = r.x < page.x + page.w && r.x + r.w > page.x && r.y < page.y + page.h && r.y + r.h > page.y;
      if (overlap && !hits.some((h) => h.contains(el))) {
        for (let i = hits.length - 1; i >= 0; i--) if (el.contains(hits[i])) hits.splice(i, 1);
        hits.push(el);
      }
    });
    return hits.slice(0, 12).map((el) => textOf(el).slice(0, 160));
  }

  // ---------- 截图（可选，失败不影响保存） ----------
  let h2cPromise = null;
  function loadH2C() {
    if (window.html2canvas) return Promise.resolve();
    h2cPromise ||= new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = H2C;
      s.onload = ok;
      s.onerror = fail;
      document.head.appendChild(s);
    });
    return h2cPromise;
  }

  async function snapshot(page, kind, point) {
    const pad = 40;
    const box =
      kind === "point"
        ? { x: point.x - 300, y: point.y - 120, w: 600, h: 240 }
        : { x: page.x - pad, y: page.y - pad, w: page.w + 2 * pad, h: page.h + 2 * pad };
    box.x = Math.max(0, box.x);
    box.y = Math.max(0, box.y);
    try {
      await loadH2C();
      const canvas = await Promise.race([
        window.html2canvas(document.body, {
          x: box.x, y: box.y, width: box.w, height: box.h, scale: 1,
          // 以整页为视口、按文档坐标裁剪，与当前滚动位置无关
          scrollX: 0, scrollY: 0,
          windowWidth: document.documentElement.clientWidth,
          windowHeight: document.documentElement.scrollHeight,
          useCORS: true, logging: false, ignoreElements: (el) => isUI(el),
        }),
        new Promise((_, fail) => setTimeout(() => fail(new Error("timeout")), 20000)),
      ]);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.strokeStyle = "#e85d04";
      ctx.lineWidth = 3;
      if (kind === "point") {
        ctx.beginPath();
        ctx.arc(point.x - box.x, point.y - box.y, 10, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.strokeRect(page.x - box.x, page.y - box.y, page.w, page.h);
      }
      return canvas.toDataURL("image/png");
    } catch (e) {
      console.warn("批注截图失败，仅保存文字信息", e);
      return null;
    }
  }

  // ---------- UI：面板 ----------
  const layer = make("div", "rv-ui rv-layer");
  document.body.appendChild(layer);

  const panel = make("div", "rv-ui rv-panel");
  const header = make("div", "rv-header");
  const title = make("span", "rv-title", "批注模式");
  const listToggle = make("button", "rv-btn", "列表");
  header.append(title, listToggle);
  const tools = make("div", "rv-tools");
  const toolBtns = {};
  [["point", "📍 点选"], ["rect", "▭ 框选"], ["off", "浏览"]].forEach(([k, label]) => {
    const b = make("button", "rv-btn", label);
    b.addEventListener("click", () => setMode(k));
    toolBtns[k] = b;
    tools.appendChild(b);
  });
  const hint = make("div", "rv-hint");
  const list = make("ol", "rv-list");
  panel.append(header, tools, hint, list);
  document.body.appendChild(panel);
  listToggle.addEventListener("click", () => panel.classList.toggle("open"));

  const HINTS = {
    point: "点任意位置放图钉，说明在这里怎么改；先拖选文字再松手，可批注这段文字。",
    rect: "按住鼠标拖出一个区域，说明这块怎么改。",
    off: "批注已暂停，可正常浏览、点图放大。",
  };
  function setMode(k) {
    mode = k;
    Object.entries(toolBtns).forEach(([key, b]) => b.classList.toggle("primary", key === k));
    document.body.classList.toggle("rv-mode-point", k === "point");
    document.body.classList.toggle("rv-mode-rect", k === "rect");
    hint.textContent = HINTS[k];
  }

  // ---------- UI：输入框 ----------
  const pop = make("div", "rv-ui rv-pop");
  const popQuote = make("div", "rv-quote");
  const textarea = make("textarea");
  textarea.placeholder = "说明怎么改…（Ctrl+Enter 保存，Esc 取消）";
  const actions = make("div", "rv-actions");
  const status = make("span", "rv-status");
  const cancelBtn = make("button", "rv-btn", "取消");
  const saveBtn = make("button", "rv-btn primary", "保存");
  actions.append(status, cancelBtn, saveBtn);
  pop.append(popQuote, textarea, actions);
  document.body.appendChild(pop);

  let draft = null;
  let ghost = null; // 草稿的临时标记

  function openPop(d, near) {
    draft = d;
    popQuote.textContent = d.preview;
    pop.style.left = Math.max(12, Math.min(near.x, scrollX + innerWidth - 400)) + "px";
    pop.style.top = near.y + 10 + "px";
    pop.classList.add("open");
    status.textContent = "";
    textarea.value = "";
    textarea.focus({ preventScroll: true });
  }

  function closePop() {
    pop.classList.remove("open");
    draft = null;
    ghost?.remove();
    ghost = null;
    getSelection().removeAllRanges();
  }

  async function save() {
    if (!draft || !textarea.value.trim()) return;
    saveBtn.disabled = true;
    status.textContent = "截图中…";
    const { preview, snapPoint, ...data } = draft;
    data.comment = textarea.value.trim();
    data.image = await snapshot(data.page, data.kind, snapPoint);
    status.textContent = "保存中…";
    try {
      const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      if (!res.ok) throw new Error((await res.json()).error || res.status);
      closePop();
      await refresh();
    } catch (err) {
      status.textContent = "";
      alert("保存失败：请确认页面是通过 review_server.py 打开的（" + err.message + "）");
    } finally {
      saveBtn.disabled = false;
    }
  }

  cancelBtn.addEventListener("click", closePop);
  saveBtn.addEventListener("click", save);
  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) save();
    if (e.key === "Escape") closePop();
  });

  function drawGhost(kind, page) {
    ghost?.remove();
    ghost = make("div", kind === "point" ? "rv-pin draft" : "rv-box draft");
    if (kind === "point") Object.assign(ghost.style, { left: page.x + "px", top: page.y + "px" });
    else Object.assign(ghost.style, { left: page.x + "px", top: page.y + "px", width: page.w + "px", height: page.h + "px" });
    layer.appendChild(ghost);
  }

  // ---------- 点选 / 选中文字 ----------
  document.addEventListener("mouseup", (e) => {
    if (mode !== "point" || e.button !== 0 || isUI(e.target) || draft) return;
    const sel = getSelection();
    const quote = clean(sel.toString());
    if (!quote) return;
    const range = sel.getRangeAt(0);
    const r = range.getBoundingClientRect();
    const page = { x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height, vw: innerWidth };
    const startEl = range.startContainer.nodeType === 3 ? range.startContainer.parentElement : range.startContainer;
    const block = startEl.closest(BLOCKS) || document.body;
    const full = block.textContent;
    const pre = document.createRange();
    pre.setStart(block, 0);
    pre.setEnd(range.startContainer, range.startOffset);
    const idx = pre.toString().length;
    const raw = range.toString();
    const d = {
      kind: "text",
      section: sectionAt(page.y),
      anchor: anchorFor(block, page.x, page.y),
      size: { w: page.w, h: page.h },
      page,
      context: {
        quote: quote.slice(0, 1000),
        before: clean(full.slice(Math.max(0, idx - 40), idx)),
        after: clean(full.slice(idx + raw.length, idx + raw.length + 40)),
      },
      preview: "选中文字：「" + quote.slice(0, 80) + (quote.length > 80 ? "…" : "") + "」",
    };
    d.suppressClick = true;
    drawGhost("rect", page);
    openPop(d, { x: page.x, y: page.y + page.h });
  });

  document.addEventListener(
    "click",
    (e) => {
      if (mode === "off" || isUI(e.target)) return;
      e.preventDefault();
      e.stopPropagation();
      if (mode !== "point") return;
      if (draft) {
        if (draft.suppressClick) delete draft.suppressClick; // 选中文字后的那次 click
        else closePop();
        return;
      }
      const block = blockAt(e.clientX, e.clientY);
      if (!block) return;
      const x = e.clientX + scrollX, y = e.clientY + scrollY;
      const ctx = caretContext(e.clientX, e.clientY, block);
      const page = { x, y, w: 0, h: 0, vw: innerWidth };
      const img = e.target.closest("img");
      const d = {
        kind: "point",
        section: sectionAt(y),
        anchor: anchorFor(block, x, y),
        page,
        context: ctx || (img ? { image: img.getAttribute("src") } : {}),
        snapPoint: { x, y },
        preview: ctx
          ? `插入点：…${ctx.before.slice(-20)} ▍ ${ctx.after.slice(0, 20)}…`
          : `位置：${sectionAt(y)}${img ? " · 图片 " + img.getAttribute("src").split("/").pop() : ""}`,
      };
      drawGhost("point", page);
      openPop(d, { x, y });
    },
    true
  );

  // ---------- 框选 ----------
  let dragStart = null;
  document.addEventListener("mousedown", (e) => {
    if (mode !== "rect" || e.button !== 0 || isUI(e.target)) return;
    if (draft) closePop();
    e.preventDefault();
    dragStart = { x: e.clientX + scrollX, y: e.clientY + scrollY };
    drawGhost("rect", { ...dragStart, w: 0, h: 0 });
  });
  document.addEventListener("mousemove", (e) => {
    if (!dragStart || !ghost) return;
    const x = e.clientX + scrollX, y = e.clientY + scrollY;
    Object.assign(ghost.style, {
      left: Math.min(x, dragStart.x) + "px", top: Math.min(y, dragStart.y) + "px",
      width: Math.abs(x - dragStart.x) + "px", height: Math.abs(y - dragStart.y) + "px",
    });
  });
  document.addEventListener("mouseup", (e) => {
    if (!dragStart) return;
    const x = e.clientX + scrollX, y = e.clientY + scrollY;
    const page = {
      x: Math.min(x, dragStart.x), y: Math.min(y, dragStart.y),
      w: Math.abs(x - dragStart.x), h: Math.abs(y - dragStart.y), vw: innerWidth,
    };
    dragStart = null;
    if (page.w < 8 || page.h < 8) {
      ghost?.remove();
      ghost = null;
      return;
    }
    const block = blockAt(page.x - scrollX + 2, page.y - scrollY + 2) || document.querySelector("main");
    const covered = coveredBlocks(page);
    const d = {
      kind: "rect",
      section: sectionAt(page.y),
      anchor: anchorFor(block, page.x, page.y),
      size: { w: page.w, h: page.h },
      page,
      context: { covered },
      preview: `框选区域 ${Math.round(page.w)}×${Math.round(page.h)}，覆盖：${covered[0]?.slice(0, 50) || "（空白区域）"}${covered.length > 1 ? ` 等 ${covered.length} 处` : ""}`,
    };
    openPop(d, { x: page.x, y: page.y + page.h });
  });

  // ---------- 渲染已有批注 ----------
  function positionOf(c) {
    let el = null;
    try {
      el = c.anchor?.selector && document.querySelector(c.anchor.selector);
    } catch {}
    if (!el) return { x: c.page.x, y: c.page.y };
    const r = docRect(el);
    return { x: r.x + c.anchor.fx * r.w, y: r.y + c.anchor.fy * r.h };
  }

  function render() {
    layer.querySelectorAll(".rv-mark").forEach((n) => n.remove());
    items.forEach((c, i) => {
      // 已处理的批注不再在页面上画框，只保留在列表里
      if (c.status === "done") return;
      const p = positionOf(c);
      const done = false;
      const mark = make("div", "rv-mark");
      mark.dataset.id = c.id;
      if (c.kind === "point") {
        mark.classList.add("rv-pin");
        Object.assign(mark.style, { left: p.x + "px", top: p.y + "px" });
      } else {
        mark.classList.add("rv-box");
        Object.assign(mark.style, { left: p.x + "px", top: p.y + "px", width: c.size.w + "px", height: c.size.h + "px" });
      }
      if (done) mark.classList.add("done");
      const badge = make("span", "rv-badge", String(i + 1));
      badge.title = c.comment + (c.reply ? "\n回复：" + c.reply : "");
      mark.appendChild(badge);
      layer.appendChild(mark);
    });
  }

  async function refresh() {
    try {
      const res = await fetch(API);
      if (!res.ok) throw new Error(res.status);
      items = await res.json();
    } catch {
      title.textContent = "批注模式（未连接 review_server.py）";
      return;
    }
    const open = items.filter((c) => c.status !== "done").length;
    title.textContent = `批注模式 · ${open} 条未处理`;
    render();

    list.replaceChildren();
    const ICON = { point: "📍", rect: "▭", text: "✎" };
    items.forEach((c, i) => {
      const li = make("li", c.status === "done" ? "done" : "");
      li.append(
        make("div", "rv-meta", `#${i + 1} ${ICON[c.kind] || ""} ${c.section || ""}${c.status === "done" ? " · 已处理" : ""}`),
        make("div", "rv-text", c.comment)
      );
      if (c.reply) li.appendChild(make("div", "rv-reply", "回复：" + c.reply));
      const del = make("button", "rv-btn small", "删除");
      del.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm("删除这条批注？")) return;
        await fetch(`${API}/${encodeURIComponent(c.id)}`, { method: "DELETE" });
        refresh();
      });
      li.appendChild(del);
      li.addEventListener("click", () => {
        const p = positionOf(c);
        scrollTo({ top: p.y - innerHeight / 3, behavior: "smooth" });
        const m = layer.querySelector(`.rv-mark[data-id="${c.id}"]`);
        m?.classList.add("flash");
        setTimeout(() => m?.classList.remove("flash"), 1400);
      });
      list.appendChild(li);
    });
  }

  addEventListener("resize", render);
  addEventListener("load", render);
  document.querySelectorAll("img").forEach((img) => img.addEventListener("load", render));
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA") return;
    if (e.key === "1") setMode("point");
    if (e.key === "2") setMode("rect");
    if (e.key === "3") setMode("off");
  });

  setMode("point");
  refresh();
})();
