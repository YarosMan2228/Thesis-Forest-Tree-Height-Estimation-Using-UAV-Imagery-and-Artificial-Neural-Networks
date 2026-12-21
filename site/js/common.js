/* Language switch, header and the help chat shared by the app and help pages. */
(() => {
  "use strict";
  const I18N = window.TVT_I18N, LANGS = ["en", "lv", "ru"], KEY = "tvt-lang";
  const listeners = [];
  let lang = "en", faq = null;

  const pick = () => {
    let l = (location.hash || "").slice(1);
    if (!LANGS.includes(l)) { try { l = localStorage.getItem(KEY) || ""; } catch (e) { l = ""; } }
    if (!LANGS.includes(l)) { const n = (navigator.language || "en").slice(0, 2).toLowerCase(); l = LANGS.includes(n) ? n : "en"; }
    return l;
  };
  const t = (k) => { const v = I18N[lang][k]; return v === undefined ? I18N.en[k] : v; };

  function apply(l) {
    lang = LANGS.includes(l) ? l : "en";
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach((e) => { const v = t(e.dataset.i18n); if (typeof v === "string") e.innerHTML = v; });
    document.querySelectorAll("[data-i18n-ph]").forEach((e) => { e.placeholder = t(e.dataset.i18nPh); });
    document.querySelectorAll("[data-i18n-aria]").forEach((e) => {
      e.setAttribute("aria-label", t(e.dataset.i18nAria));
      if (e.tagName === "BUTTON") e.title = t(e.dataset.i18nAria);  // a tooltip for icon buttons only
    });
    document.querySelectorAll(".langs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
    try { localStorage.setItem(KEY, lang); } catch (e) {}
    listeners.forEach((fn) => fn(lang));
  }

  // ------------------------------------------------------------ help knowledge base and matching
  const norm = (s) => s.toLowerCase().normalize("NFKC").replace(/<[^>]+>/g, " ").replace(/[.,!?;:()«»"“”„'’\/\\–—-]/g, " ").replace(/\s+/g, " ").trim();
  function score(item, text) {
    const words = text.split(" ").filter((w) => w.length > 3);
    let best = 0;
    for (const l of LANGS) {
      let s = 0;
      for (const k of item.keywords[l] || []) if (text.includes(k.toLowerCase())) s += k.length > 5 ? 2 : 1;
      const q = norm(item.q[l] || "");
      for (const w of words) if (q.includes(w)) s += 0.5;
      best = Math.max(best, s);
    }
    return best;
  }
  function match(question) {
    if (!faq) return null;
    const text = norm(question);
    const ranked = faq.items.map((it) => [score(it, text), it]).sort((a, b) => b[0] - a[0]);
    return ranked[0] && ranked[0][0] >= 1 ? ranked[0][1] : null;
  }
  const byId = (id) => faq && faq.items.find((it) => it.id === id);
  async function loadFaq() {
    if (faq) return faq;
    try { const r = await fetch("helpdata/faq.json"); faq = await r.json(); } catch (e) { faq = null; }
    return faq;
  }

  // ------------------------------------------------------------ chat widget
  function chat(suggestIds) {
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "chat-btn"; btn.id = "chat-open";
    btn.innerHTML = '<span class="q">?</span><span data-i18n="chat_open"></span>';
    const panel = document.createElement("section");
    panel.className = "chat"; panel.hidden = true; panel.dataset.i18nAria = "chat_label";
    panel.innerHTML = '<header><b data-i18n="chat_title"></b><button type="button" id="chat-close" data-i18n-aria="chat_close">×</button></header>' +
      '<div class="log" id="chat-log" aria-live="polite"></div>' +
      '<form id="chat-form"><input id="chat-input" type="text" autocomplete="off" data-i18n-ph="chat_placeholder" data-i18n-aria="chat_placeholder">' +
      '<button type="submit" data-i18n="chat_send"></button></form>';
    document.body.append(btn, panel);
    const log = panel.querySelector("#chat-log");
    const add = (cls, html) => { const d = document.createElement("div"); d.className = "msg " + cls; d.innerHTML = html; log.append(d); log.scrollTop = log.scrollHeight; return d; };
    const chips = (ids) => {
      const wrap = document.createElement("div"); wrap.className = "sugg";
      ids.map(byId).filter(Boolean).forEach((it) => {
        const b = document.createElement("button"); b.type = "button"; b.textContent = it.q[lang];
        b.addEventListener("click", () => ask(it.q[lang], it)); wrap.append(b);
      });
      log.append(wrap); log.scrollTop = log.scrollHeight;
    };
    function greet() { log.replaceChildren(); add("bot", t("chat_hello")); chips(suggestIds); }
    function ask(text, known) {
      add("me", text.replace(/[<>&]/g, (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;" }[c])));
      const it = known || match(text);
      if (!it) { add("bot", t("chat_nomatch")); chips(suggestIds); return; }
      add("bot", it.a[lang]);
      const related = faq.items.filter((x) => x.group === it.group && x.id !== it.id).slice(0, 2).map((x) => x.id);
      if (related.length) { add("bot", t("chat_related")); chips(related); }
    }
    btn.addEventListener("click", async () => {
      panel.hidden = !panel.hidden;
      if (!panel.hidden) { await loadFaq(); if (!log.childElementCount) greet(); panel.querySelector("#chat-input").focus(); }
    });
    panel.querySelector("#chat-close").addEventListener("click", () => { panel.hidden = true; btn.focus(); });
    panel.querySelector("#chat-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const inp = panel.querySelector("#chat-input"), q = inp.value.trim();
      if (!q) return;
      inp.value = ""; await loadFaq(); ask(q);
    });
    listeners.push(() => { if (log.childElementCount) greet(); });
  }

  document.querySelectorAll(".langs button").forEach((b) => b.addEventListener("click", () => {
    apply(b.dataset.lang);
    try { history.replaceState(null, "", location.pathname + location.search + "#" + b.dataset.lang); } catch (e) {}
  }));
  window.TVT = { t, get lang() { return lang; }, onLang: (fn) => listeners.push(fn), apply, pick, chat, loadFaq, match, byId };
})();
