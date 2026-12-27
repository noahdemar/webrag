// First-visit panel: what is being downloaded, how far along it is, and what already works.
const STEPS = [
  ["reader", "Document reader"],
  ["names", "Name finder"],
];
const FLAG = "ls-setup-done";

export class Setup {
  /** On later visits it stays hidden unless loading drags on. */
  constructor(root) {
    this.root = root;
    this.first = true;
    try { this.first = localStorage.getItem(FLAG) !== "1"; } catch { /* no storage */ }
    this.steps = { reader: { state: "download", p: 0 }, names: { state: "wait", p: 0 } };
    root.innerHTML = `<div class="setup-title" role="status"></div><p class="setup-sub"></p><ol>${STEPS.map(([id, name]) => `
      <li data-step="${id}"><i class="setup-mark" aria-hidden="true"></i>
        <b>${name}</b><span class="setup-state"></span>
        <div class="bar" role="progressbar" aria-label="${name}" aria-valuemin="0" aria-valuemax="100"><i></i></div></li>`).join("")}</ol>
      <button class="btn primary hidden">Try again</button>`;
    root.querySelector("button").onclick = () => location.reload();
    if (this.first) this.show();
    else this.late = setTimeout(() => this.show(), 3000);      // the files were cleared, or the connection is slow
    this.draw();
  }
  show() { this.root.classList.remove("hidden"); }

  /** state: wait | download | start | ready | error; p: 0..1 while downloading */
  set(id, state, p = 0) {
    const s = this.steps[id];
    if (s.state === state && Math.floor(s.p * 100) === Math.floor(p * 100)) return;
    Object.assign(s, { state, p });
    if (id === "reader" && (state === "ready" || state === "error")) {
      clearTimeout(this.late);
      if (state === "error") this.show();
      else if (!this.first) this.root.classList.add("hidden");
    }
    if (id === "names" && state === "ready" && this.steps.reader.state === "ready") {
      try { localStorage.setItem(FLAG, "1"); } catch { /* no storage */ }
      setTimeout(() => this.root.classList.add("hidden"), 5000);
    }
    this.draw();
  }

  draw() {
    const { reader, names } = this.steps, q = (s) => this.root.querySelector(s);
    const [title, sub] = reader.state === "error"
      ? ["Setup failed", "Check your connection."]
      : reader.state !== "ready"
        ? [this.first ? "First-time setup" : "Loading", `${this.first ? "About 60 MB, once. " : ""}You can add documents now.`]
        : names.state === "error" ? ["Ready to read and search", "Names won't be found this time."]
          : names.state === "ready" ? ["Setup finished", ""] : ["Ready to read and search", ""];
    // only touch what changed: the title is announced by screen readers
    const put = (el, t) => { if (el.textContent !== t) el.textContent = t; };
    put(q(".setup-title"), title); put(q(".setup-sub"), sub);
    q("button").classList.toggle("hidden", reader.state !== "error");
    for (const [id] of STEPS) {
      const { state, p } = this.steps[id], li = q(`[data-step="${id}"]`), pct = Math.floor(p * 100), bar = li.querySelector(".bar");
      li.dataset.state = state;
      put(li.querySelector(".setup-state"), { wait: "Up next", download: `Downloading ${pct}%`, start: "Starting…", ready: "Ready", error: "Didn't load" }[state]);
      bar.firstElementChild.style.width = state === "download" ? `${pct}%` : "";
      state === "download" ? bar.setAttribute("aria-valuenow", pct) : bar.removeAttribute("aria-valuenow");
    }
  }
}
