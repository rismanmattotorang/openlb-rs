// openlb-rs website: theme, menu, copy buttons, tabs, scroll reveal and the flow in the hero.
// Without this script the page stays complete: every panel is open and the flow is a still image.
(() => {
  const root = document.documentElement;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  // theme: the choice of the reader wins over the one of the system
  const themeBtn = $("#theme");
  const label = () => themeBtn.setAttribute("aria-label", `Use ${root.dataset.theme === "dark" ? "light" : "dark"} theme`);
  label();
  themeBtn.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch { /* private mode */ }
    label();
  });

  // header and mobile menu
  const top = $(".top"), menuBtn = $("#menu"), nav = $("#nav");
  const onScroll = () => top.classList.toggle("scrolled", scrollY > 8);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  const menu = (open) => { nav.classList.toggle("open", open); menuBtn.setAttribute("aria-expanded", open); };
  menuBtn.addEventListener("click", () => menu(!nav.classList.contains("open")));
  nav.addEventListener("click", (e) => { if (e.target.closest("a")) menu(false); });
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && nav.classList.contains("open")) { menu(false); menuBtn.focus(); }
  });

  // copy buttons: lines that start with "#" and the output stay out
  $$(".copy").forEach((b) => b.addEventListener("click", async () => {
    const text = $("code", b.closest(".code")).textContent.trim();
    const say = $("span", b);
    try { await navigator.clipboard.writeText(text); say.textContent = "Copied"; }
    catch { say.textContent = "Press Ctrl+C"; getSelection().selectAllChildren($("code", b.closest(".code"))); }
    setTimeout(() => { say.textContent = "Copy"; }, 1800);
  }));

  // tabs, with the arrow keys
  $$("[role=tablist]").forEach((list) => {
    const tabs = $$("[role=tab]", list);
    const select = (t) => tabs.forEach((x) => {
      const on = x === t;
      x.setAttribute("aria-selected", on);
      x.tabIndex = on ? 0 : -1;
      document.getElementById(x.getAttribute("aria-controls")).hidden = !on;
    });
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => select(t));
      t.addEventListener("keydown", (e) => {
        const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (to === undefined) return;
        e.preventDefault();
        const next = tabs[(to + tabs.length) % tabs.length];
        select(next); next.focus();
      });
    });
    select(tabs[0]);
  });

  // reveal, and the section that is being read
  const seen = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("in-view"); seen.unobserve(e.target); }
  }), { rootMargin: "0px 0px -6% 0px" });
  $$(".rv").forEach((el) => seen.observe(el));
  const links = new Map($$('a[href^="#"]', nav).map((a) => [a.hash.slice(1), a]));
  const reading = new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    links.forEach((a) => a.removeAttribute("aria-current"));
    links.get(e.target.id)?.setAttribute("aria-current", "true");
  }), { rootMargin: "-30% 0px -65% 0px" });
  $$("main section[id]").forEach((s) => reading.observe(s));

  // hero: one period of vortex shedding, all frames in one image, faded into each other
  const canvas = $("#wake"), play = $("#play");
  const W = +canvas.dataset.w, H = +canvas.dataset.h, N = +canvas.dataset.frames, COLS = +canvas.dataset.cols;
  const PERIOD = 4200; // ms for one period
  let atlas, running = false, visible = true, at = 0, last = 0;
  const g = canvas.getContext("2d");
  const paint = () => {
    const f = (at / PERIOD) * N, a = Math.floor(f) % N, b = (a + 1) % N;
    const put = (i) => g.drawImage(atlas, (i % COLS) * W, Math.floor(i / COLS) * H, W, H, 0, 0, W, H);
    g.globalAlpha = 1; put(a);
    g.globalAlpha = f % 1; put(b);
  };
  const tick = (t) => {
    if (last && t - last < 30) { requestAnimationFrame(tick); return; } // 30 pictures a second are enough
    if (!running || !visible) { last = 0; return; }
    if (last) at = (at + t - last) % PERIOD;
    last = t;
    paint();
    requestAnimationFrame(tick);
  };
  const set = async (on) => {
    if (on && !atlas) {
      // decoded away from the main thread, so that the page stays responsive
      try { atlas = await createImageBitmap(await (await fetch(canvas.dataset.src)).blob()); } catch { return; }
    }
    running = on;
    play.setAttribute("aria-label", on ? "Pause the flow" : "Play the flow");
    $(".pause", play).style.display = on ? "" : "none";
    $(".start", play).style.display = on ? "none" : "";
    if (on) requestAnimationFrame(tick);
  };
  play.hidden = false;
  play.addEventListener("click", () => set(!running));
  new IntersectionObserver(([e]) => {
    const was = visible;
    visible = e.isIntersecting;
    if (visible && !was && running) requestAnimationFrame(tick);
  }).observe(canvas);
  set(false);
  if (!still.matches) {
    const begin = () => setTimeout(() => set(true), 300);
    if (document.readyState === "complete") begin(); else addEventListener("load", begin);
  }
})();
