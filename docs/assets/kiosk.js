// The demos page's kiosk: every demo's recording, one after another, and the first again after
// the last, until it's paused. Its playlist is the page's cards, in order: each card's
// `data-src` is its recording, and its link the demo's page. The first recording is in the page
// (from the shortcode in the kiosk, which loads the player too), and each one after it is fetched
// as the one before it starts. N and P go to the next demo and the one before, and F shows the
// kiosk full screen. It's played while it's on the screen, and left alone once the reader has
// paused it. With reduced motion it waits to be played, and stays on a demo until you go on.
(() => {
  "use strict";

  const kiosk = document.querySelector(".sw-kiosk");
  const cards = Array.from(document.querySelectorAll(".sw-demo[data-src]"));
  if (!kiosk || !cards.length) return;

  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const HOLD = 1800; // (How long a recording's last screen stays, with the next one's title on it)

  // A heading's own text (without the anchor link the site adds to it)
  const own = (el) =>
    el
      ? Array.from(el.childNodes)
          .filter((node) => node.nodeType === Node.TEXT_NODE)
          .map((node) => node.textContent)
          .join("")
          .trim()
      : "";

  // The playlist: each card's recording, its demo's title and page, and the group it's in
  const demos = cards.map((card) => {
    const link = card.querySelector("a");
    const section = card.closest("section.level2");
    return {
      card,
      src: card.dataset.src,
      title: link ? link.textContent.trim() : card.dataset.src,
      href: link ? link.getAttribute("href") : "",
      group: own(section && section.querySelector("h2")),
    };
  });

  // Each recording's manifest, once it's asked for (a fetch that fails is tried again later)
  const manifests = new Map();
  const manifest = (i) => {
    const { src } = demos[i];
    if (!manifests.has(src)) {
      const loading = fetch(src).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      });
      loading.catch(() => manifests.delete(src));
      manifests.set(src, loading);
    }
    return manifests.get(src);
  };

  // The first demo's, from the shortcode, which is taken out before the player's own script
  // would set it up (at DOMContentLoaded, after this script has run)
  const inline = kiosk.querySelector(".gd-termshow");
  if (inline) {
    const data = inline.querySelector("script.gd-tp-manifest");
    try {
      manifests.set(demos[0].src, Promise.resolve(JSON.parse(data.textContent)));
    } catch (err) {
      console.warn("[demos] the kiosk's first recording isn't readable", err);
    }
    const transcript = inline.nextElementSibling;
    if (transcript && transcript.classList.contains("gd-termshow-transcript")) transcript.remove();
    inline.remove();
  }
  kiosk.textContent = "";

  /* ── The kiosk ────────────────────────────────────────────────────────────────────────── */

  const make = (tag, className, html) => {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (html) el.innerHTML = html;
    return el;
  };
  const button = (className, label, icon) => {
    const b = make("button", className, `<i class="bi bi-${icon}" aria-hidden="true"></i>`);
    b.type = "button";
    b.setAttribute("aria-label", label);
    b.title = label;
    return b;
  };

  // Above it: which demo this is, of how many, and its page; and the buttons
  const head = make("div", "sw-kiosk-head");
  const num = make("span", "sw-kiosk-num");
  const what = make("div", "sw-kiosk-what");
  const group = make("span", "sw-kiosk-group");
  const title = make("a", "sw-kiosk-title");
  what.append(group, title);
  const buttons = make("div", "sw-kiosk-buttons");
  const prev = button("sw-kiosk-prev", "The demo before (P)", "skip-start-fill");
  const next = button("sw-kiosk-next", "The next demo (N)", "skip-end-fill");
  const full = button("sw-kiosk-full", "Full screen (F)", "fullscreen");
  buttons.append(prev, next);
  if (kiosk.requestFullscreen) buttons.append(full);
  head.append(num, what, buttons);

  // The screen: the player, and the next demo's title over it while the last screen holds
  const stage = make("div", "sw-kiosk-stage");
  const upNext = make("div", "sw-kiosk-up", '<span>Next</span><strong></strong>');
  upNext.setAttribute("aria-hidden", "true");
  stage.append(upNext);

  // Below it: a bar for each demo, filling as it plays, to go to one
  const reel = make("ol", "sw-kiosk-reel");
  reel.setAttribute("aria-label", "The demos");
  const bars = demos.map((demo, i) => {
    const li = make("li");
    if (i > 0 && demo.group !== demos[i - 1].group) li.classList.add("sw-kiosk-group-start");
    const b = make("button", "", "<span></span>");
    b.type = "button";
    b.setAttribute("aria-label", demo.group ? `${demo.group}: ${demo.title}` : demo.title);
    b.title = demo.title;
    b.addEventListener("click", () => go(i));
    li.append(b);
    reel.append(li);
    return b;
  });

  // (Each key has a class, so Great Docs' look for a bare <kbd> in a page isn't put over these)
  const cap = (k) => `<kbd class="sw-kiosk-key">${k}</kbd>`;
  const keys = make(
    "p",
    "sw-kiosk-keys",
    `${cap("Space")} pauses · ${cap("N")} the next demo · ${cap("P")} the one before` +
      (kiosk.requestFullscreen ? ` · ${cap("F")} full screen` : ""),
  );
  kiosk.append(head, stage, reel, keys);
  kiosk.tabIndex = -1;
  kiosk.setAttribute("role", "region");
  kiosk.setAttribute("aria-label", "Every demo, one after another");

  // A button on each card, to play its demo in the kiosk
  demos.forEach((demo, i) => {
    const b = make("button", "sw-demo-play", '<i class="bi bi-play-fill" aria-hidden="true"></i> Play above');
    b.type = "button";
    b.setAttribute("aria-label", `Play ${demo.title} in the kiosk`);
    b.addEventListener("click", () => {
      go(i);
      kiosk.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "center" });
      kiosk.focus({ preventScroll: true });
    });
    demo.card.append(b);
  });

  /* ── Playing ──────────────────────────────────────────────────────────────────────────── */

  let at = 0; // (The demo on the screen)
  let player = null;
  let seen = false; // (Whether the kiosk is on the screen)
  let held = false; // (Whether the reader has paused it)
  let ours = false; // (Whether a play or a pause is the kiosk's own)
  let timer = 0; // (The hold on a recording's last screen)
  let raf = 0;
  let shown = 0; // (Which call to `show` is the latest, so a slow fetch for one gone by is dropped)
  let failed = 0;

  const wanted = () => seen && !held && !still && !document.hidden;
  const play = () => {
    if (!player) return;
    ours = true;
    player.play();
    ours = false;
  };
  const pause = () => {
    if (!player) return;
    ours = true;
    player.pause();
    ours = false;
  };

  // How far it is through the demos: the ones before full, this one as far as it's played
  const paint = () => {
    raf = 0;
    const p = player && player.duration ? Math.min(1, player.currentTime / player.duration) : 0;
    bars.forEach((b, i) => b.style.setProperty("--sw-p", i < at ? "1" : i === at ? p.toFixed(3) : "0"));
    if (player && !player.paused) raf = requestAnimationFrame(paint);
  };
  const follow = () => {
    if (!raf) raf = requestAnimationFrame(paint);
  };

  // The player as big as the screen has room for: as wide as it, unless that's too tall
  const fit = () => {
    const svg = player && player.querySelector(".gd-tp-svg svg");
    const box = stage.getBoundingClientRect();
    if (!svg || !box.width) return;
    const [, , w, h] = (svg.getAttribute("viewBox") || "").split(/[\s,]+/).map(Number);
    if (!w || !h) return;
    const chrome = player.getBoundingClientRect().height - svg.getBoundingClientRect().height;
    const width = Math.min(box.width, ((box.height - chrome) * w) / h);
    player.style.width = `${Math.max(120, Math.floor(width))}px`;
  };
  if ("ResizeObserver" in window) new ResizeObserver(fit).observe(stage);

  function label(i) {
    const demo = demos[i];
    num.innerHTML = `${String(i + 1).padStart(2, "0")}<span> / ${demos.length}</span>`;
    group.textContent = demo.group;
    title.textContent = demo.title;
    title.href = demo.href;
    upNext.querySelector("strong").textContent = demos[(i + 1) % demos.length].title;
    demos.forEach((d, j) => d.card.classList.toggle("sw-now", j === i));
    bars.forEach((b, j) => b.setAttribute("aria-current", j === i ? "true" : "false"));
    paint();
  }

  function mount(data) {
    const el = document.createElement("termshow-player");
    // (Not looped: at its end the kiosk goes on to the next demo)
    el.setAttribute("controls", "true");
    // Until it plays, the screen at the end of its first chapter (an agent scene's first is its
    // title, over an empty screen), rather than the empty one it starts on
    const marks = (data.chapters || []).filter((c) => c.label !== data.title);
    if (marks.length > 1) el.setAttribute("poster", String(Math.max(0, marks[1].time - 0.3)));
    const script = document.createElement("script");
    script.type = "application/json";
    script.className = "gd-tp-manifest";
    script.textContent = JSON.stringify(data);
    el.append(script);

    // (A player with its manifest inline is ready before it can be played, so it's played just
    // after)
    el.addEventListener("ready", () =>
      setTimeout(() => {
        if (el !== player) return;
        kiosk.classList.remove("sw-waiting");
        fit();
        if (wanted()) play();
        paint();
      }),
    );
    el.addEventListener("play", () => {
      if (!ours) held = false;
      clearTimeout(timer);
      kiosk.classList.remove("sw-kiosk-holding");
      follow();
    });
    el.addEventListener("pause", () => {
      // (A recording pauses at its end too, just before it ends)
      if (!ours && el.currentTime < el.duration) held = true;
      paint();
    });
    el.addEventListener("ended", () => {
      kiosk.classList.add("sw-kiosk-holding");
      if (!still) timer = setTimeout(() => show(at + 1), HOLD);
    });

    if (player) player.replaceWith(el);
    else stage.prepend(el);
    player = el;
  }

  function show(i) {
    i = (i + demos.length) % demos.length;
    clearTimeout(timer);
    kiosk.classList.remove("sw-kiosk-holding");
    at = i;
    label(i);
    const mine = ++shown;
    kiosk.classList.add("sw-waiting");
    manifest(i)
      .then((data) => {
        if (mine !== shown) return;
        failed = 0;
        mount(data);
        // (The next one, fetched while this one plays)
        manifest((i + 1) % demos.length).catch(() => {});
      })
      .catch((err) => {
        if (mine !== shown) return;
        console.warn("[demos] couldn't load", demos[i].src, err);
        // On to the next, unless none of them will load
        if (++failed < demos.length) timer = setTimeout(() => show(i + 1), HOLD);
      });
  }

  // The reader's choice of a demo, which plays (unless they've asked for reduced motion)
  function go(i) {
    held = false;
    show(i);
  }

  prev.addEventListener("click", () => go(at - 1));
  next.addEventListener("click", () => go(at + 1));

  const fullScreen = () => {
    if (document.fullscreenElement === kiosk) document.exitFullscreen();
    else kiosk.requestFullscreen().catch(() => {});
  };
  full.addEventListener("click", fullScreen);
  document.addEventListener("fullscreenchange", () => {
    const on = document.fullscreenElement === kiosk;
    full.querySelector("i").className = `bi bi-${on ? "fullscreen-exit" : "fullscreen"}`;
    full.setAttribute("aria-label", on ? "Leave full screen (F)" : "Full screen (F)");
    full.title = full.getAttribute("aria-label");
    requestAnimationFrame(fit);
  });

  // N, P and F, wherever the focus is in the kiosk. The player's own keys (Space, the arrows, and
  // [ and ] for its chapters) are kept from the site's shortcuts, where [ and ] go to the page
  // before and the next one
  kiosk.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest && e.target.closest("input, textarea, select")) return;
    const key = e.key.toLowerCase();
    if (key === "n") go(at + 1);
    else if (key === "p") go(at - 1);
    else if (key === "f" && kiosk.requestFullscreen) fullScreen();
    else {
      if (e.defaultPrevented) e.stopPropagation();
      return;
    }
    e.preventDefault();
    e.stopPropagation();
  });
  // (The site's search opens when F is let go)
  kiosk.addEventListener("keyup", (e) => {
    if (e.key.toLowerCase() === "f" && !(e.ctrlKey || e.metaKey || e.altKey)) e.stopPropagation();
  });

  // Played while it's on the screen (and the page is), and paused when it isn't
  const watched = () => {
    if (wanted()) play();
    else if (!seen || document.hidden) pause();
  };
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(
      (entries) => {
        seen = entries[entries.length - 1].isIntersecting;
        watched();
      },
      { threshold: 0.35 },
    ).observe(kiosk);
  }
  document.addEventListener("visibilitychange", watched);

  show(0);
})();
