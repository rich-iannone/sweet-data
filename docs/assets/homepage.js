// The homepage: the install command copied, each section's eyebrow, things rising into view,
// the stats counted up, the one line typed in each place it's written, and the recordings,
// each loaded as it nears the screen, played while it's on it, and with its chapters listed
// below it to jump to. With reduced motion, everything is shown in place at once, and the
// recordings wait to be played.
(() => {
  "use strict";

  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const out = (k) => 1 - (1 - k) ** 3;
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // Things to do as an element comes into view (once, or each time it comes and goes)
  const watch = (el, enter, leave = null, options = { threshold: 0.2 }) => {
    if (!("IntersectionObserver" in window)) {
      enter();
      return;
    }
    const io = new IntersectionObserver((entries) => {
      const seen = entries[entries.length - 1].isIntersecting;
      if (seen) {
        enter();
        if (!leave) io.disconnect();
      } else if (leave) {
        leave();
      }
    }, options);
    io.observe(el);
  };

  function copy(button, text) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(() => {
      const icon = button.querySelector("i");
      if (icon) icon.className = "bi bi-clipboard-check";
      button.classList.add("sw-copied");
      setTimeout(() => {
        if (icon) icon.className = "bi bi-clipboard";
        button.classList.remove("sw-copied");
      }, 1600);
    });
  }

  /* ── Sections ─────────────────────────────────────────────────────────────────────────── */

  // Each section's eyebrow: its number, a line of icing with a drip off it, and its subject
  function eyebrows() {
    let n = 0;
    for (const section of document.querySelectorAll("section.sw-heading")) {
      const heading = section.querySelector(":scope > h2");
      if (!heading) continue;
      n += 1;
      const brow = document.createElement("div");
      brow.className = "sw-eyebrow";
      brow.setAttribute("aria-hidden", "true");
      brow.innerHTML =
        `<span class="sw-eyebrow-num">${String(n).padStart(2, "0")}</span>` +
        '<svg viewBox="0 0 46 14"><path d="M1 3H18c1.6 0 2.4.8 2.4 2.4V9.6a2.3 2.3 0 0 0 4.6 0V5.4c0-1.6.8-2.4 2.4-2.4H45"/></svg><span></span>';
      brow.lastChild.textContent = section.dataset.eyebrow || "";
      section.insertBefore(brow, heading);
    }
  }

  // Rising into place: the lead, the calls to action and the stats first, then each section's
  // parts (and each card) as they come into view
  function rise() {
    if (still || !("IntersectionObserver" in window)) return;
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          entry.target.classList.add("sw-in");
          io.unobserve(entry.target);
        }
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 },
    );
    const arm = (el, delay) => {
      el.classList.add("sw-rise");
      el.style.setProperty("--sw-delay", String(delay));
      io.observe(el);
    };
    for (const section of document.querySelectorAll("section.sw-heading")) {
      section.classList.add("sw-armed");
      let k = 0;
      for (const child of section.children) {
        const cards = child.classList.contains("sw-cards") ? child : child.querySelector(":scope > .sw-cards");
        if (cards) {
          Array.from(cards.children).forEach((card, j) => arm(card, (j % 3) * 90));
        } else {
          arm(child, Math.min(k, 4) * 80);
          k += 1;
        }
      }
    }
    window.addEventListener("beforeprint", () => {
      for (const el of document.querySelectorAll(".sw-rise")) el.classList.add("sw-in");
    });
  }

  /* ── The stats ────────────────────────────────────────────────────────────────────────── */

  function stats() {
    const bar = document.querySelector(".sw-stats");
    if (!bar || still) return;
    const nums = Array.from(bar.querySelectorAll(".sw-stat-num[data-count]")).map((el) => ({
      el,
      to: Number(el.dataset.count),
      suffix: el.dataset.suffix || "",
    }));
    const show = (n, v) => {
      n.el.textContent = Math.round(v).toLocaleString("en-US") + n.suffix;
    };
    for (const n of nums) show(n, 0);
    bar.style.setProperty("--sw-drawn", "0");
    watch(bar, () => {
      bar.style.setProperty("--sw-drawn", "1");
      const t0 = performance.now() + 300;
      const tick = (now) => {
        const k = clamp((now - t0) / 1500, 0, 1);
        for (const n of nums) show(n, n.to * out(k));
        if (k < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
  }

  /* ── One line, everywhere ─────────────────────────────────────────────────────────────── */

  // The same step typed into each place a step is written, one after another
  const LINES = [
    "filter fare >= 0",
    "sort -fare, borough",
    "mutate per_mile = fare / distance",
    "dedupe on trip_id",
    "aggregate by borough: trips = count()",
  ];

  function lines() {
    const box = document.querySelector(".sw-lines");
    if (!box || still) return;
    const spots = Array.from(box.querySelectorAll(".sw-line"));
    let on = false;
    let running = false;
    const type = async () => {
      running = true;
      let i = 0;
      while (on) {
        await sleep(2600);
        if (!on) break;
        i = (i + 1) % LINES.length;
        const line = LINES[i];
        box.classList.add("sw-typing");
        for (let n = spots[0].textContent.length; n >= 0 && on; n -= 2) {
          for (const s of spots) s.textContent = s.textContent.slice(0, n);
          await sleep(16);
        }
        for (let n = 1; n <= line.length && on; n++) {
          for (const s of spots) s.textContent = line.slice(0, n);
          await sleep(38);
        }
        for (const s of spots) s.textContent = line;
        box.classList.remove("sw-typing");
      }
      running = false;
    };
    watch(
      box,
      () => {
        on = true;
        if (!running) type();
      },
      () => {
        on = false;
      },
      { threshold: 0.4 },
    );
  }

  /* ── The recordings ───────────────────────────────────────────────────────────────────── */

  const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // A chapter's label, with the key it starts with (an agent scene's "a  ·  ...") as a key,
  // and said once when the caption starts with it too ("a  ·  a accepts it"). (The key has a
  // class, so Great Docs' look for a bare <kbd> in a page isn't put over this list's own)
  const label = (text) => {
    const [key, rest] = text.split("  ·  ");
    if (rest === undefined) return escape(text);
    const said = rest.toLowerCase().startsWith(key.toLowerCase() + " ");
    const caption = escape(said ? rest.slice(key.length + 1) : rest);
    return `<kbd class="sw-ch-key">${escape(key)}</kbd> ${caption}`;
  };

  function screen(box) {
    let player = null;
    let seen = false;
    let marks = [];
    let items = [];
    let raf = 0;

    // Which chapter the player is in, and how far into it
    const follow = () => {
      raf = 0;
      if (!player || !marks.length) return;
      const t = player.currentTime;
      const duration = player.duration;
      let at = 0;
      for (let i = 0; i < marks.length; i++) if (marks[i].time <= t + 0.05) at = i;
      items.forEach((li, i) => {
        li.classList.toggle("sw-now", i === at);
        const end = i + 1 < marks.length ? marks[i + 1].time : duration;
        const p = i < at ? 0 : i === at ? clamp((t - marks[i].time) / (end - marks[i].time), 0, 1) : 0;
        li.firstChild.style.setProperty("--sw-p", p.toFixed(3));
      });
      if (!player.paused) raf = requestAnimationFrame(follow);
    };
    const playing = () => {
      if (!raf) raf = requestAnimationFrame(follow);
    };

    const load = () =>
      fetch(box.dataset.src)
        .then((r) => r.json())
        .then((manifest) => {
          // Its chapters, to list below it (an agent scene's first is its title, which is said
          // above, over an empty screen)
          const chapters = manifest.chapters || [];
          marks = chapters.filter((c) => c.label !== manifest.title);
          player = document.createElement("termshow-player");
          player.setAttribute("loop", "");
          player.setAttribute("controls", still ? "true" : "false");
          // (Until it plays, the screen its `data-poster` names, or the one at the end of the
          // first chapter listed, rather than the empty one it starts on, or a command half typed)
          const end = marks.length > 1 ? marks[1].time - 0.3 : 0;
          const first = box.dataset.poster ? Number(box.dataset.poster) : end;
          player.setAttribute("poster", String(Math.max(0, first)));
          const data = document.createElement("script");
          data.type = "application/json";
          data.className = "gd-tp-manifest";
          data.textContent = JSON.stringify(manifest);
          player.appendChild(data);
          // (A player with its manifest inline is ready before the element can be played, so
          // it's played just after)
          player.addEventListener("ready", () =>
            setTimeout(() => {
              box.classList.remove("sw-waiting");
              if (seen && !still) player.play();
              follow();
            }),
          );
          player.addEventListener("play", playing);
          player.addEventListener("pause", follow);
          box.prepend(player);

          // Its chapters, below it
          if (marks.length < 2) return;
          const list = document.createElement("ol");
          list.className = "sw-chapters";
          list.setAttribute("aria-label", "In this recording");
          marks.forEach((mark, i) => {
            const li = document.createElement("li");
            const button = document.createElement("button");
            button.type = "button";
            button.innerHTML =
              `<span class="sw-ch-num">${String(i + 1).padStart(2, "0")}</span>` +
              `<span>${label(mark.label)}</span>`;
            button.addEventListener("click", () => {
              player.seek(mark.time + 0.01);
              player.play();
              follow();
            });
            li.appendChild(button);
            list.appendChild(li);
          });
          items = Array.from(list.children);
          box.appendChild(list);
        })
        .catch((err) => console.warn("[homepage] couldn't load", box.dataset.src, err));

    box.classList.add("sw-waiting");
    // Loaded a little before it's on the screen, played while it's on it
    watch(box, load, null, { rootMargin: "600px 0px" });
    watch(
      box,
      () => {
        seen = true;
        if (player && !still) player.play();
      },
      () => {
        seen = false;
        if (player) player.pause();
      },
      { threshold: 0.35 },
    );
  }

  /* ── Setting it all up ────────────────────────────────────────────────────────────────── */

  for (const button of document.querySelectorAll("[data-copy]")) {
    button.addEventListener("click", () => copy(button, button.dataset.copy));
  }
  eyebrows();
  rise();
  stats();
  lines();
  for (const box of document.querySelectorAll(".sw-screen[data-src]")) screen(box);
})();
