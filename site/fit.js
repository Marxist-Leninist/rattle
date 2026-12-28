// Copyright 2026 Open Rattle contributors. Apache-2.0.
// Fit to the screen, never scroll sideways: a table wider than its column is
// zoomed out to fit it, and a page still wider than the window is zoomed out
// to the window's width. Runs before the first paint (this script sits at the
// end of <body>), then again on every resize and once the fonts and
// images have loaded. A reader who wants it bigger can pinch to zoom.
(() => {
  const root = document.documentElement;
  const fit = () => {
    const body = document.body;
    // style.css clips sideways overflow, which hides it from scrollWidth:
    // measure unclipped, then put the clip back.
    const kept = [root.style.overflowX, body.style.overflowX];
    root.style.zoom = "";
    root.style.overflowX = body.style.overflowX = "visible";
    const tables = [...document.querySelectorAll("table")]
      .filter((t) => t.parentElement && !t.parentElement.closest("table"));
    for (const t of tables) t.style.zoom = "";
    const room = (p) => {
      const s = getComputedStyle(p);
      return p.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
    };
    // all reads, then all writes
    const zooms = tables.map((t) => {
      const a = room(t.parentElement), w = t.offsetWidth;
      return a > 0 && w > a + 1 ? a / w : 0;
    });
    tables.forEach((t, k) => { if (zooms[k]) t.style.zoom = String(zooms[k]); });
    // shrunk text is not exactly proportional: take off what is still over
    const over = tables.map((t, k) => {
      if (!zooms[k]) return 0;
      const a = room(t.parentElement), w = t.getBoundingClientRect().width;
      return w > a + 0.5 ? zooms[k] * a / w : 0;
    });
    tables.forEach((t, k) => { if (over[k]) t.style.zoom = String(over[k] * 0.995); });
    const v = root.clientWidth, w = Math.max(root.scrollWidth, body.scrollWidth);
    root.style.overflowX = kept[0];
    body.style.overflowX = kept[1];
    if (w > v) root.style.zoom = String(v / w);
  };
  let queued = false;
  const later = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; fit(); });
  };
  fit();
  addEventListener("resize", later);
  addEventListener("load", later);
  document.fonts?.ready.then(later);
})();
