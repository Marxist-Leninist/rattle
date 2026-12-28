// Copyright 2026 Open Rattle contributors. Apache-2.0.
// Two small jobs, and the pages work without either of them.
//  1. The "Copy" button next to a command. Without this script there is none.
//  2. Search on the home page. The whole list is in the HTML: a query hides the rows that do not match and puts the
//     best match first. The field is a plain form, so on a package page it opens the home page with ?q=.
// Text from the index stays what it is in the page: nothing here writes HTML.
(() => {
  "use strict";

  // The button's name is its visible text. What happened is said in a status region that is there before its text changes.
  for (const box of document.querySelectorAll("[data-copy]")) {
    const code = box.querySelector("pre");
    if (!code) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Copy";
    const note = document.createElement("span");
    note.className = "sr";
    note.setAttribute("role", "status");
    box.append(button, note);
    let timer = 0;
    const done = (text, say) => {
      button.textContent = text;
      note.textContent = say;
      clearTimeout(timer);
      timer = setTimeout(() => { button.textContent = "Copy"; note.textContent = ""; }, 2000);
    };
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent.trim());
        done("Copied", "Copied to the clipboard");
      } catch (_) {
        getSelection().selectAllChildren(code);
        done("Selected", "The command is selected. Copy it with the keyboard.");
      }
    });
  }

  const list = document.getElementById("packages");
  const input = document.getElementById("q");
  if (!list || !input) return;
  const status = document.getElementById("status");
  const none = document.getElementById("no-match");

  // Case and accents are folded the same way in the query and in the text.
  const fold = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  const rows = Array.from(list.children, (row, at) => {
    const name = fold(row.querySelector(".name").textContent);
    const about = row.querySelector(".about");
    return { row, at, name, text: name + " " + fold(about ? about.textContent : "") };
  });
  const total = status.textContent;

  // Best first: the exact name, a name that starts with the query, a name that has it, a name with every word, the rest.
  // Every word has to be somewhere. A shorter name wins a tie, then the order of the list.
  const score = (it, q, words) => it.name === q ? 0 : it.name.startsWith(q) ? 1 : it.name.includes(q) ? 2
    : words.every((w) => it.name.includes(w)) ? 3 : 4;

  const show = () => {
    const typed = input.value.trim();
    const q = fold(typed);
    const words = q.split(/\s+/).filter(Boolean);
    const hits = rows.filter((it) => words.every((w) => it.text.includes(w)));
    if (words.length) {
      for (const it of hits) it.score = score(it, q, words);
      hits.sort((a, b) => a.score - b.score || a.name.length - b.name.length || a.at - b.at);
    }
    list.replaceChildren(...hits.map((it) => it.row));
    list.hidden = !hits.length;
    none.hidden = !!hits.length;
    none.querySelector("[data-query]").textContent = typed;
    status.textContent = words.length ? hits.length.toLocaleString("en-US") + " of " + total : total;
    try { history.replaceState(null, "", typed ? "?q=" + encodeURIComponent(typed) : location.pathname); } catch (_) { /* a page opened from a file may not */ }
  };

  input.form.addEventListener("submit", (event) => event.preventDefault());
  input.addEventListener("input", show);
  const asked = new URLSearchParams(location.search).get("q");
  if (asked) { input.value = asked; show(); }
})();
