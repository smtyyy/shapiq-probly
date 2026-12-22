const sourceLines = new Map();

function fileLines(file) {
    if (!sourceLines.has(file))
        sourceLines.set(file, files[file].source.replace(/\n$/, "").split("\n"));
    return sourceLines.get(file);
}

function searchFiles(params) {
    const { lib, role } = Object.fromEntries(params);
    const query = (params.get("q") ?? "").trim().toLowerCase();
    const results = [];
    for (const [file, f] of files.entries()) {
        if ((lib && lib !== f.lib) || (role && role !== f.role)) continue;
        const matches = [];
        if (query && f.source.toLowerCase().includes(query)) {
            fileLines(file).forEach((line, index) => {
                if (line.toLowerCase().includes(query)) matches.push(index + 1);
            });
        }
        if (matches.length || f.path.toLowerCase().includes(query)) results.push({ file, matches });
    }
    return results;
}

function codeResults(results, params, selected) {
    const size = pageSize;
    const page = Math.min(
        num(params.get("page")),
        Math.max(0, Math.ceil(results.length / size) - 1),
    );
    const buttons = pager(results.length, page, size);
    return `<b role="status">${count(results.length)} ${results.length === 1 ? "file" : "files"}</b>${buttons}
    ${
        results
            .slice(page * size, (page + 1) * size)
            .map(({ file, matches }) => {
                const f = files[file];
                const { line, end, ...filters } = Object.fromEntries(params);
                return `<a class="item result ${tone(f.lib)}" href="${link("code", { ...filters, file })}"
        ${file === selected ? 'aria-current="true"' : ""}>
        <span><code>${dotted(f.path)}</code>
          <small>${escape(f.lib)} · ${escape(roles[f.role] ?? f.role)}
            ${matches.length ? " · " + count(matches.length) + (matches.length === 1 ? " matching line" : " matching lines") : ""}</small>
          ${matches.length ? `<code class="snippet">${escape(fileLines(file)[matches[0] - 1].trim())}</code>` : ""}
        </span></a>`;
            })
            .join("") || "<p>No files match. Try a shorter query or reset the filters.</p>"
    }
    ${buttons}`;
}

function showText({ file, matches }, params) {
    const f = files[file];
    const lines = fileLines(file);
    const requested = num(params.get("line"), 1);
    const current = Math.max(matches.indexOf(requested), 0);
    const first = matches[current] ?? Math.max(1, Math.min(requested, lines.length));
    const last = matches.length ? first : Math.max(first, num(params.get("end"), first));
    const members = inFile[file];
    const title = `<div class="row">${badge(f.lib)} ${escape(roles[f.role] ?? f.role)}
      <small>${count(lines.length)} ${lines.length === 1 ? "line" : "lines"}</small>
      ${members.length ? `<a href="${link("map", { file })}">Locate module</a>` : ""}
    </div><h2 class="name">${dotted(f.path)}</h2>`;
    const marked = new Set(matches);
    const format = (text, index) => {
        const line = index + 1;
        const highlight = first <= line && line <= last && (matches.length || params.has("line"));
        const mark = highlight ? "selected" : marked.has(line) ? "match" : "";
        return `<span class="line ${mark}"><a href="${link("code", { file, line })}" tabindex="-1" aria-label="Line ${line}">${line}</a>${escape(text)}</span>`;
    };
    $("#selection").innerHTML = `<section class="panel reader ${tone(f.lib)}">
    ${title}
    ${f.error ? `<p>${escape(f.error)}</p>` : ""}
    ${relationship("Definitions in this file", members, (id) => symbolLinks([id]))}
    <div class="row line-tools">
      <label>Go to line <input id="line" type="number" min="1" max="${lines.length}" value="${first}"></label>
      <button id="go">Go</button>
      ${
          matches.length > 1
              ? `<div class="row">
        <button data-step="-1" aria-label="Previous match">↑</button>
        <span>${current + 1} / ${matches.length}</span>
        <button data-step="1" aria-label="Next match">↓</button>
      </div>`
              : ""
      }
    </div>
    <pre tabindex="0" aria-label="File contents">${lines.map(format).join("")}</pre>
  </section>`;
    const pre = $(".reader pre");
    if ($(".line.selected")) {
        pre.scrollTop = $(".line.selected").offsetTop - pre.clientHeight * 0.25;
    }
    function go() {
        const line = $("#line");
        if (line.reportValidity() && line.value)
            location.hash = `code?file=${file}&line=${line.value}`;
    }
    $("#go").onclick = go;
    $("#line").onkeydown = (event) => {
        if (event.key === "Enter") go();
    };
    for (const button of document.querySelectorAll("[data-step]")) {
        button.onclick = () => {
            const next = (current + Number(button.dataset.step) + matches.length) % matches.length;
            params.set("line", matches[next]);
            params.set("file", file);
            replaceState("code", params);
            showText({ file, matches }, params);
            $(`[data-step="${button.dataset.step}"]`).focus({ preventScroll: true });
        };
    }
}

function showCode(params) {
    main.innerHTML =
        heading(
            "Source browser",
            "Search file paths and complete source text in both libraries. Matches are case-insensitive.",
        ) +
        `<div class="filters">
      <input type="search" name="q" value="${escape(params.get("q"))}"
        aria-label="Search files and code" placeholder="Search paths or source text…">
      ${librarySelect(params)}
      ${select("role", "All file types", Object.entries(roles), params)}
      <a href="#code">Reset</a>
    </div>
    <div class="workspace code"><section class="panel" id="results"></section><aside id="selection"></aside></div>`;
    function update() {
        const hits = searchFiles(params);
        const requested = num(params.get("file"), -1);
        const index = hits.findIndex((hit) => hit.file === requested);
        if (index >= 0) params.set("page", Math.floor(index / pageSize));
        const selected = hits[index] ?? hits[num(params.get("page")) * pageSize] ?? hits[0];
        $("#results").innerHTML = codeResults(hits, params, selected?.file);
        if (selected) showText(selected, params);
        else $("#selection").replaceChildren();
    }
    update();
    bindFilters("code", params, update);
    if (params.has("file")) revealSelection();
}
