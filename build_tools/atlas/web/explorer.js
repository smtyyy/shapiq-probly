function relationship(title, entries, render, open = false) {
    if (!entries.length) return "";
    return `<details ${open ? "open" : ""}>
    <summary>${title} · ${count(entries.length)}</summary>
    <div class="scroll-list">${entries.map(render).join("")}</div>
  </details>`;
}

function evidence({ file, line, end, negative }) {
    const f = files[file];
    const cell = f.cells?.find((c) => c.start <= line && line <= c.end);
    return `<a class="item" href="${link("code", { file, line, end })}">
    <span><small>${escape(roles[f.role] ?? f.role)} · L${line}${
        cell ? " · Cell " + cell.cell : ""
    }${negative ? " · Expected exception" : ""}</small>
      <code>${dotted(f.path)}</code>
      <code class="snippet">${escape(fileLines(file)[line - 1]?.trim())}</code>
    </span>
  </a>`;
}

function edge({ kind, id, file, line }) {
    return `<div class="item">
    <a href="${link("explorer", { id })}"><small>${escape(kind)}</small><code>${dotted(nodes[id].q)}</code></a>
    ${sourceLink(file, line, line, "L" + line)}
  </div>`;
}

function showDefinition(n) {
    const f = files[n.file];
    const info = symbols[n.id];
    const calls = new Set(info.calls.map((c) => [c.file, c.line].join(":")));
    const references = info.references.filter((r) => !calls.has([r.file, r.line].join(":")));
    return `<section class="panel ${tone(f.lib)}">
    <div class="row">${badge(f.lib)} <span>${escape(kinds[n.kind] ?? n.kind)}</span>
      <small>${escape(n.backend)}</small>
    </div>
    <h2 class="name">${dotted(n.q)}</h2>
    <div class="row">${phaseLinks(n)}</div>
    <p>${prose(n.why)}</p>
    ${n.aliases?.length ? `<p>Also exported as <code>${n.aliases.map(dotted).join(", ")}</code></p>` : ""}
    ${n.sig ? `<pre>${escape(n.sig)}</pre>` : ""}
    <a class="file-path" href="${link("code", { file: n.file, line: n.start ?? n.line, end: n.end })}">
      ${dotted(f.path)} · L${n.line}–${n.end}
    </a>
    <div class="row">
      <a class="primary" href="${link("code", { file: n.file, line: n.start ?? n.line, end: n.end })}">Read code →</a>
      <a href="${link("map", { file: n.file })}">Locate module</a>
    </div>
    ${n.doc ? `<details><summary>Docstring</summary><pre>${escape(n.doc)}</pre></details>` : ""}
    ${n.parent == null ? "" : `<details><summary>Parent</summary>${symbolLinks([n.parent])}</details>`}
    ${relationship("Members", info.children, (id) => symbolLinks([id]))}
    <h3>Static evidence</h3>
    <p class="note">Calls are identified in source. The indexer does not run tests or examples.</p>
    ${relationship("Calls in tests, examples, experiments and docs", info.calls, evidence, true)}
    ${relationship("Other references", references, evidence)}
    ${!info.calls.length && !references.length ? "<p>No external references indexed.</p>" : ""}
    ${relationship("Outgoing relationships", info.outgoing, edge)}
    ${relationship("Incoming relationships", info.incoming, edge)}
    ${relationship(
        "Unresolved calls",
        n.unresolved ?? [],
        ([name, line]) => `<p>${sourceLink(n.file, line, line, name + " · L" + line)}</p>`,
    )}
  </section>`;
}

function select(name, label, entries, params) {
    return `<select name="${name}" aria-label="${label}">
    ${options([["", label], ...entries], params.get(name))}
  </select>`;
}

function librarySelect(params) {
    return select(
        "lib",
        "All libraries",
        libraries.map((lib) => [lib, lib]),
        params,
    );
}

function phaseSelect(params) {
    return select(
        "phase",
        "All phases",
        phases.map((p) => [p.id, p.id.toUpperCase() + " · " + p.title]),
        params,
    );
}

const symbolText = nodes.map((n) =>
    [n.q, n.aliases, n.name, n.sig, n.doc, n.why, files[n.file].path].join(" ").toLowerCase(),
);

function searchSymbols(params) {
    const { lib, phase, kind, backend, evidence: role } = Object.fromEntries(params);
    const query = (params.get("q") ?? "").trim().toLowerCase();
    const words = query.split(/\s+/);
    const hits = [];
    for (const n of nodes) {
        if (lib && files[n.file].lib !== lib) continue;
        if (phase && !n.phases.includes(phase)) continue;
        if ((kind && n.kind !== kind) || (backend && n.backend !== backend)) continue;
        const info = symbols[n.id];
        if (role === "call" && !info.calls.length) continue;
        if (role === "unresolved" && !n.unresolved?.length) continue;
        if (
            ["example", "experiment", "test", "doc"].includes(role) &&
            ![...info.references, ...info.calls].some((site) => files[site.file].role === role)
        )
            continue;
        if (!words.every((word) => symbolText[n.id].includes(word))) continue;
        const name = n.name.toLowerCase();
        const qualified = n.q.toLowerCase();
        let rank = 3;
        if (n.q === params.get("q") || n.aliases?.includes(params.get("q"))) rank = -2;
        else if (n.name === params.get("q")) rank = -1;
        else if (query === qualified || name === query) rank = 0;
        else if (name.startsWith(query)) rank = 1;
        else if (qualified.includes(query)) rank = 2;
        hits.push({ id: n.id, rank });
    }
    return hits.sort((a, b) => a.rank - b.rank).map((hit) => hit.id);
}

function symbolResults(hits, params, selected) {
    const size = pageSize;
    const page = Math.min(num(params.get("page")), Math.max(0, Math.ceil(hits.length / size) - 1));
    const buttons = pager(hits.length, page, size);
    const entries = hits.slice(page * size, (page + 1) * size);
    return `<div class="row">
    <b role="status">${count(hits.length)} ${hits.length === 1 ? "symbol" : "symbols"}</b>
    <a href="${link("code", { q: params.get("q"), lib: params.get("lib") })}">Search files</a>
  </div>${buttons}
  ${
      entries
          .map((id) => {
              const n = nodes[id];
              const f = files[n.file];
              return `<a class="item result ${tone(f.lib)}"
        href="${link("explorer", { ...Object.fromEntries(params), id })}"
        ${id === selected ? 'aria-current="true"' : ""}>
      <span><code>${dotted(n.q)}</code><small>${escape(n.kind)} · L${n.line} · ${escape(f.lib)}</small></span>
      <small>${escape(n.phases.join(" ").toUpperCase())}</small>
    </a>`;
          })
          .join("") || "<p>No symbols match. Try a shorter query or reset the filters.</p>"
  }
  ${buttons}`;
}

function showExplorer(params) {
    const backends = [...new Set(nodes.map((n) => n.backend).filter(Boolean))].sort();
    const id = num(params.get("id"), -1);
    if (hasId(id, nodes) && !params.has("q") && params.size === 1) params.set("q", nodes[id].q);
    main.innerHTML =
        heading(
            "Symbol explorer",
            "Find a definition, follow a relationship or inspect calls in tests and examples.",
        ) +
        `<div class="filters">
      <input type="search" name="q" aria-label="Search symbols"
        value="${escape(params.get("q"))}" placeholder="Search names, signatures, descriptions…">
      ${librarySelect(params)}
      ${phaseSelect(params)}
      ${select("kind", "All kinds", Object.entries(kinds), params)}
      ${select(
          "backend",
          "All backends",
          backends.map((b) => [b, b]),
          params,
      )}
      ${select(
          "evidence",
          "Any evidence",
          [
              ["test", "Test references"],
              ["example", "Example references"],
              ["experiment", "Experiment references"],
              ["doc", "Doc references"],
              ["call", "Indexed calls"],
              ["unresolved", "Unresolved calls"],
          ],
          params,
      )}
      <a href="#explorer">Reset</a>
    </div>
    <div class="workspace"><section class="panel" id="results"></section><aside id="selection"></aside></div>`;

    function update() {
        const hits = searchSymbols(params);
        const requested = num(params.get("id"), -1);
        const index = hits.indexOf(requested);
        if (index >= 0) params.set("page", Math.floor(index / pageSize));
        const selected = hits[index] ?? hits[num(params.get("page")) * pageSize] ?? hits[0];
        $("#results").innerHTML = symbolResults(hits, params, selected);
        $("#selection").innerHTML = selected == null ? "" : showDefinition(nodes[selected]);
    }
    update();
    bindFilters("explorer", params, update);
    if (id >= 0) revealSelection();
}
