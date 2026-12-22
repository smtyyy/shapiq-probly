const $ = (selector) => document.querySelector(selector);
const main = $("#content");
const data = JSON.parse($("#model").textContent);
$("#model").remove();
const { nodes, files, phases, projects, bridges = [] } = data;
const libraries = Object.keys(projects).sort();
const phaseById = new Map(phases.map((p) => [p.id, p]));
const symbolIds = new Map();
const inFile = files.map(() => []);
const byPhase = new Map(phases.map((p) => [p.id, []]));
const symbols = nodes.map(() => ({
    children: [],
    incoming: [],
    outgoing: [],
    references: [],
    calls: [],
}));
const roles = {
    code: "Code",
    native: "Native",
    doc: "Docs",
    test: "Test",
    example: "Example",
    experiment: "Experiment",
    other: "Other",
};
const kinds = {
    package: "Package",
    module: "Module",
    class: "Class",
    method: "Method",
    function: "Function",
    native: "Native",
};

for (const n of nodes) {
    inFile[n.file].push(n.id);
    if (!symbolIds.has(n.q)) symbolIds.set(n.q, []);
    symbolIds.get(n.q).push(n.id);
    if (n.parent != null) symbols[n.parent].children.push(n.id);
    for (const id of n.phases) byPhase.get(id)?.push(n.id);
}
for (const [from, to, kind, line] of data.edges) {
    symbols[from].outgoing.push({ id: to, kind, file: nodes[from].file, line });
    symbols[to].incoming.push({ id: from, kind, file: nodes[from].file, line });
}
for (const [id, file, line] of data.refs) symbols[id].references.push({ file, line });
for (const [id, file, line, end, negative] of data.usage ?? []) {
    symbols[id].calls.push({ file, line, end, negative });
}

const count = (n) => n.toLocaleString("en-US");
const escape = (text) =>
    String(text ?? "").replace(
        /[&<>"']/g,
        (c) =>
            ({
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;",
            })[c],
    );
const dotted = (name) => escape(name).replaceAll(".", ".<wbr>").replaceAll("/", "/<wbr>");
const prose = (text) => escape(text).replace(/`+([^`\n]+)`+/g, "<code>$1</code>");
const tone = (lib) => (lib === "probly" ? "probly" : "shapiq");
const badge = (lib) => `<span class="badge ${tone(lib)}">${escape(lib)}</span>`;
const num = (s, fallback = 0) => (/^\d+$/.test(s) && Number.isSafeInteger(+s) ? +s : fallback);
const hasId = (id, items) => id != null && id >= 0 && id < items.length;

function link(view, values = {}) {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(values)) {
        if (value !== "" && value != null) params.set(key, value);
    }
    return `#${view}${params.size ? "?" + escape(params.toString()) : ""}`;
}

function heading(title, hint) {
    return `<div class="intro"><h1>${title}</h1><p>${hint}</p></div>`;
}

function options(items, selected) {
    return items
        .map(
            ([id, title]) =>
                `<option value="${escape(id)}"${String(id) === selected ? " selected" : ""}>${escape(title)}</option>`,
        )
        .join("");
}

function symbolLinks(ids) {
    return ids
        .map(
            (id) => `<a class="item" href="${link("explorer", { id })}">
    <code>${dotted(nodes[id].q)}</code><small>${escape(nodes[id].kind)} · L${nodes[id].line} ↗</small>
  </a>`,
        )
        .join("");
}

function sourceLink(file, line, end = line, label = "Read code") {
    return `<a href="${link("code", { file, line, end })}">${escape(label)}</a>`;
}

function phaseLinks(n) {
    return n.phases
        .map(
            (id) => `<a class="badge ${tone(phaseById.get(id)?.lib)}"
    href="${link("pipelines", { phase: id })}">${escape(id.toUpperCase())} · ${escape(
        phaseById.get(id)?.title,
    )}</a>`,
        )
        .join("");
}

const pageSize = 25;

function pager(length, page, size) {
    const last = Math.ceil(length / size) - 1;
    if (last < 1) return "";
    return `<div class="pager">
    <button data-page="${page - 1}" ${page ? "" : "disabled"}>Previous</button>
    <span>${page + 1} / ${last + 1}</span>
    <button data-page="${page + 1}" ${page === last ? "disabled" : ""}>Next</button>
  </div>`;
}

function showSources() {
    main.innerHTML =
        heading(
            "Sources & licenses",
            `Snapshot <code>${escape(data.basis)}</code> · ${count(files.length)} files · ${count(
                nodes.length,
            )} symbols · ${count(data.edges.length)} static relationships`,
        ) +
        `<p>This snapshot contains indexed source text. Relationships come from static analysis.
      Dynamic dispatch can change which code actually runs. References and calls provide
      examples of usage. The indexer does not run tests. Line numbers in notebooks refer
      to the extracted text. The atlas works offline.</p>
    <div class="libraries">${libraries
        .map((lib) => {
            const p = projects[lib];
            return `<section class="panel ${tone(lib)}">
        <h2>${escape(lib)} <small>${escape(p.version)}</small></h2>
        <p><code>${escape(p.repo)}</code> · ${p.local ? "Local checkout" : "Pinned revision"}</p>
        <p><code>${escape(p.commit)}</code></p>
        <p>${count(files.filter((f) => f.lib === lib).length)} files</p>
        ${Object.entries(p.licenses)
            .map(
                ([name, text]) =>
                    `<details><summary>${escape(name)}</summary><pre>${escape(text)}</pre></details>`,
            )
            .join("")}
      </section>`;
        })
        .join("")}</div>`;
    const errors = files.flatMap((f, file) =>
        f.error ? [`<p>${sourceLink(file, 1, 1, f.path)} · ${escape(f.error)}</p>`] : [],
    );
    if (errors.length)
        main.insertAdjacentHTML(
            "beforeend",
            `<h2>Files with analysis errors</h2>${errors.join("")}`,
        );
}
