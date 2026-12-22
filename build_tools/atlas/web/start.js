let dispose;
let timer;

function replaceState(view, params) {
    history.replaceState(null, "", `#${view}?${params}`);
}

function revealSelection() {
    if (matchMedia("(max-width: 760px)").matches) $("#selection").scrollIntoView();
    else $("#results [aria-current]")?.scrollIntoView({ block: "nearest" });
}

function bindFilters(view, params, update) {
    function refresh(page) {
        for (const key of ["file", "id", "line", "end"]) params.delete(key);
        params.set("page", page);
        replaceState(view, params);
        update();
        $("#results").scrollTop = 0;
    }
    for (const field of document.querySelectorAll(".filters [name]")) {
        field.oninput = () => {
            clearTimeout(timer);
            if (field.value) params.set(field.name, field.value);
            else params.delete(field.name);
            timer = setTimeout(() => refresh(0), field.type === "search" ? 120 : 0);
        };
    }
    $("#results").onclick = (event) => {
        const button = event.target.closest("[data-page]");
        if (button) refresh(button.dataset.page);
    };
}

function route() {
    const [view, query] = location.hash.slice(1).split("?");
    return { view, params: new URLSearchParams(query) };
}

function render() {
    clearTimeout(timer);
    dispose?.();
    const { view, params } = route();
    const pages = new Map([
        ["pipelines", showPipelines],
        ["map", showMap],
        ["explorer", showExplorer],
        ["code", showCode],
        ["sources", showSources],
    ]);
    const current = pages.has(view) ? view : "pipelines";
    for (const tab of document.querySelectorAll("nav a")) {
        if (tab.hash === "#" + current) tab.setAttribute("aria-current", "page");
        else tab.removeAttribute("aria-current");
    }
    window.scrollTo(0, 0);
    dispose = pages.get(current)(params);
}

function findSymbol() {
    if (location.hash !== "#explorer") {
        history.pushState(null, "", "#explorer");
        render();
    }
    $('.filters [name="q"]').focus();
}

// Preserve semantic locations when a local preview rebuild renumbers the index.
window.addEventListener("atlas:reload", () => {
    const { params } = route();
    const n = nodes[num(params.get("id"), -1)];
    const f = files[n?.file ?? num(params.get("file"), -1)];
    if (f) {
        const point = { lib: f.lib, path: f.path, name: n?.q, line: n?.line };
        history.replaceState({ atlasLocation: point }, "");
    }
});

function restorePreview() {
    const point = history.state?.atlasLocation;
    if (!point) return;
    const { view, params } = route();
    const file = files.findIndex((f) => f.lib === point.lib && f.path === point.path);
    if (point.name) {
        const matches = (symbolIds.get(point.name) ?? []).filter((id) => nodes[id].file === file);
        const id = matches.find((id) => nodes[id].line === point.line) ?? matches[0];
        if (id == null) {
            params.delete("id");
            params.set("q", point.name);
        } else params.set("id", id);
    } else if (file < 0) {
        params.delete("file");
        params.delete("line");
        params.delete("end");
        params.set("q", point.path);
    } else params.set("file", file);
    replaceState(view, params);
}

$(".skip").onclick = (event) => {
    event.preventDefault();
    main.focus();
};
$("#find").onclick = findSymbol;
$("kbd").textContent = /Mac/.test(navigator.platform) ? "⌘ K" : "Ctrl K";
document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        findSymbol();
    }
});
document.addEventListener("click", (event) => {
    const target = event.target.closest("a");
    if (target?.hash === location.hash && location.hash.startsWith("#pipelines?")) {
        $("#selection").scrollIntoView();
    }
});
window.addEventListener("hashchange", render);
restorePreview();
render();
