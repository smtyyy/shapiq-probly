// Place each module once. The explorer retains every phase of its individual symbols.
function moduleLayout() {
    const groups = phases.map((p) => ({ ...p, files: [] }));
    const tiles = new Map();
    inFile.forEach((ids, file) => {
        const f = files[file];
        if (!ids.length && !["code", "native"].includes(f.role)) return;
        const phase = nodes[ids[0]]?.phases[0];
        const group =
            groups.find((g) => g.id === phase) ??
            groups.find((g) => g.lib === f.lib && /0$/.test(g.id));
        if (group) group.files.push(file);
    });
    const panels = [];
    for (const [col, lib] of libraries.entries()) {
        groups
            .filter((g) => g.lib === lib)
            .forEach((group, i) => {
                const x = (2 * col + (i % 2)) * 400;
                const y = Math.floor(i / 2) * 264;
                panels.push({ ...group, x, y, w: 388, h: 252 });
                const columns = Math.max(1, Math.ceil(Math.sqrt(group.files.length * 0.6)));
                const width = 366 / columns;
                const height = 192 / Math.max(1, Math.ceil(group.files.length / columns));
                group.files.forEach((file, k) => {
                    tiles.set(file, {
                        file,
                        group,
                        x: x + 12 + (k % columns) * width,
                        y: y + 49 + Math.floor(k / columns) * height,
                        w: width * 0.93,
                        h: height * 0.86,
                    });
                });
            });
    }
    return { panels, tiles };
}

function mapDetails(file) {
    const neighbors = new Set();
    for (const id of inFile[file]) {
        const { incoming, outgoing } = symbols[id];
        for (const edge of [...incoming, ...outgoing]) neighbors.add(nodes[edge.id].file);
    }
    neighbors.delete(file);
    const f = files[file];
    const root = nodes[inFile[file][0]];
    $("#selection").innerHTML = `<section class="panel ${tone(f.lib)}">
    ${badge(f.lib)}<h2 class="name">${dotted(f.path)}</h2>
    ${root ? `<div class="row">${phaseLinks(root)}</div>` : ""}
    <div class="row">${sourceLink(file, 1)}</div>
    ${relationship("Definitions", inFile[file], (id) => symbolLinks([id]), true)}
    ${relationship(
        "Connected modules",
        [...neighbors],
        (id) =>
            `<a class="item" href="${link("map", { file: id })}"><code>${escape(files[id].path)}</code></a>`,
    )}
  </section>`;
    return neighbors;
}

function showMap(params) {
    const { panels, tiles } = moduleLayout();
    const selected = num(params.get("file"), -1);
    const phase = panels.find((p) => p.id === params.get("phase"));
    main.innerHTML =
        heading(
            "Module map",
            `${count(tiles.size)} source files, grouped by primary phase. Select a phase to zoom in or choose a module to inspect it.`,
        ) +
        `<div class="map-layout">
      <section>
        <div class="filters">
          ${phaseSelect(params)}
          <input type="search" aria-label="Filter modules" placeholder="Filter modules…">
          <select aria-label="Select module" name="module"></select>
        </div>
        <div class="map-bar">
          <button id="fit">Fit all</button>
          <button id="out" aria-label="Zoom out">−</button>
          <output id="zoom"></output>
          <button id="in" aria-label="Zoom in">+</button>
          <small id="hover"></small>
        </div>
        <canvas tabindex="0" aria-label="Module map. Arrow keys pan, plus and minus zoom, 0 fits all. Use the module selector to choose a file."></canvas>
        <p class="note">Drag to pan. Zoom with the wheel or + and −. Press 0 to fit.
          Dark tiles share a static relationship with the outlined file. Tile size has no statistical meaning.</p>
      </section>
      <aside id="selection">
        <section class="panel"><h2>Find a module</h2>
          <p>Each tile opens one source file and its definitions. Color indicates the pipeline phase. A module can serve a phase in the other library.</p>
          ${panels
              .map(
                  (p) => `<a class="item" href="${link("map", { phase: p.id })}">
            <span class="badge ${tone(p.lib)}">${escape(p.id.toUpperCase())}</span>
            ${escape(p.title)} <small>${p.files.length}</small></a>`,
              )
              .join("")}
        </section>
      </aside>
    </div>`;
    const canvas = $("canvas");
    const ctx = canvas.getContext("2d");
    const frame = { x: -6, y: -6, w: 1600, h: 792 };
    let neighbors = new Set();
    let centerX = 0,
        centerY = 0,
        scale = 1,
        fit = 1;
    let width = 0,
        height = 0;
    const moduleSelect = $('[name="module"]');
    const filter = $('input[type="search"]');
    function filterModules() {
        const needle = filter.value.toLowerCase();
        const entries = [...tiles.keys()]
            .filter(
                (file) =>
                    files[file].path.toLowerCase().includes(needle) &&
                    (!phase || phase.files.includes(file)),
            )
            .sort((a, b) => files[a].path.localeCompare(files[b].path));
        moduleSelect.innerHTML = options(
            [["", `${entries.length} modules`], ...entries.map((file) => [file, files[file].path])],
            String(selected),
        );
    }
    filter.value = params.get("q") ?? "";
    filterModules();
    filter.oninput = () => {
        params.set("q", filter.value);
        filterModules();
        replaceState("map", params);
    };
    moduleSelect.onchange = () => {
        if (moduleSelect.value) location.hash = "map?file=" + moduleSelect.value;
    };
    $('[name="phase"]').onchange = (e) => {
        location.hash = "map?phase=" + e.target.value;
    };

    function draw() {
        const dpr = devicePixelRatio;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, width, height);
        const left = width / 2 - centerX * scale;
        const top = height / 2 - centerY * scale;
        for (const p of panels) {
            const x = left + p.x * scale,
                y = top + p.y * scale;
            ctx.fillStyle = p.lib === "probly" ? "#dcf2ef" : "#ffebe4";
            ctx.fillRect(x, y, p.w * scale, p.h * scale);
            ctx.fillStyle = "#16334a";
            const fontSize = Math.max(10, Math.min(20, 25 * scale));
            ctx.font = `bold ${fontSize}px system-ui`;
            const label =
                p.w * scale < 148 ? p.id.toUpperCase() : p.id.toUpperCase() + "  " + p.title;
            ctx.fillText(label, x + 6, y + Math.min(32 * scale, fontSize + 5), p.w * scale - 12);
        }
        for (const t of tiles.values()) {
            const x = left + t.x * scale,
                y = top + t.y * scale;
            const w = t.w * scale,
                h = t.h * scale;
            if (x + w < 0 || y + h < 0 || x >= width || y >= height) continue;
            const active = selected === t.file;
            const related = neighbors.has(t.file);
            ctx.fillStyle =
                active || related ? "#17344a" : t.group.lib === "probly" ? "#70c6ba" : "#f4a087";
            ctx.fillRect(x, y, w, h);
            if (active) {
                ctx.lineWidth = 3;
                ctx.strokeStyle = "#2963dc";
                ctx.strokeRect(x - 2, y - 2, w + 4, h + 4);
            }
            if (w >= 71 && h > 14) {
                ctx.fillStyle = active || related ? "#fff" : "#132e40";
                ctx.font = "12px monospace";
                const name = files[t.file].path.split("/").pop();
                const chars = Math.floor((w - 8) / ctx.measureText("m").width);
                const label = name.length > chars ? name.slice(0, chars - 1) + "…" : name;
                ctx.fillText(label, x + 4, y + h / 2 + 4);
            }
        }
        $("#zoom").value = Math.round((100 * scale) / fit) + "%";
    }

    let pending;
    function save() {
        clearTimeout(pending);
        replaceState("map", params);
    }
    function move(x, y, zoom, dragging = false) {
        centerX = Math.max(0, Math.min(frame.w, x));
        centerY = Math.max(0, Math.min(frame.h, y));
        scale = Math.max(fit, Math.min(fit * 90, zoom));
        draw();
        params.set("at", [centerX, centerY, scale / fit].map((v) => v.toFixed(3)).join(","));
        if (dragging) {
            clearTimeout(pending);
            pending = setTimeout(save, 125);
        } else save();
    }
    function focus(box, margin = 1) {
        move(
            box.x + box.w / 2,
            box.y + box.h / 2,
            Math.min(width / box.w, height / box.h) / margin,
        );
    }
    function resize() {
        const zoom = scale / fit;
        width = canvas.clientWidth;
        height = canvas.clientHeight;
        canvas.width = width * devicePixelRatio;
        canvas.height = height * devicePixelRatio;
        fit = Math.min(width / frame.w, height / frame.h);
        scale = fit * zoom;
        draw();
    }
    function point(event) {
        const rect = canvas.getBoundingClientRect();
        return {
            x: centerX + (event.clientX - rect.left - width / 2) / scale,
            y: centerY + (event.clientY - rect.top - height / 2) / scale,
        };
    }
    function hit(items, p) {
        for (const t of items) {
            if (t.x <= p.x && t.x + t.w >= p.x && t.y <= p.y && t.y + t.h >= p.y) return t;
        }
    }
    function zoomBy(factor) {
        move(centerX, centerY, scale * factor);
    }
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    if (tiles.has(selected)) {
        neighbors = mapDetails(selected);
        if (matchMedia("(max-width:920px)").matches) canvas.scrollIntoView();
    }
    const view = (params.get("at") ?? "").split(",").map(Number);
    if (view.length === 3 && view.every(Number.isFinite)) move(view[0], view[1], view[2] * fit);
    else if (tiles.has(selected)) focus(tiles.get(selected), 3.5);
    else focus(phase ?? frame, phase ? 1.12 : 1);
    $("#fit").onclick = () => {
        if (phase || selected >= 0 || filter.value) location.hash = "map";
        else focus(frame);
    };
    $("#out").onclick = () => zoomBy(0.65);
    $("#in").onclick = () => zoomBy(1.55);
    canvas.onwheel = (e) => {
        e.preventDefault();
        const target = point(e);
        const next = Math.max(fit, Math.min(90 * fit, scale * Math.exp(-e.deltaY * 0.003)));
        move(
            target.x + ((centerX - target.x) * scale) / next,
            target.y + ((centerY - target.y) * scale) / next,
            next,
            true,
        );
    };
    let drag;
    canvas.onpointerdown = (e) => {
        if (!e.isPrimary || e.button !== 0) return;
        canvas.setPointerCapture(e.pointerId);
        drag = { x: e.clientX, y: e.clientY, centerX, centerY, moved: false };
    };
    canvas.onpointermove = (e) => {
        if (!e.isPrimary) return;
        if (drag) {
            const dx = drag.x - e.clientX,
                dy = drag.y - e.clientY;
            if (Math.hypot(dx, dy) > 3) drag.moved = true;
            if (drag.moved) move(drag.centerX + dx / scale, drag.centerY + dy / scale, scale, true);
        } else {
            const tile = hit(tiles.values(), point(e));
            $("#hover").textContent = tile ? files[tile.file].path : "";
        }
    };
    canvas.onpointercancel = () => {
        drag = null;
    };
    canvas.onpointerleave = () => {
        $("#hover").textContent = "";
    };
    canvas.onpointerup = (e) => {
        if (!e.isPrimary || !drag) return;
        const { moved } = drag;
        drag = null;
        if (moved) return save();
        const p = point(e);
        const tile = hit(tiles.values(), p);
        const panel = hit(panels, p);
        if (tile && scale / fit > 1.4) {
            location.hash = "map?file=" + tile.file;
        } else if (panel) {
            location.hash = "map?phase=" + panel.id;
        }
    };
    canvas.onkeydown = (e) => {
        const step = 65 / scale;
        switch (e.key) {
            case "+":
            case "=":
                zoomBy(1.55);
                break;
            case "-":
                zoomBy(0.65);
                break;
            case "0":
                $("#fit").click();
                break;
            case "ArrowLeft":
                move(centerX - step, centerY, scale);
                break;
            case "ArrowRight":
                move(centerX + step, centerY, scale);
                break;
            case "ArrowUp":
                move(centerX, centerY - step, scale);
                break;
            case "ArrowDown":
                move(centerX, centerY + step, scale);
                break;
            default:
                return;
        }
        e.preventDefault();
    };
    return () => {
        observer.disconnect();
        clearTimeout(pending);
    };
}
