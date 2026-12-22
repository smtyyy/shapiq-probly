function phaseCard(p, selected) {
    const extra = /0$/.test(p.id);
    return `<a class="phase ${extra ? "extra" : ""}" href="${link("pipelines", { phase: p.id })}"
      ${selected.includes(p.id) ? 'aria-current="true"' : ""}>
    <span>${escape(p.id.toUpperCase())}${p.id === "p4" ? " · optional" : ""}</span>
    <strong>${escape(p.title)}</strong>
    <small>${count(byPhase.get(p.id).length)} symbols</small>
  </a>`;
}

function phaseAnchors(anchors) {
    const ids = anchors.flatMap((q) => symbolIds.get(q) ?? []);
    return ids.length ? `<h3>Entry points</h3>${symbolLinks(ids)}` : "";
}

function phaseDetails(p) {
    return `<section class="panel ${tone(p.lib)}">
    <div class="row">${badge(p.lib)} <b>${escape(p.id.toUpperCase())}</b>
      <small>${escape(p.short)}</small>
    </div>
    <h2>${escape(p.title)}</h2>
    <p class="question">${prose(p.intro)}</p>
    <p>${prose(p.detail)}</p>
    <dl><dt>Input</dt><dd>${prose(p.input)}</dd><dt>Output</dt><dd>${prose(p.output)}</dd></dl>
    <div class="row">
      <a class="primary" href="${link("explorer", { phase: p.id })}">Explore symbols →</a>
      <a href="${link("map", { phase: p.id })}">Locate on map</a>
    </div>
    <details><summary>Things to check</summary>
      <p>${prose(p.tips)}</p>
    </details>
    ${phaseAnchors(p.anchors)}
  </section>`;
}

function bridgeDetails(b) {
    return `<section class="panel bridge">
    <small>Integration point · ${escape(b.source.toUpperCase())} → ${escape(b.target.toUpperCase())}</small>
    <h2>${escape(b.title)}</h2>
    <p>${prose(b.description)}</p>
    ${[b.source, b.target]
        .map((id) => {
            const p = phaseById.get(id);
            return `<a class="item" href="${link("pipelines", { phase: id })}">
        ${badge(p.lib)} <b>${escape(p.title)}</b> ↗
      </a>`;
        })
        .join("")}
    <div class="row">
      <button id="connections-button">All integration points</button>
    </div>
    ${phaseAnchors(b.anchors)}
  </section>`;
}

function showPipelines(params) {
    const p = phaseById.get(params.get("phase")) ?? phases[0];
    const bridge = num(params.get("bridge"), -1);
    const b = bridges[bridge];
    const selected = b ? [b.source, b.target] : [p.id];
    main.innerHTML =
        heading(
            "From predictions to explanations",
            bridges.length
                ? `Choose a phase or <a href="#pipelines?bridge=0">explore the ${bridges.length} integration points</a>.`
                : "Choose a phase to inspect its inputs, outputs and implementation.",
        ) +
        `<div class="overview">
      <div>
        ${libraries
            .map((lib) => {
                const stages = phases.filter((stage) => stage.lib === lib);
                const steps = stages.filter((stage) => !/0$/.test(stage.id));
                const shared = stages.filter((stage) => /0$/.test(stage.id));
                return `<section class="lane ${tone(lib)}">
            <h2>${escape(lib)} <small>${
                lib === "probly"
                    ? "Represent and quantify uncertainty"
                    : "Explain a game with Shapley values and interactions"
            }</small></h2>
            <div class="path">${steps.map((stage) => phaseCard(stage, selected)).join("")}</div>
            ${lib === "probly" ? `<p class="note">Both P3 and P4 use the representation from P2. Either can run independently.</p>` : ""}
            ${shared.map((stage) => phaseCard(stage, selected)).join("")}
          </section>`;
            })
            .join("")}
        ${
            bridges.length
                ? `<section class="lane bridge" id="connections"><h2>Integration points</h2>
          ${bridges
              .map(
                  (connection, i) =>
                      `<a class="item" href="${link("pipelines", { bridge: i })}"
                ${bridge === i ? 'aria-current="true"' : ""}>
              <b>${escape(connection.title)}</b>
              <span class="route">${escape(connection.source.toUpperCase())} →
                ${escape(connection.target.toUpperCase())}</span>
            </a>`,
              )
              .join("")}</section>`
                : `<p class="note">
          This revision contains the two libraries separately. It has no indexed integration points yet.
        </p>`
        }
      </div>
      <aside id="selection">${b ? bridgeDetails(b) : phaseDetails(p)}
        <a class="return" href="#pipelines">↑ All phases</a>
      </aside>
    </div>`;
    if (b) {
        $("#connections-button").onclick = () => {
            const current = $("#connections [aria-current]");
            current.focus({ preventScroll: true });
            $("#connections").scrollIntoView();
        };
    }
    if (params.size && matchMedia("(max-width: 1060px)").matches) {
        $("#selection").scrollIntoView();
    }
}
