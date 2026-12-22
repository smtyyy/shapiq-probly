// Every input and every explanation comes from one verified, exhaustive game.
(() => {
  const roots = [...document.querySelectorAll(".probly-demo")];
  if (!roots.length) return;

  const measures = {
    P: "Mean probability",
    AU: "Aleatoric (AU)",
    EU: "Epistemic (EU)",
    TU: "Total uncertainty",
  };
  const scoreNames = { ...measures, TU: "Total (TU)" };
  const interpretation = {
    P: "P estimates whether the image contains this object. Map values use percentage points (pp).",
    AU: "High AU means individual predictions tend to be close to 50%.",
    EU: "Higher EU means the predictions disagree more.",
    TU: "TU is highest at a mean of 50%. TU = AU + EU before rounding.",
  };
  const methods = {
    ensemble: "Ensemble",
    dropout: "MC dropout",
  };
  const railNote = "Read probabilities from left to right. Dots stack to avoid overlap. The diamond marks the mean.";
  const entropyNote = "The bar shows AU (within predictions) plus striped EU (disagreement). The end marks TU = AU + EU before rounding.";
  const svgNamespace = "http://www.w3.org/2000/svg";
  const fetches = new Map();
  const failedAssets = new Set();
  const regionPreviews = new WeakMap();

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" && event.key !== "Tab") return;
    for (const panes of document.querySelectorAll(".probly-demo-panes")) {
      regionPreviews.get(panes)?.(null);
    }
  });

  // The theme floats a link over the middle of the page when scrolling up.
  // Keep the whole control underneath it usable, including on touch screens.
  function protectControls() {
    const link = document.querySelector(".article-container > .back-to-top");
    if (!link) return;
    function update() {
      const bounds = link.getBoundingClientRect();
      const overlaps = bounds.height > 0 && roots.some((root) => {
        const area = root.getBoundingClientRect();
        return area.top < bounds.bottom && area.bottom > bounds.top
          && area.left < bounds.right && area.right > bounds.left;
      });
      link.classList.toggle("probly-demo-overlap", overlaps);
    }
    window.addEventListener("scroll", update, { passive: true, capture: true });
    window.addEventListener("resize", update);
    const observer = new ResizeObserver(update);
    for (const root of roots) observer.observe(root);
    observer.observe(link);
  }

  function keepInPlace(control, update) {
    const before = control?.getBoundingClientRect();
    update();
    if (!before || before.bottom <= 0 || before.top >= window.innerHeight) return;
    const change = control.getBoundingClientRect().top - before.top;
    if (Math.abs(change) >= 1) window.scrollBy({ top: change, behavior: "instant" });
  }

  function element(tag, part, text) {
    const node = document.createElement(tag);
    if (part) node.className = `probly-demo-${part}`;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(text, part) {
    const node = element("button", part, text);
    node.type = "button";
    return node;
  }

  function selectField(label) {
    const field = element("label", "field", label);
    const select = element("select");
    // History navigation can restore an old selection after a fresh game has rendered.
    select.autocomplete = "off";
    field.append(select);
    return { field, select };
  }

  function imageOverlay(checked) {
    const field = element("label", "check");
    const input = element("input");
    input.type = "checkbox";
    input.checked = checked;
    field.append(input, "Image overlay");
    return field;
  }

  function populate(select, choices, current = select.value) {
    select.replaceChildren(
      ...choices.map(([value, name]) =>
        Object.assign(element("option", "", name), { value }),
      ),
    );
    if (choices.some(([value]) => value === current)) select.value = current;
  }

  function setPressed(node, value) {
    node.setAttribute("aria-pressed", String(value));
  }

  function liveRegion() {
    const node = element("span", "live");
    node.setAttribute("role", "status");
    return node;
  }

  function formatProbability(value) {
    return `${(100 * value).toFixed(1)}%`;
  }

  const memberPercentage = new Intl.NumberFormat("en", {
    style: "percent", maximumFractionDigits: 5,
  });

  function formatNats(value) {
    return `${value.toFixed(4)} nats`;
  }

  function displayedEntropyChange(entropies, a, b) {
    return Number(entropies[b].toFixed(4)) - Number(entropies[a].toFixed(4));
  }

  function contribution(value, measure) {
    const digits = measure === "P" ? 2 : 4;
    const scaled = measure === "P" ? 100 * value : value;
    if (Math.abs(scaled) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
    return `${scaled > 0 ? "+" : "−"}${Math.abs(scaled).toFixed(digits)}`;
  }

  function unit(measure) {
    return measure === "P" ? "pp" : "nats";
  }

  function requestAsset(root, file, digest) {
    const path = `${root.dataset.root}${file}?v=${root.dataset.version ?? ""}`;
    if (!fetches.has(path)) {
      const bytes = digest.match(/../g).map((hex) => parseInt(hex, 16));
      const integrity = `sha256-${btoa(String.fromCharCode(...bytes))}`;
      const cache = failedAssets.has(path) ? "reload" : "default";
      fetches.set(path, fetch(path, { integrity, cache }).then(async (response) => {
        if (!response.ok) throw new Error(`Could not load ${file}`);
        failedAssets.delete(path);
        // Share the verified image between both panels for the lifetime of the page.
        if (file.endsWith(".png")) return URL.createObjectURL(await response.blob());
        return response.json();
      }).catch((error) => {
        fetches.delete(path);
        failedAssets.add(path);
        throw error;
      }));
    }
    return fetches.get(path);
  }

  async function loadView(root, scene, layout) {
    const [game, image] = await Promise.all([
      requestAsset(root, layout.file, layout.digest),
      requestAsset(root, scene.image, scene.imageDigest),
    ]);
    return { game, scene: { ...scene, image } };
  }

  function retryLoading(root, load) {
    const retry = button("Retry loading", "retry");
    retry.addEventListener("click", async () => {
      await load();
      if (document.activeElement === document.body) {
        root.querySelector(
          ".probly-demo-retry, .probly-demo-target-button[aria-pressed=true], .probly-demo-input-pane select",
        )?.focus();
      }
    });
    return retry;
  }

  function coalitionKey(visible, players) {
    return visible.reduce((result, id) => result + 2 ** (players - 1 - id), 0);
  }

  function regionLabel(game, id) {
    const name = game.names[id];
    return name && name !== `Region ${id}` ? `${id} · ${name}` : String(id);
  }

  function regionName(game, id) {
    return `Region ${regionLabel(game, id)}`;
  }

  function regionChoices(game) {
    return game.names.map((_, id) => [String(id), regionLabel(game, id)]);
  }

  function regionControls(game, label, toggle, highlight) {
    const keys = element("div", "chip-list");
    keys.setAttribute("role", "group");
    keys.setAttribute("aria-label", label);
    const buttons = game.names.map((_, id) => {
      const key = button(regionLabel(game, id));
      key.setAttribute("aria-label", regionName(game, id));
      key.addEventListener("click", () => toggle(id, key));
      // Changing the readout on focus would move the button between press and release.
      key.addEventListener("focus", () => highlight(id));
      key.addEventListener("blur", () => highlight(null));
      return key;
    });
    keys.append(...buttons);
    return keys;
  }

  function showRegions(keys, visible) {
    [...keys.children].forEach((key, id) => setPressed(key, visible.includes(id)));
  }

  function describeVisible(visible, count) {
    if (visible.length === count) return `All ${count} regions visible`;
    if (!visible.length) return "No regions visible · class token only";
    return `Visible regions ${[...visible].sort((a, b) => a - b).join(", ")}`;
  }

  function credit(scene) {
    return element("p", "credit", `${scene.credit} · resized to model input`);
  }

  function markerPositions(locations, rows, cols) {
    // Place small regions first. Each badge needs room for two tokens on narrow screens.
    const positions = [];
    const order = locations.map((_, id) => id).sort((a, b) => locations[a].length - locations[b].length);
    const span = (values) => Math.max(...values) - Math.min(...values) + 1;
    for (const id of order) {
      const tokens = locations[id];
      const row = tokens.reduce((sum, [r]) => sum + r, 0) / tokens.length;
      const col = tokens.reduce((sum, [, c]) => sum + c, 0) / tokens.length;
      const rectangular = span(tokens.map(([r]) => r)) * span(tokens.map(([, c]) => c)) === tokens.length;
      const candidates = rectangular ? [[row, col], ...tokens] : [...tokens];
      const distance = ([r, c]) => (r - row) ** 2 + (c - col) ** 2;
      candidates.sort((a, b) => distance(a) - distance(b));
      positions[id] = candidates.find(([r, c]) =>
        Math.min(r, c, rows - 1 - r, cols - 1 - c) >= 0.5
        && positions.every(([y, x]) => Math.max(Math.abs(r - y), Math.abs(c - x)) >= 2),
      ) ?? candidates[0];
    }
    return positions;
  }

  function regionPanes(input, explanation, pointAt) {
    const panes = element("div", "panes");
    panes.append(input, explanation);
    regionPreviews.set(panes, pointAt);
    panes.addEventListener("pointermove", (event) => {
      if (event.pointerType === "touch") return;
      const id = event.target.dataset.player;
      if (id !== undefined) pointAt(Number(id));
      else if (event.target.closest("button, select")) pointAt(null);
    });
    panes.addEventListener("pointerleave", () => pointAt(null));
    return panes;
  }

  function map(scene, game, showImage, { choose, overlay = false } = {}) {
    const [rows, cols] = game.grid;
    const frame = element("div", showImage ? "map probly-demo-input" : "map");
    frame.style.aspectRatio = `${cols} / ${rows}`;
    if (showImage || overlay) {
      const photo = element("img", overlay ? "overlay-photo" : "map-photo");
      photo.src = scene.image;
      photo.alt = showImage ? scene.alt : "";
      frame.append(photo);
    }
    const layer = element("div", "tiles");
    layer.style.setProperty("--probly-rows", rows);
    layer.style.setProperty("--probly-cols", cols);
    layer.setAttribute("aria-hidden", "true");
    const locations = game.names.map(() => []);
    const tiles = game.tokens.map((id, i) => {
      const tile = element("span", "tile");
      const row = Math.floor(i / cols);
      const col = i % cols;
      locations[id].push([row, col]);
      tile.dataset.player = id;
      if (row && id !== game.tokens[i - cols]) tile.style.borderBlockStartWidth = "1px";
      if (col && id !== game.tokens[i - 1]) tile.style.borderInlineStartWidth = "1px";
      return tile;
    });
    layer.append(...tiles);
    const paints = showImage ? [] : regionFills(frame, locations, rows, cols);
    frame.append(layer);
    const outlines = regionOutlines(frame, game, rows, cols);
    if (choose) {
      frame.dataset.interactive = "";
      frame.addEventListener("click", (event) => {
        const id = event.target.dataset.player;
        if (id !== undefined) choose(Number(id));
      });
    }
    const markers = markerPositions(locations, rows, cols).map(([row, col], id) => {
      const marker = element("span", "marker", id);
      marker.dataset.player = id;
      marker.setAttribute("aria-hidden", "true");
      marker.style.left = `${100 * (col + 0.5) / cols}%`;
      marker.style.top = `${100 * (row + 0.5) / rows}%`;
      return marker;
    });
    frame.append(...markers);
    return {
      frame,
      show(visible) {
        const selected = new Set(visible);
        tiles.forEach((tile, index) => {
          tile.classList.toggle("probly-demo-masked", !selected.has(game.tokens[index]));
        });
      },
      color(values, limit) {
        paints.forEach((path, id) => {
          const value = values[id];
          if (value === undefined) path.style.fill = "var(--probly-no-value)";
          else {
            const fraction = Math.min(1, Math.abs(value) / limit);
            const hue = value < 0 ? "var(--probly-blue)" : "var(--probly-red)";
            path.style.fill = `color-mix(in srgb, ${hue} ${100 * fraction}%, var(--probly-zero))`;
          }
        });
      },
      focus(regions, pointed) {
        markers.forEach((marker, id) => {
          marker.toggleAttribute("data-emphasis", regions.includes(id));
          marker.toggleAttribute("data-pointed", id === pointed);
        });
        outlines.forEach((outline, id) => {
          outline.toggleAttribute("data-emphasis", regions.includes(id));
          outline.toggleAttribute("data-pointed", id === pointed);
        });
      },
      overlay(enabled) {
        frame.toggleAttribute("data-overlay", enabled);
      },
    };
  }

  function regionFills(frame, locations, rows, cols) {
    const svg = document.createElementNS(svgNamespace, "svg");
    svg.setAttribute("class", "probly-demo-fills");
    svg.setAttribute("viewBox", `0 0 ${cols} ${rows}`);
    svg.setAttribute("aria-hidden", "true");
    const paths = locations.map((locs) => {
      const path = document.createElementNS(svgNamespace, "path");
      path.setAttribute("d", locs.map(([row, col]) => `M${col} ${row}h1v1h-1z`).join(""));
      return path;
    });
    svg.append(...paths);
    frame.append(svg);
    return paths;
  }

  function regionOutlines(frame, game, rows, cols) {
    const svg = document.createElementNS(svgNamespace, "svg");
    svg.setAttribute("class", "probly-demo-outlines");
    svg.setAttribute("viewBox", `0 0 ${cols} ${rows}`);
    svg.setAttribute("aria-hidden", "true");
    const edges = game.names.map(() => []);
    for (const [index, id] of game.tokens.entries()) {
      const row = Math.floor(index / cols);
      const col = index % cols;
      if (!row || game.tokens[index - cols] !== id) edges[id].push(`M${col} ${row}h1`);
      if (!col || game.tokens[index - 1] !== id) edges[id].push(`M${col} ${row}v1`);
      if (row === rows - 1 || game.tokens[index + cols] !== id) edges[id].push(`M${col} ${row + 1}h1`);
      if (col === cols - 1 || game.tokens[index + 1] !== id) edges[id].push(`M${col + 1} ${row}v1`);
    }
    const paths = edges.map((segments) => {
      const path = document.createElementNS(svgNamespace, "path");
      path.setAttribute("d", segments.join(""));
      path.setAttribute("vector-effect", "non-scaling-stroke");
      return path;
    });
    svg.append(...paths);
    frame.append(svg);
    return paths;
  }

  function scale(limit, measure) {
    const legend = element("div", "scale");
    const track = element("div", "swatch");
    track.setAttribute("aria-hidden", "true");
    const ticks = element("div", "ticks");
    ticks.append(
      element("span", "", contribution(-limit, measure)),
      element("span", "", `0 ${unit(measure)}`),
      element("span", "", contribution(limit, measure)),
    );
    legend.append(track, ticks);
    return legend;
  }

  function metricList(entries) {
    const numbers = element("dl", "numbers simple");
    for (const [label, value] of entries) {
      const item = element("div");
      item.append(element("dt", "", label), element("dd", "", value));
      numbers.append(item);
    }
    return numbers;
  }

  function scoreValue(sample, index, measure) {
    const value = sample.scores[measure][index];
    return measure === "P" ? formatProbability(value) : formatNats(value);
  }

  function mapDetails() {
    const hint = "The map averages across all contexts and stays fixed when you edit the input.";
    const body = element("div", "pane-body");
    const legend = element("div");
    const caption = element("div", "map-caption");
    const selection = element("div", "pane-body");
    const readout = element("p", "map-readout");
    const scope = element("p", "map-scope");
    const hover = element("p", "map-hover");
    selection.append(readout, element("p", "map-hint", hint));
    caption.append(selection, hover);
    body.append(legend, caption, scope);
    return {
      body, legend, readout, scope,
      previewRegion(text) {
        hover.hidden = !text;
        hover.textContent = text ? `Preview · ${text}` : "";
        selection.style.visibility = text ? "hidden" : "";
      },
    };
  }

  function appendScoreCell(row, header, value) {
    const cell = element("td", "", value);
    cell.dataset.column = header.cells[row.cells.length].textContent;
    row.append(cell);
    return cell;
  }

  function scoreTable(reference, current, active) {
    const table = element("table", "score-table");
    table.setAttribute("aria-label", "Compare prediction scores");
    const caption = element("caption", "", "Entropy in nats. pp = percentage points. B − A uses unrounded scores.");
    const header = element("tr");
    for (const [label, selected] of [
      ["Score", false], [reference.label, active === reference.label],
      [current.label, active === current.label], ["B − A", false],
    ]) {
      const cell = Object.assign(element("th", "", label), { scope: "col" });
      cell.toggleAttribute("data-current", selected);
      header.append(cell);
    }
    const head = element("thead");
    head.append(header);
    const body = element("tbody");
    const labels = { ...scoreNames, P: "Probability" };
    for (const measure of Object.keys(measures)) {
      const result = element("tr");
      result.dataset.measure = measure;
      const label = Object.assign(element("th"), { scope: "row" });
      label.setAttribute("aria-label", labels[measure]);
      label.append(element("span", "score-label", labels[measure]), element("span", "score-code", measure));
      result.append(label);
      const values = [reference, current].map(({ sample, index, label }) => {
        const value = measure === "P"
          ? scoreValue(sample, index, measure) : sample.scores[measure][index].toFixed(4);
        return [value, label === active];
      });
      const value = contribution(current.sample.scores[measure][current.index]
        - reference.sample.scores[measure][reference.index], measure);
      values.push([measure === "P" ? `${value} pp` : value, false]);
      for (const [value, selected] of values) {
        const cell = appendScoreCell(result, header, value);
        cell.toggleAttribute("data-current", selected);
      }
      body.append(result);
    }
    table.append(caption, head, body);
    return table;
  }

  function stackPredictions(rail, members) {
    // Keep the horizontal probability exact. Only move overlapping dots vertically.
    const diameter = members.length > 3 ? 0.02 : 0.035;
    rail.style.setProperty("--probly-dot-width", `${100 * diameter}%`);
    const rightEdges = [];
    const order = [...members.keys()].sort((a, b) => members[a] - members[b]);
    for (const index of order) {
      const gap = rightEdges.findIndex((edge) => edge <= members[index]);
      const row = gap < 0 ? rightEdges.length : gap;
      rightEdges[row] = members[index] + 1.15 * diameter;
      rail.children[index].style.gridRow = row + 2;
    }
  }

  function predictionDetails(sample, index, title, label, drawName = "Head") {
    const { P, AU, EU, TU } = sample.scores;
    const members = sample.members[index];
    const panel = element("div", "prediction");
    const heading = element("div", "prediction-title", title);
    const rail = element("div", "rail");
    rail.setAttribute("role", "img");
    const kind = drawName === "Dropout draw" ? "dropout draws" : "ensemble heads";
    rail.setAttribute(
      "aria-label",
      `${label}: ${members.length} ${kind} from ${memberPercentage.format(Math.min(...members))} to ${memberPercentage.format(Math.max(...members))}; mean ${formatProbability(P[index])}`,
    );
    for (const [member, value] of members.entries()) {
      const mark = element("span", "dot");
      mark.title = `${drawName} ${member + 1} · ${memberPercentage.format(value)}`;
      mark.style.setProperty("--probly-position", `${100 * value}%`);
      rail.append(mark);
    }
    stackPredictions(rail, members);
    const mean = element("span", "mean");
    mean.title = `Mean · ${formatProbability(P[index])}`;
    mean.style.setProperty("--probly-position", `${100 * P[index]}%`);
    rail.append(mean);
    const ticks = element("div", "ticks");
    for (const text of ["0%", "50%", "100%"]) ticks.append(element("span", "", text));
    panel.append(heading, rail, ticks, entropyBar(AU[index], EU[index], TU[index]));
    const individual = element("details", "member-details");
    const list = element("ol", "member-list");
    members.forEach((value, index) => {
      list.append(element("li", "", `${drawName} ${index + 1} · ${memberPercentage.format(value)}`));
    });
    individual.append(element("summary", "", `Probabilities of ${members.length} ${kind}`), list);
    panel.append(individual);
    return panel;
  }

  function entropyBar(aleatoric, epistemic, total) {
    const bar = element("div", "entropy");
    bar.setAttribute(
      "aria-label",
      `Aleatoric ${formatNats(aleatoric)}, epistemic ${formatNats(epistemic)}, total ${formatNats(total)}. Values rounded.`,
    );
    bar.setAttribute("role", "img");
    const track = element("div", "entropy-track");
    for (const [part, value] of [["aleatoric", aleatoric], ["epistemic", epistemic]]) {
      const segment = element("span", `entropy-${part}`);
      segment.style.width = `${100 * value / Math.LN2}%`;
      segment.title = `${scoreNames[part === "aleatoric" ? "AU" : "EU"]} · ${formatNats(value)}`;
      track.append(segment);
    }
    const end = element("span", "entropy-end");
    end.style.left = `${100 * total / Math.LN2}%`;
    track.append(end);
    const ticks = element("div", "ticks");
    ticks.append(element("span", "", "0 nats"), element("span", "", "0.693 nats"));
    bar.append(track, ticks);
    return bar;
  }

  function individualScore(probability, measure) {
    if (measure === "P") return probability;
    if (probability === 0 || probability === 1) return 0;
    return -probability * Math.log(probability) - (1 - probability) * Math.log1p(-probability);
  }

  function spreadTerm(sample, measure, focus, partner) {
    const spread = sample.spread[measure];
    if (!spread) return null;
    if (partner === undefined) return spread.sv[focus];
    const index = sample.pairs[measure].findIndex(([first, second]) =>
      first === Math.min(focus, partner) && second === Math.max(focus, partner),
    );
    return spread.pairs[index];
  }

  function formatSpread(std, measure) {
    const value = measure === "P" ? (100 * std).toFixed(2) : std.toFixed(4);
    return `${value} ${unit(measure)}`;
  }

  function attributionLimit(game, label, measure, pairs) {
    const values = Object.values(game.methods).flatMap((method) => {
      const sample = method[label];
      return pairs ? sample.pairs[measure].map((pair) => pair[2]) : sample.sv[measure];
    });
    return Math.max(measure === "P" ? 0.001 : 0.0001, ...values.map(Math.abs));
  }

  function pairedValues(pairs, count, anchor) {
    const values = Array(count).fill(undefined);
    for (const [first, second, value] of pairs) {
      if (first === anchor) values[second] = value;
      if (second === anchor) values[first] = value;
    }
    return values;
  }

  function explorerGuides() {
    const guitar = { label: "Guitar", method: "ensemble" };
    return [
      {
        question: "P · How does revealing the lamp change its predicted probability?",
        label: "Lamp", method: "ensemble", measure: "P",
        before: [10, 11], after: [0, 10, 11],
        inputs: ["Lamp hidden", "Lamp shown"],
        finding: ({ P }, a, b) => `Adding the lamp region changes P by ${contribution(P[b] - P[a], "P")}\u00a0pp.`,
      },
      {
        question: "AU · Does more guitar evidence make individual heads more decisive?",
        ...guitar, measure: "AU", before: [3, 11], after: [3, 5, 11], inputs: ["Body hidden", "Body shown"],
        finding: ({ AU }, a, b) => displayedEntropyChange(AU, a, b) < 0
          ? "AU falls. The heads are more decisive on average in B."
          : interpretation.AU,
      },
      {
        question: "EU · Where does model disagreement change?",
        label: "Hat", method: "ensemble", measure: "EU",
        before: [8], after: [1, 8], inputs: ["Legs", "Legs + hat"],
        finding: ({ P, EU }, a, b) => Math.abs(P[b] - P[a]) < 0.01 && EU[b] > EU[a]
          ? "Mean probability moves less than one percentage point. Disagreement rises for this input. See Prediction details."
          : interpretation.EU,
      },
      {
        question: "TU · Can overall uncertainty rise while the heads agree more?",
        ...guitar, measure: "TU", before: [2, 9], after: [2, 5, 9], inputs: ["Body hidden", "Body shown"],
        finding: ({ TU, EU }, a, b) => displayedEntropyChange(TU, a, b) > 0 && displayedEntropyChange(EU, a, b) < 0
          ? "TU rises as the mean moves closer to 50%, while EU falls."
          : interpretation.TU,
      },
      {
        question: "Pairs · How do the guitar body and neck work together?",
        ...guitar, measure: "P", before: [], after: [5, 6], inputs: ["Neither", "Both"],
        pair: [5, 6],
      },
      {
        question: "Stability · Do all heads give the guitar neck the same contribution?",
        ...guitar, measure: "P", before: [5], after: [5, 6],
        inputs: ["Body", "Body + neck"], spread: true,
        finding: (_scores, _a, _b, measure) => measure === "AU"
          ? "Compare the entropy changes from A to B with the neck’s entropy contributions across all contexts."
          : "Compare the change from A to B with each head’s Shapley value below the maps. Select AU for individual entropy.",
      },
    ];
  }

  async function renderExplorer(root, data) {
    const status = element("p", "caption", "Loading saved predictions and explanations.");
    status.setAttribute("role", "status");
    root.replaceChildren(status);
    const { scene, game } = await loadView(root, data.scene, data.game);
    const methodField = selectField("Model sample");
    populate(methodField.select, Object.keys(game.methods).map((id) => [id, methods[id]]));
    const reset = button("Reset");
    reset.setAttribute("aria-label", "Reset explorer");
    const section = element("section", "section probly-demo-explorer");
    const announcement = liveRegion();
    const content = element("div", "stack");
    const toolbar = element("div", "toolbar");
    const targets = element("div", "target-buttons");
    targets.setAttribute("role", "group");
    targets.setAttribute("aria-label", "Choose an object to explain");
    const targetHelp = element("p", "presence-help");
    toolbar.append(targets, methodField.field, reset);
    const guides = element("details", "guide-menu");
    const list = element("div", "guide-list");
    for (const guide of explorerGuides()) {
      const jump = button(guide.question);
      jump.addEventListener("click", () => startInput(guide));
      list.append(jump);
    }
    guides.append(element("summary", "", "Try a question"), list);
    section.append(guides, targetHelp, toolbar, content, announcement);
    root.replaceChildren(section);

    let target;
    let measure;
    let renderSelection;

    function startInput(guide) {
      guides.open = false;
      announcement.textContent = "";
      targets.replaceChildren();
      methodField.select.value = guide?.method ?? "ensemble";
      target = guide?.label ?? "Dog";
      measure = guide?.measure ?? "EU";
      renderSelection = buildViews(guide);
      renderSelection();
    }

    function buildViews(guide) {
      const players = game.names.map((_, id) => id);
      const row = (visible) => coalitionKey(visible, players.length);
      const presets = game.presets;
      const guided = Boolean(guide);
      const revealed = guide?.after.find((id) => !guide.before.includes(id));
      const focus = guide?.pair?.[0] ?? revealed ?? 2;
      const partner = guide?.pair?.[1] ?? players.find((id) => id !== focus);
      const state = {
        masks: {
          A: guided ? [...guide.before] : [...players],
          B: guided ? [...guide.after] : null,
        },
        active: "A",
        guide: guided ? guide : null,
        get visible() {
          return this.masks[this.active];
        },
        view: guide?.pair ? "pairs" : "regions",
        focus,
        partner,
        pointed: null,
      };
      const sameRegions = (a, b) => coalitionKey(a, players.length) === coalitionKey(b, players.length);
      const getSample = () => game.methods[methodField.select.value][target];
      const comparing = () => state.masks.B !== null;

      const workspace = element("div", "workspace");
      const inputs = element("section", "stack probly-demo-input-pane");
      const inputHeading = element("h3", "pane-heading", "Visible input");
      const presetsField = selectField("Visible-region preset");
      const choices = presets.map(({ name }, index) => [String(index), name]);
      populate(presetsField.select, [["", "Custom selection"], ...choices]);
      presetsField.select.options[0].hidden = true;
      const sketch = map(scene, game, true, { choose: toggleRegion });
      const visibleNote = element("p", "caption");
      const comparisonSwitches = element("div", "comparison-switches");
      comparisonSwitches.setAttribute("role", "group");
      comparisonSwitches.setAttribute("aria-label", "Comparison inputs");
      const sides = ["A", "B"];
      const comparisonButtons = Object.fromEntries(sides.map((side) => {
        const control = button(side);
        control.addEventListener("click", () => keepInPlace(control, () => selectInput(side)));
        return [side, control];
      }));
      comparisonSwitches.append(...Object.values(comparisonButtons));
      const startComparison = button("Compare inputs");
      const leaveGuide = button("Leave guide");
      const exit = button("Exit comparison");
      const comparisonActions = element("div", "comparison-actions");
      comparisonActions.append(leaveGuide, exit);
      const inputControls = element("div", "pane-controls");
      inputControls.append(startComparison, comparisonSwitches);

      const actions = element("div", "controls");
      const showAll = button("Show all");
      const clearAll = button("Clear all");
      actions.append(showAll, clearAll);
      const inputTools = element("details", "input-tools");
      inputTools.append(element("summary", "", "Input options"));
      const feedback = element("p", "input-feedback");
      const regionKeys = regionControls(game, "Toggle visible regions", toggleRegion, highlightRegion);
      const selection = element("div", "selection");
      const controls = element("div", "stack");
      controls.append(presetsField.field, actions, feedback);
      selection.append(controls, regionKeys);
      inputTools.append(selection);
      const inputBody = element("div", "pane-body");
      inputBody.append(visibleNote, comparisonActions);
      inputs.append(inputHeading, inputControls, sketch.frame, inputBody);

      const results = element("div", "results");
      const resultHeading = element("h3", "pane-heading");
      resultHeading.tabIndex = -1;
      const scores = element("div");
      const guideQuestion = element("p", "guide-question");
      const scopeNote = element("p", "map-scope");
      results.append(resultHeading, guideQuestion, scores, scopeNote);

      const details = element("details", "details probly-demo-prediction-details");
      details.open = guide?.measure === "EU";
      const predictions = element("div", "predictions");
      const truth = element("p", "caption");
      const detailNote = element("p", "help");
      details.append(
        element("summary", "", "Prediction details"), truth,
        element("p", "help", railNote),
        predictions,
        element("p", "help", entropyNote),
        detailNote,
      );

      const explanation = element("section", "stack probly-demo-map-pane");
      const heading = element("h3", "pane-heading");

      const measureOptions = element("div", "measure-buttons");
      measureOptions.setAttribute("role", "group");
      measureOptions.setAttribute("aria-label", "Measure to explain");
      const measureButtons = Object.keys(measures).map((name) => {
        const control = button(name, "measure-button");
        const label = name === "P" ? "Mean probability (P)" : scoreNames[name];
        control.setAttribute("aria-label", `Explain ${label}`);
        control.addEventListener("click", () => keepInPlace(control, () => chooseMeasure(name)));
        return [name, control];
      });
      measureOptions.append(...measureButtons.map(([, control]) => control));
      const mapControls = element("div", "pane-controls");
      const { body, legend, scope, readout, previewRegion } = mapDetails();
      const mapPreview = element("p", "map-preview");
      mapControls.append(mapPreview, measureOptions);

      const viewField = selectField("Explanation view");
      populate(viewField.select, [["regions", "Regions"], ["pairs", "Pairs"]], state.view);
      const picker = selectField("Inspect region");
      const partnerField = selectField("Pair partner");
      const choicesByRegion = regionChoices(game);
      populate(picker.select, choicesByRegion, String(focus));
      const overlayField = imageOverlay(true);
      const mapOptions = element("details", "map-options");
      const mapOptionsFields = element("div", "controls");
      mapOptionsFields.append(viewField.field, picker.field, partnerField.field, overlayField);
      mapOptions.append(
        element("summary", "", "Map options"), mapOptionsFields,
        element("p", "help", "Blue marks a negative contribution. Red marks a positive contribution."),
        element("p", "help", "Turn off Image overlay to compare solid contribution colors."),
      );

      const scoreMap = map(scene, game, false, { choose: chooseRegion, overlay: true });
      explanation.append(heading, mapControls, scoreMap.frame, body);
      const contrast = element("div", "stack probly-demo-pair-contrast");
      const spread = element("details", "details probly-demo-spread");
      const spreadHeading = element("summary");
      const spreadBody = element("div", "stack");
      spread.append(spreadHeading, spreadBody);
      spread.open = Boolean(guide?.spread);
      const workspaceDetails = element("div", "stack probly-demo-workspace-details");
      workspaceDetails.append(details, credit(scene));
      const panes = regionPanes(inputs, explanation, pointAt);
      const options = element("div", "options");
      options.append(inputTools, mapOptions);
      workspace.append(results, panes, options, contrast, spread, workspaceDetails);
      content.replaceChildren(workspace);

      let targetControls = new Map();

      function renderTargets() {
        const available = game.methods[methodField.select.value];
        const labels = Object.keys(available);
        targetHelp.hidden = labels.length === 1;
        targetHelp.textContent = "Using the visible regions, the model estimates how likely each object is to be in the image. Several can be present, so the percentages can add up to more than 100%.";
        if (labels.length !== targetControls.size || labels.some((label) => !targetControls.has(label))) {
          targetControls = new Map(labels.map((label) => {
            const control = button("", "target-button");
            const value = element("strong");
            control.append(element("span", "target-label", label), value);
            control.addEventListener("click", () => {
              target = label;
              announcement.textContent = `Selected label: ${label}.`;
              renderSelection();
            });
            return [label, { control, value }];
          }));
          targets.replaceChildren(...[...targetControls.values()].map(({ control }) => control));
        }
        for (const [label, { control, value }] of targetControls) {
          const prediction = predictionFor(state.visible, label);
          value.textContent = scoreValue(prediction.sample, prediction.index, "P");
          control.setAttribute("aria-label", `${label} present · ${value.textContent}`);
          setPressed(control, target === label);
        }
      }

      function predictionFor(visible, label = target) {
        return { sample: game.methods[methodField.select.value][label], index: row(visible) };
      }

      function visibleInputLabel() {
        const description = describeVisible(state.visible, players.length);
        return comparing() ? `Editing ${state.active} · ${description}` : description;
      }

      function announceInput() {
        announcement.textContent = `${visibleInputLabel()}. ${feedback.textContent}`;
      }

      function renderInput() {
        const preset = presets.findIndex(({ visible }) => sameRegions(visible, state.visible));
        presetsField.select.value = preset < 0 ? "" : String(preset);
        sketch.show(state.visible);
        visibleNote.textContent = visibleInputLabel();
        showRegions(regionKeys, state.visible);
        renderComparisonControls();
      }

      function renderComparisonControls() {
        guideQuestion.hidden = !state.guide?.question;
        guideQuestion.textContent = state.guide?.question?.split(" · ")[1] ?? "";
        startComparison.hidden = comparing();
        comparisonSwitches.hidden = !comparing();
        comparisonActions.hidden = !comparing();
        leaveGuide.hidden = state.guide === null;
        if (comparing()) {
          for (const [index, side] of sides.entries()) {
            const control = comparisonButtons[side];
            const presetLabel = state.guide?.inputs[index] ?? "";
            const description = presetLabel.replace("#", "Region ") || (side === "A" ? "Reference" : "Comparison");
            control.textContent = presetLabel ? `${side} · ${presetLabel}` : side;
            control.setAttribute("aria-label", `${side} · ${description}`);
            setPressed(control, side === state.active);
          }
        }
      }

      function renderPredictions() {
        const method = methodField.select.value;
        resultHeading.textContent = `${target} · ${methods[method] ?? method}`;
        if (comparing()) {
          scores.replaceChildren(scoreTable(
            { label: "A", ...predictionFor(state.masks.A) },
            { label: "B", ...predictionFor(state.masks.B) },
            state.active,
          ));
        } else {
          const { sample, index } = predictionFor(state.visible);
          const strip = metricList(Object.keys(measures).map(
            (name) => [scoreNames[name], scoreValue(sample, index, name)],
          ));
          Object.keys(measures).forEach((name, i) => { strip.children[i].dataset.measure = name; });
          strip.classList.add("probly-demo-score-strip");
          scores.replaceChildren(strip);
        }
        renderPredictionDetails();
        renderFeedback();
        highlightMeasure();
      }

      function highlightMeasure() {
        scores.querySelectorAll("[data-measure]").forEach((entry) => {
          entry.toggleAttribute("data-explained", entry.dataset.measure === measure);
        });
        const guide = state.guide;
        scopeNote.textContent = guide?.finding?.(getSample().scores, row(guide.before), row(guide.after), measure)
          ?? interpretation[measure];
      }

      function renderFeedback() {
        const { sample, index } = predictionFor(state.visible);
        const active = comparing() ? `${state.active} · ` : "";
        const shown = measure === "P" ? ["P"] : ["P", measure];
        const values = shown.map((key) => `${key} ${scoreValue(sample, index, key)}`).join(" · ");
        feedback.textContent = `${active}${target} · ${values}`;
      }

      function renderPredictionDetails() {
        const drawName = methodField.select.value === "dropout" ? "Dropout draw" : "Head";
        const verifiedLabel = scene.truth[target];
        truth.hidden = verifiedLabel !== 0 && verifiedLabel !== 1;
        truth.textContent = verifiedLabel === 1 ? "Full-image label: present." : "Full-image label: absent.";
        const expanded = [...predictions.querySelectorAll(".probly-demo-member-details")].map((item) => item.open);
        const chart = (visible, title) => {
          const { sample, index } = predictionFor(visible);
          return predictionDetails(sample, index, title, target, drawName);
        };
        if (!comparing()) {
          predictions.replaceChildren(chart(state.visible, "Current input"));
        } else if (sameRegions(state.masks.A, state.masks.B)) {
          predictions.replaceChildren(chart(state.visible, "A and B · Same visible regions"));
        } else {
          predictions.replaceChildren(chart(state.masks.A, "A · Reference"), chart(state.masks.B, "B · Comparison"));
        }
        predictions.querySelectorAll(".probly-demo-member-details").forEach((item, index) => {
          item.open = expanded[index] ?? false;
        });
        detailNote.textContent = comparing()
          ? "Select A or B above the image to edit that input."
          : "Use Compare inputs to keep a second selection.";
      }

      function renderExplanation() {
        const sample = getSample();
        const label = target;
        const { focus, partner, view } = state;
        const pairs = view === "pairs";
        const values = pairs
          ? pairedValues(sample.pairs[measure], players.length, focus)
          : sample.sv[measure];
        const limit = attributionLimit(game, label, measure, pairs);
        scoreMap.color(values, limit);
        scoreMap.overlay(overlayField.control.checked);
        legend.replaceChildren(scale(limit, measure));
        const title = pairs ? "Pairwise k-SII" : "Shapley values";
        heading.textContent = title;
        highlightMeasure();
        const id = pairs ? partner : focus;
        const region = pairs ? `Regions ${focus} + ${id}` : `Region ${id}`;
        mapPreview.textContent = `${region}: ${contribution(values[id], measure)}\u00a0${unit(measure)}`;
        scoreMap.frame.setAttribute("role", "img");
        scoreMap.frame.setAttribute("aria-label", `${target} · ${measures[measure]} · ${title}`);
        measureButtons.forEach(([name, control]) => setPressed(control, name === measure));
        picker.field.firstChild.textContent = pairs ? "First region" : "Inspect region";
        picker.select.value = String(focus);
        partnerField.field.hidden = !pairs;
        if (pairs) {
          const partners = choicesByRegion.filter(([id]) => Number(id) !== focus);
          populate(partnerField.select, partners, String(partner));
        }
        contrast.hidden = !pairs;
        if (pairs) renderPairContrast();
        const baseline = measure === "P" ? formatProbability(sample.baseline[measure]) : formatNats(sample.baseline[measure]);
        const end = sample.scores[measure][row(players)];
        const full = measure === "P" ? formatProbability(end) : formatNats(end);
        scope.textContent = `Empty input ${baseline} · full image ${full}. ${players.length} regions · 4,096 coalitions.`;
        renderSpread();
        renderFocus();
      }

      function highlightRegion(key) {
        const { focus, partner, view, pointed } = state;
        const selected = view === "pairs" ? [focus, partner] : [focus];
        sketch.focus(selected, pointed ?? key);
        scoreMap.focus(selected, pointed ?? key);
      }

      function renderFocus() {
        const { focus, partner, view, pointed } = state;
        const pairs = view === "pairs";
        highlightRegion();
        const sample = getSample();
        const values = pairs
          ? pairedValues(sample.pairs[measure], players.length, focus)
          : sample.sv[measure];
        function describe(id) {
          const label = pairs ? `Regions ${focus} and ${id}` : regionName(game, id);
          if (pairs && id === focus) return `${label}: Select a different partner`;
          const sd = spreadTerm(sample, measure, pairs ? focus : id, pairs ? id : undefined)?.std;
          const variability = sd === undefined ? "" : ` · SD ${formatSpread(sd, measure)}`;
          return `${label}: ${contribution(values[id], measure)}\u00a0${unit(measure)}${variability}`;
        }
        readout.textContent = describe(pairs ? partner : focus);
        previewRegion(pointed === null ? "" : describe(pointed));
      }

      function renderSpread() {
        const { focus, partner, view } = state;
        const pairs = view === "pairs";
        const sample = getSample();
        const term = spreadTerm(sample, measure, focus, pairs ? partner : undefined);
        spread.hidden = !term;
        if (!term) {
          spreadBody.replaceChildren();
          return;
        }

        const kind = methodField.select.value === "ensemble" ? "heads" : "draws";
        const metric = measure === "P" ? "probability" : "individual entropy";
        const indexName = pairs ? "k-SII" : "Shapley value";
        const name = pairs ? `${game.names[focus]} + ${game.names[partner]}` : game.names[focus];
        spreadHeading.textContent = `Compare contributions · ${sample.memberIds.length} ${kind} · ${name}`;

        const table = element("table", "score-table");
        table.setAttribute("aria-label", `${target} · ${metric} by member`);
        const header = element("tr");
        const localLabel = comparing() ? "B − A" : "Visible input";
        for (const label of ["Member", localLabel, indexName]) {
          header.append(Object.assign(element("th", "", label), { scope: "col" }));
        }
        const head = element("thead");
        head.append(header);
        const rows = element("tbody");
        const a = sample.members[row(state.masks.A)];
        const b = comparing() ? sample.members[row(state.masks.B)] : null;
        for (const [index, value] of term.values.entries()) {
          const tr = element("tr");
          tr.append(Object.assign(element("th", "", sample.memberIds[index]), { scope: "row" }));
          const first = individualScore(a[index], measure);
          const local = b
            ? contribution(individualScore(b[index], measure) - first, measure)
            : measure === "P" ? formatProbability(first) : first.toFixed(4);
          appendScoreCell(tr, header, local);
          appendScoreCell(tr, header, contribution(value, measure));
          rows.append(tr);
        }
        table.append(head, rows);
        const units = measure === "P" ? "Probability in %, differences and contributions in pp." : "All values in nats.";
        const sensitivity = comparing() ? "B − A compares just those two inputs." : "Visible input shows each prediction’s score.";
        const mean = pairs
          ? pairedValues(sample.pairs[measure], players.length, focus)[partner] : sample.sv[measure][focus];
        spreadBody.replaceChildren(
          element("p", "help", `${target} · ${metric}. ${units} ${sensitivity} The ${indexName} uses all contexts.`),
          table,
          element("p", "spread-stats", `Mean ${indexName}: ${contribution(mean, measure)} ${unit(measure)} · SD: ${formatSpread(term.std, measure)}`),
          element("p", "help", `SD describes the spread of these signed contributions across the observed ${kind}. It is not a confidence interval.`),
        );
      }

      function pairSelections() {
        const { focus, partner } = state;
        const context = state.visible.filter((id) => id !== focus && id !== partner);
        return [
          ["Neither", context], [`Only ${focus}`, [...context, focus]],
          [`Only ${partner}`, [...context, partner]], ["Both", [...context, focus, partner]],
        ];
      }

      function renderPairContrast() {
        const focusedIndex = [...contrast.querySelectorAll(".probly-demo-metric-button")].indexOf(document.activeElement);
        const selections = pairSelections();
        const values = selections.map(([, ids]) => getSample().scores[measure][row(ids)]);
        const actions = element("div", "pair-cells");
        for (const [index, [name, ids]] of selections.entries()) {
          const action = button("", "metric-button");
          const value = values[index];
          const text = measure === "P" ? formatProbability(value) : formatNats(value);
          action.append(element("span", "", name), element("strong", "", text));
          setPressed(action, sameRegions(ids, state.visible));
          action.addEventListener("click", () => changeVisible(ids, contrast));
          actions.append(action);
        }
        const expression = "Both − first only − second only + neither";
        const difference = values[3] - values[1] - values[2] + values[0];
        const local = `${contribution(difference, measure)}\u00a0${unit(measure)}`;
        const effect = `${expression}: ${local}.`;
        const context = [...selections[0][1]].sort((a, b) => a - b);
        const fixed = context.length
          ? `All four inputs also show ${context.length === 1 ? "region" : "regions"} ${context.join(", ")}.`
          : "All other regions stay hidden.";
        if (state.guide?.pair) {
          const global = pairedValues(getSample().pairs[measure], players.length, state.focus)[state.partner];
          scopeNote.textContent = `No other regions: ${local}. Across contexts: ${contribution(global, measure)} ${unit(measure)} (k-SII).`;
        }
        contrast.replaceChildren(
          element("h4", "", comparing() ? `Local pair comparison · editing ${state.active}` : "Local pair comparison"),
          element("p", "help", `Choose an input below to change regions ${state.focus} and ${state.partner}. ${fixed}`),
          actions,
          element("p", "", effect),
          element("p", "help", "This comparison uses unrounded scores in one context. k-SII summarizes the pair across contexts."),
        );
        if (focusedIndex >= 0) actions.children[focusedIndex]?.focus({ preventScroll: true });
      }

      function updateVisible() {
        renderInput();
        renderTargets();
        renderPredictions();
        if (state.view === "pairs") renderPairContrast();
        renderSpread();
      }

      function focusInputControls() {
        const top = toolbar.getBoundingClientRect().top;
        const margin = parseFloat(getComputedStyle(toolbar).scrollMarginBlockStart);
        const bottom = Math.max(results.getBoundingClientRect().bottom, sketch.frame.getBoundingClientRect().bottom);
        const anchor = bottom - top + margin <= window.innerHeight ? toolbar : results;
        anchor.scrollIntoView({ block: "start", behavior: "instant" });
        const control = comparing() ? comparisonButtons[state.active] : startComparison;
        const bounds = control.getBoundingClientRect();
        (bounds.bottom <= window.innerHeight ? control : resultHeading).focus({ preventScroll: true });
      }

      function clearGuide() {
        if (state.guide === null) return;
        state.guide = null;
        renderComparisonControls();
        highlightMeasure();
      }

      function selectInput(side) {
        state.active = side;
        updateVisible();
        announceInput();
      }

      function changeVisible(ids, control) {
        keepInPlace(control, () => {
          if (!sameRegions(state.visible, ids)) clearGuide();
          state.masks[state.active] = [...ids];
          updateVisible();
        });
        announceInput();
      }

      function toggleRegion(id, control = sketch.frame) {
        changeVisible(state.visible.includes(id)
          ? state.visible.filter((region) => region !== id)
          : [...state.visible, id], control);
      }

      function chooseMeasure(nextMeasure) {
        if (measure !== nextMeasure && !(state.guide?.spread && ["P", "AU"].includes(nextMeasure))) clearGuide();
        measure = nextMeasure;
        renderExplanation();
        renderFeedback();
        announcement.textContent = `Explaining ${measures[measure]} for ${target}. ${readout.textContent}`;
      }

      function pointAt(id) {
        if (state.pointed === id) return;
        state.pointed = id;
        renderFocus();
      }

      function chooseRegion(id) {
        if (state.view === "pairs") {
          if (id !== state.focus && id !== state.partner) {
            clearGuide();
            state.partner = id;
          }
        } else {
          if (id !== state.focus) clearGuide();
          state.focus = id;
        }
        renderExplanation();
      }

      presetsField.select.addEventListener("change", () => {
        if (presetsField.select.value) {
          changeVisible(presets[Number(presetsField.select.value)].visible, presetsField.select);
        }
      });
      showAll.addEventListener("click", () => changeVisible(players, showAll));
      clearAll.addEventListener("click", () => changeVisible([], clearAll));
      startComparison.addEventListener("click", () => {
        state.masks.B = [...state.masks.A];
        selectInput("B");
        focusInputControls();
      });
      leaveGuide.addEventListener("click", () => {
        clearGuide();
        focusInputControls();
        announcement.textContent = "Guide closed. Both comparison inputs kept.";
      });
      exit.addEventListener("click", () => {
        state.masks.A = [...state.visible];
        state.masks.B = null;
        state.guide = null;
        selectInput("A");
        focusInputControls();
        announcement.textContent = "Comparison ended. Visible regions unchanged.";
      });
      overlayField.control.addEventListener("change", () => scoreMap.overlay(overlayField.control.checked));
      viewField.select.addEventListener("change", () => {
        if (state.view !== viewField.select.value) clearGuide();
        state.view = viewField.select.value;
        if (state.focus === state.partner) state.partner = players.find((id) => id !== state.focus);
        renderExplanation();
      });
      picker.select.addEventListener("change", () => {
        const region = Number(picker.select.value);
        if (region !== state.focus) clearGuide();
        state.focus = region;
        if (state.focus === state.partner) state.partner = players.find((id) => id !== state.focus);
        renderExplanation();
      });
      partnerField.select.addEventListener("change", () => {
        const partner = Number(partnerField.select.value);
        if (partner !== state.partner) clearGuide();
        state.partner = partner;
        renderExplanation();
      });

      let firstRender = true;
      return () => {
        if (state.guide !== null && (state.guide.label !== target || state.guide.method !== methodField.select.value)) {
          clearGuide();
        }
        renderInput();
        renderTargets();
        renderPredictions();
        renderExplanation();
        if (firstRender && guided) focusInputControls();
        firstRender = false;
      };
    }

    methodField.select.addEventListener("change", () => renderSelection());
    reset.addEventListener("click", () => {
      startInput();
      announcement.textContent = "Explorer reset.";
      reset.scrollIntoView({ block: "nearest", behavior: "instant" });
    });
    startInput();
  }

  function showLoadFailure(root, retry) {
    const message = element("p", "help", "The interactive explanation could not be loaded.");
    message.setAttribute("role", "status");
    root.replaceChildren(message, retryLoading(root, retry));
  }

  async function start(root, data) {
    try {
      root.replaceChildren();
      await renderExplorer(root, data);
    } catch (error) {
      console.error("Could not start the probly demo:", error);
      showLoadFailure(root, () => start(root, data));
    }
  }

  function pageData() {
    const data = window.SHAPIQ_PROBLY;
    if (data?.version !== 3 || !data.scene?.imageDigest || !data.game?.digest) return null;
    return data;
  }

  let dataRetries = 0;
  async function reloadPageData() {
    for (const root of roots) {
      const status = element("p", "help", "Loading demo data.");
      status.setAttribute("role", "status");
      root.replaceChildren(status);
    }
    const { root, version } = roots[0].dataset;
    const loader = document.createElement("script");
    // A browser can reuse a broken script within the same page, even after a syntax error.
    loader.src = `${root}data.js?v=${version ?? ""}&retry=${++dataRetries}`;
    try {
      await new Promise((resolve, reject) => {
        loader.onload = resolve;
        loader.onerror = () => reject(new Error("Could not load probly demo data."));
        document.head.appendChild(loader);
      });
      const data = pageData();
      if (!data) throw new Error("Missing or unsupported probly demo data.");
      return data;
    } finally {
      loader.remove();
    }
  }

  async function startPage() {
    try {
      const data = pageData() ?? await reloadPageData();
      await Promise.all(roots.map((root) => start(root, data)));
    } catch (error) {
      console.error(error);
      roots.forEach((root) => showLoadFailure(root, startPage));
    }
  }

  protectControls();
  startPage();
})();
