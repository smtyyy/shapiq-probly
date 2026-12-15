// The browser displays saved explanations and evaluates new 6×6 inputs when necessary.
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
    limited: "Limited coverage",
    covered: "Broader coverage",
  };
  const railNote = "Read probabilities from left to right. Dots stack to avoid overlap. The diamond marks the mean.";
  const entropyNote = "The bar shows AU (within predictions) plus striped EU (disagreement). The end marks TU = AU + EU before rounding.";
  const svgNamespace = "http://www.w3.org/2000/svg";
  const fetches = new Map();
  const failedAssets = new Set();
  const previewVersions = new WeakMap();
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
    if (value === undefined) return "Unavailable";
    const digits = measure === "P" ? 2 : 4;
    const scaled = measure === "P" ? 100 * value : value;
    if (Math.abs(scaled) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
    return `${scaled > 0 ? "+" : "−"}${Math.abs(scaled).toFixed(digits)}`;
  }

  function unit(measure) {
    return measure === "P" ? "pp" : "nats";
  }

  function sceneById(data, id) {
    return data.scenes.find((scene) => scene.id === id);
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
        const game = await response.json();
        const version = response.headers.get("X-Probly-Layout");
        if (version) previewVersions.set(game, version);
        return game;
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

  function availableRows(game) {
    const lookup = game.rows && new Map(game.rows.map((key, index) => [key, index]));
    return (visible) => {
      const key = coalitionKey(visible, game.names.length);
      return lookup ? lookup.get(key) : key;
    };
  }

  // Validate this demo's binary, equally weighted samples. Only probly's scores are displayed.
  function binaryEntropy(probability) {
    if (probability === 0 || probability === 1) return 0;
    return -probability * Math.log(probability) - (1 - probability) * Math.log1p(-probability);
  }

  function unpackLivePrediction(prediction, memberCount) {
    const { scores, members } = prediction ?? {};
    if (!Array.isArray(members) || members.length !== memberCount || members.some(
      (value) => !Number.isFinite(value) || value < 0 || value > 1,
    ) || Object.keys(measures).some((measure) => !Number.isFinite(scores?.[measure]))) {
      throw new Error("The model returned an invalid prediction.");
    }
    const { P, AU, EU, TU } = scores;
    const mean = members.reduce((sum, value) => sum + value, 0) / members.length;
    const meanEntropy = members.reduce((sum, value) => sum + binaryEntropy(value), 0) / members.length;
    const tolerance = 1e-9;
    if (P < 0 || P > 1 || Math.abs(mean - P) > tolerance || Math.abs(meanEntropy - AU) > tolerance
      || Math.abs(binaryEntropy(mean) - TU) > tolerance || Math.abs(TU - AU - EU) > tolerance) {
      throw new Error("The model returned incompatible uncertainty scores.");
    }
    return {
      scores: Object.fromEntries(Object.keys(measures).map((measure) => [measure, [scores[measure]]])),
      members: [members],
    };
  }

  async function fetchPredictions(payload) {
    const timeout = AbortSignal.timeout(60000);
    try {
      const response = await fetch("/__probly__/predictions", {
        method: "POST",
        signal: timeout,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (response.status === 409) {
        throw new Error("Reload the documentation. Model and page versions differ.");
      }
      if (!response.ok) throw new Error("Start the local model server or retry.");
      return await response.json();
    } catch (error) {
      // Some browsers report AbortError even when the timeout fired.
      if (timeout.aborted) {
        throw new Error("The model did not respond in time. Retry the evaluation.", { cause: error });
      }
      if (error.name === "AbortError") {
        throw new Error("The request was interrupted. Retry the evaluation.", { cause: error });
      }
      throw error;
    }
  }

  async function requestLivePredictions(scene, layout, game, masks) {
    const version = layout.digest;
    const count = game.names.length;
    const masksByKey = new Map(masks.map((visible) => [coalitionKey(visible, count), visible]));
    const data = await fetchPredictions({
      scene: scene.id, layout: layout.id, version,
      masks: masks.map((visible) => Array.from({ length: count }, (_, id) => visible.includes(id))),
    });
    if (data?.scene !== scene.id || data.layout !== layout.id || data.version !== version
      || !Array.isArray(data.rows) || data.rows.length !== masksByKey.size) {
      throw new Error("The model response does not match the requested game.");
    }
    const rows = new Map();
    for (const row of data.rows) {
      const { mask, methods: predictions } = row ?? {};
      if (!Array.isArray(mask) || mask.length !== count || mask.some((value) => typeof value !== "boolean")) {
        throw new Error("The model response has an invalid region mask.");
      }
      const key = coalitionKey(mask.flatMap((visible, id) => visible ? [id] : []), count);
      if (!masksByKey.has(key) || rows.has(key)) {
        throw new Error("The model response does not match the requested regions.");
      }
      rows.set(key, Object.fromEntries(Object.entries(game.methods).map(([method, labels]) => [
        method, Object.fromEntries(Object.entries(labels).map(([label, sample]) => [
          label, unpackLivePrediction(predictions?.[method]?.[label], sample.members[0].length),
        ])),
      ])));
    }
    return rows;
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
    const side = Math.sqrt(game.names.length);
    const grid = Number.isInteger(side) && game.names.every((name, id) => name === `Region ${id}`);
    if (grid) {
      keys.classList.add("probly-demo-grid");
      keys.style.setProperty("--probly-columns", side);
    }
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
    if (grid) {
      keys.addEventListener("keydown", (event) => {
        const offsets = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: side, ArrowUp: -side };
        const offset = offsets[event.key];
        if (!offset || event.altKey || event.ctrlKey || event.metaKey) return;
        const current = buttons.indexOf(event.target);
        const next = current + offset;
        event.preventDefault();
        if (Math.abs(offset) === 1 && Math.floor(current / side) !== Math.floor(next / side)) return;
        buttons[next]?.focus();
      });
    }
    return keys;
  }

  function showRegions(keys, visible) {
    [...keys.children].forEach((key, id) => setPressed(key, visible.includes(id)));
  }

  function describeVisible(visible, count) {
    if (visible.length === count) return `All ${count} regions visible`;
    if (!visible.length) return "No regions visible · class token only";
    if (count > 16 && visible.length > 8) {
      const shown = `${visible.length} of ${count} regions visible`;
      const hidden = Array.from({ length: count }, (_, id) => id).filter((id) => !visible.includes(id));
      return hidden.length <= 8 ? `${shown} · hidden ${hidden.join(", ")}` : shown;
    }
    return `Visible regions ${[...visible].sort((a, b) => a - b).join(", ")}`;
  }

  function credit(scene) {
    const note = element("p", "credit", `${scene.credit} · resized to model input`);
    for (const [url, text] of [[scene.source, "Image source"], [scene.license, "License"]]) {
      if (!url) continue;
      if (!/^https?:\/\//i.test(url)) {
        note.append(` · ${url}`);
        continue;
      }
      const link = element("a", "", text);
      link.href = url;
      note.append(" · ", link);
    }
    return note;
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
    frame.toggleAttribute("data-many", game.names.length > 16);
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

  function mapDetails(exact) {
    const hint = exact
      ? "The map uses all region combinations and stays fixed as you edit the input."
      : "The map uses the same sampled combinations and stays fixed as you edit the input.";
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

  function scoreTable(reference, current, active, difference) {
    const table = element("table", "score-table");
    table.setAttribute("aria-label", "Compare prediction scores");
    const caption = element("caption", "", difference
      ? "Entropy in nats. pp = percentage points. B − A uses unrounded scores."
      : "Entropy in nats.");
    const header = element("tr");
    for (const [label, selected] of [
      ["Score", false], [reference.label, active === reference.label],
      [current.label, active === current.label], ...(difference ? [[difference, false]] : []),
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
        let value = "—";
        if (sample) {
          value = measure === "P"
            ? scoreValue(sample, index, measure) : sample.scores[measure][index].toFixed(4);
        }
        return [value, label === active];
      });
      if (difference) {
        const value = reference.sample && current.sample
          ? contribution(current.sample.scores[measure][current.index]
            - reference.sample.scores[measure][reference.index], measure)
          : "—";
        const change = measure === "P" && value !== "—" ? `${value} pp` : value;
        values.push([change, false]);
      }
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

  function attributionLimit(game, label, measure, pairs) {
    const values = Object.values(game.methods).flatMap((method) => {
      const sample = method[label];
      if (!sample) return [];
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

  function openingGuide(home) {
    const reveal = home.after.find((id) => !home.before.includes(id));
    return {
      scene: home.scene, layout: home.layout, label: home.label, method: home.method,
      before: home.before, after: home.after,
      inputs: [`#${reveal} hidden`, `#${reveal} shown`], measure: "EU",
      finding: () => `With region ${reveal} shown, the heads disagree more in B at almost the same mean.`,
    };
  }

  function explorerGuides(home) {
    const named = { scene: home.scene, layout: "parts", label: "Guitar", method: "ensemble" };
    return [
      {
        question: "P · How does revealing the lamp change its predicted probability?",
        ...named, measure: "P", label: "Lamp",
        before: [10, 11], after: [0, 10, 11],
        inputs: ["Lamp hidden", "Lamp shown"],
        finding: ({ P }, a, b) => `Adding the lamp region changes P by ${contribution(P[b] - P[a], "P")}\u00a0pp.`,
      },
      {
        question: "AU · Does more guitar evidence make individual heads more decisive?",
        ...named, measure: "AU", before: [3, 11], after: [3, 5, 11], inputs: ["Body hidden", "Body shown"],
        finding: ({ AU }, a, b) => displayedEntropyChange(AU, a, b) < 0
          ? "AU falls. The heads are more decisive on average in B."
          : interpretation.AU,
      },
      {
        question: "EU · Where does model disagreement change?",
        ...openingGuide(home),
      },
      {
        question: "TU · Can overall uncertainty rise while the heads agree more?",
        ...named, measure: "TU", before: [2, 9], after: [2, 5, 9], inputs: ["Body hidden", "Body shown"],
        finding: ({ TU, EU }, a, b) => displayedEntropyChange(TU, a, b) > 0 && displayedEntropyChange(EU, a, b) < 0
          ? "TU rises as the mean moves closer to 50%, while EU falls."
          : interpretation.TU,
      },
      {
        question: "Pairs · How do the guitar body and neck work together?",
        ...named, measure: "P", before: [], after: [5, 6], inputs: ["Neither", "Both"],
        pair: [5, 6],
      },
    ];
  }

  function renderExplorer(root, data, detailed) {
    const home = data.home;
    const initialTarget = home.defaultLabel ?? "Dog";
    const sceneField = selectField("Image");
    const layoutField = selectField("Regions");
    const methodField = selectField("Model sample");
    const reset = button("Reset");
    reset.setAttribute("aria-label", "Reset explorer");
    const controls = element("div", "controls");
    controls.append(sceneField.field, layoutField.field);
    const settings = element("details", "settings");
    settings.append(
      element("summary", "", "Image and layout"), controls,
      element("p", "help", "Changing the image or region layout starts a new input."),
    );
    populate(sceneField.select, data.scenes.map(({ id, title }) => [id, title]), home.scene);

    const section = element("section", "section probly-demo-explorer");
    const status = element("p", "caption");
    status.setAttribute("role", "status");
    const announcement = liveRegion();
    const content = element("div", "stack");
    const toolbar = element("div", "toolbar");
    const targets = element("div", "target-buttons");
    targets.setAttribute("role", "group");
    targets.setAttribute("aria-label", "Choose an object to explain");
    const context = element("div", "controls");
    context.append(methodField.field, reset, settings);
    const targetHelp = element("p", "presence-help");
    toolbar.append(targets, context);
    if (detailed) {
      const guides = element("details", "guide-menu");
      const list = element("div", "guide-list");
      for (const guide of explorerGuides(home)) {
        const jump = button(guide.question);
        jump.addEventListener("click", () => {
          guides.open = false;
          sceneField.select.value = guide.scene;
          chooseScene(guide);
        });
        list.append(jump);
      }
      const coverage = element("a", "", "Coverage · What changes with different training examples?");
      coverage.href = "#probly-training-coverage";
      list.append(coverage);
      guides.append(element("summary", "", "Try a question"), list);
      section.append(guides);
    } else {
      const start = button(`Try the ${home.label} comparison`);
      start.addEventListener("click", () => {
        sceneField.select.value = home.scene;
        chooseScene(openingGuide(home));
      });
      context.append(start);
    }
    section.append(targetHelp, toolbar, status, content, announcement);
    root.append(section);

    let sequence = 0;
    let target = initialTarget;
    let measure = "EU";
    let renderSelection = () => {};

    function restoreStart(announce = false) {
      if (announce) {
        settings.open = false;
        const menu = section.querySelector(".probly-demo-guide-menu");
        if (menu) menu.open = false;
      }
      sceneField.select.value = home.scene;
      return chooseScene(
        { layout: home.layout, label: initialTarget, method: home.method, measure: "EU" },
        announce,
      );
    }

    function chooseScene(guide, announceReset = false) {
      const scene = sceneById(data, sceneField.select.value);
      populate(layoutField.select, scene.layouts.map(({ id, title }) => [id, title]), guide?.layout);
      return chooseLayout(guide, announceReset);
    }

    async function chooseLayout(guide, announceReset = false) {
      const scene = sceneById(data, sceneField.select.value);
      const layout = scene.layouts.find(({ id }) => id === layoutField.select.value);
      const revision = ++sequence;
      announcement.textContent = "";
      content.replaceChildren();
      targets.replaceChildren();
      targetHelp.hidden = true;
      status.hidden = false;
      status.textContent = "Loading saved predictions and explanations.";
      methodField.select.disabled = true;
      renderSelection = () => {};

      try {
        const view = await loadView(root, scene, layout);
        if (revision !== sequence) return;
        const { game } = view;
        const method = guide?.method ?? methodField.select.value;
        populate(methodField.select, Object.keys(game.methods).map((id) => [id, methods[id] ?? id]), method);
        const haveLayout = !guide || guide.layout === layout.id;
        const accepted = haveLayout && (!guide || guide.label in game.methods[methodField.select.value]);
        status.hidden = haveLayout && accepted;
        if (!haveLayout) status.textContent = "The region layout for this question is unavailable.";
        else if (!accepted) status.textContent = `Saved predictions for ${guide.label} are unavailable for this game.`;
        const preferredLabel = accepted ? guide?.label : target;
        if (accepted && guide?.measure) measure = guide.measure;
        methodField.select.disabled = false;
        renderSelection = buildViews(view.scene, layout, game, accepted ? guide : undefined);
        renderSelection(preferredLabel);
        if (announceReset && accepted) announcement.textContent = "Explorer reset.";
      } catch (error) {
        if (revision !== sequence) return;
        status.hidden = false;
        status.textContent = "The image or predictions could not be loaded. Check your connection or reload the page.";
        content.replaceChildren(retryLoading(root, () => chooseLayout(guide, announceReset)));
        console.error(error);
      }
    }

    function buildViews(scene, layout, game, guide) {
      const players = game.names.map((_, id) => id);
      const row = availableRows(game);
      const presets = game.presets;
      const exhaustive = game.exact && (!game.rows || game.rows.length === 2 ** players.length);
      const previewVersion = previewVersions.get(game);
      const live = layout.id === "fine" && previewVersion === layout.digest;
      const canChooseRegions = exhaustive || live;
      const hasPairs = Object.values(game.methods).every((labels) => Object.values(labels).every(
        (sample) => Object.keys(measures).every((name) => sample.pairs?.[name]?.length > 0),
      ));
      const liveMeasurements = new Map();
      const pendingMasks = new Set();
      const failedMasks = new Map();
      const initial = presets.find(({ visible }) => visible.length === players.length) ?? presets[0];
      const guided = guide?.before && row(guide.before) !== undefined && row(guide.after) !== undefined;
      const revealed = guide?.after?.find((id) => !guide.before.includes(id));
      const focus = guide?.pair?.[0] ?? revealed ?? players[0];
      const partner = guide?.pair?.[1] ?? players.find((id) => id !== focus);
      const state = {
        masks: {
          A: guided ? [...guide.before] : [...initial.visible],
          B: guided ? [...guide.after] : null,
        },
        active: "A",
        guide: guided ? guide : null,
        get visible() {
          return this.masks[this.active];
        },
        view: guide?.pair && hasPairs ? "pairs" : "regions",
        focus,
        partner,
        pointed: null,
      };
      const sameRegions = (a, b) => coalitionKey(a, players.length) === coalitionKey(b, players.length);
      const getSample = () => game.methods[methodField.select.value][target];
      const comparing = () => state.masks.B !== null;

      const workspace = element("div", "workspace");
      workspace.toggleAttribute("data-live", live);
      const inputs = element("section", "stack probly-demo-input-pane");
      const inputHeading = element("h3", "pane-heading", "Visible input");
      const presetsField = selectField("Visible-region preset");
      const opening = scene.id === home.scene && layoutField.select.value === home.layout;
      const choices = presets.map(({ name, visible }, index) => {
        const label = opening && (name === "Before" || name === "After")
          ? describeVisible(visible, players.length) : name;
        return [String(index), label];
      });
      if (canChooseRegions) choices.unshift(["", "Custom selection"]);
      populate(presetsField.select, choices);
      if (canChooseRegions) presetsField.select.options[0].hidden = true;

      const sketch = map(scene, game, true, {
        choose: canChooseRegions ? toggleRegion : undefined,
      });
      const visibleNote = element("p", "caption");
      const modeNote = element("p", "caption");
      if (live) {
        modeNote.textContent = "Local model available. Choose any input. Global maps remain estimates.";
      } else if (previewVersion) {
        modeNote.textContent = "Model version mismatch. Reload the page. Only the four saved inputs are available.";
      } else {
        modeNote.textContent = "Four measured inputs. Use the local preview for other masks. Global maps are estimates.";
      }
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
      if (!canChooseRegions) inputControls.append(presetsField.field);

      const actions = element("div", "controls");
      const showAll = button("Show all");
      const clearAll = button("Clear all");
      actions.append(showAll, clearAll);
      const inputTools = element("details", "input-tools");
      inputTools.append(element("summary", "", "Input options"));
      const feedback = element("p", "input-feedback");
      const regionKeys = regionControls(game, "Toggle visible regions", toggleRegion, highlightRegion);
      if (canChooseRegions) {
        const selection = element("div", "selection");
        const controls = element("div", "stack");
        controls.append(presetsField.field, actions, feedback);
        selection.append(controls, regionKeys);
        inputTools.append(selection);
      } else inputTools.append(actions);
      const inputBody = element("div", "pane-body");
      const inputStatus = element("div", "input-status");
      inputStatus.hidden = game.exact;
      inputBody.append(visibleNote, inputStatus, comparisonActions);
      inputs.append(inputHeading, inputControls, sketch.frame, inputBody);

      const results = element("div", "results");
      const resultHeading = element("h3", "pane-heading");
      resultHeading.tabIndex = -1;
      const scores = element("div");
      const guideQuestion = element("p", "guide-question");
      const predictionStatus = element("p", "caption");
      predictionStatus.setAttribute("role", "status");
      predictionStatus.tabIndex = -1;
      const retryPredictions = button("Retry evaluation");
      const evaluationStatus = element("div", "controls");
      evaluationStatus.append(predictionStatus, retryPredictions);
      inputStatus.append(modeNote, evaluationStatus);
      const scopeNote = element("p", "map-scope");
      results.append(resultHeading, guideQuestion, scores, scopeNote);

      const details = element("details", "details probly-demo-prediction-details");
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
      const { body, legend, scope, readout, previewRegion } = mapDetails(game.exact);
      const mapPreview = element("p", "map-preview");
      mapControls.append(mapPreview, measureOptions);

      const viewField = selectField("Explanation view");
      populate(viewField.select, [["regions", "Regions"], ["pairs", "Pairs"]], state.view);
      viewField.field.hidden = !hasPairs;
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
      const diagnostics = element("div");
      const workspaceDetails = element("div", "stack probly-demo-workspace-details");
      workspaceDetails.append(details, diagnostics, credit(scene));
      const panes = regionPanes(inputs, explanation, pointAt);
      const options = element("div", "options");
      options.append(inputTools, mapOptions);
      workspace.append(results, panes, options, contrast, workspaceDetails);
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
          value.textContent = prediction.sample ? scoreValue(prediction.sample, prediction.index, "P") : "—";
          const awaiting = failedMasks.has(coalitionKey(state.visible, players.length))
            ? "prediction unavailable" : "awaiting prediction";
          control.setAttribute("aria-label", `${label} present · ${prediction.sample ? value.textContent : awaiting}`);
          setPressed(control, target === label);
        }
      }

      function predictionFor(visible, label = target) {
        const method = methodField.select.value;
        const index = row(visible);
        if (index !== undefined) return { sample: game.methods[method][label], index };
        const key = coalitionKey(visible, players.length);
        return { sample: liveMeasurements.get(key)?.[method]?.[label], index: 0 };
      }

      function currentMasks() {
        const inputs = comparing() ? [state.masks.A, state.masks.B] : [state.visible];
        return state.view === "pairs"
          ? inputs.concat(pairSelections().map(([, visible]) => visible))
          : inputs;
      }

      function loadMeasurements(control) {
        if (!live) return;
        const missing = new Map();
        for (const visible of currentMasks()) {
          const key = coalitionKey(visible, players.length);
          if (row(visible) === undefined && !liveMeasurements.has(key)
            && !pendingMasks.has(key) && !failedMasks.has(key)) {
            missing.set(key, visible);
          }
        }
        if (!missing.size) return;
        for (const key of missing.keys()) pendingMasks.add(key);
        requestLivePredictions(scene, layout, game, [...missing.values()]).then((rows) => {
          for (const [key, measurement] of rows) liveMeasurements.set(key, measurement);
        }).catch((error) => {
          let message = error.message;
          if (error instanceof TypeError) message = "Start the local model server or retry.";
          if (error.name === "SyntaxError") message = "The model returned an unreadable response. Retry the evaluation.";
          for (const key of missing.keys()) failedMasks.set(key, message);
        }).finally(() => {
          for (const key of missing.keys()) pendingMasks.delete(key);
          const wasRequested = (visible) => missing.has(coalitionKey(visible, players.length));
          if (!workspace.isConnected || !currentMasks().some(wasRequested)) return;
          keepInPlace(control, renderReadouts);
          if (wasRequested(state.visible)) announceInput();
        });
      }

      function renderEvaluationStatus() {
        const states = comparing()
          ? [["A", [state.masks.A]], ["B", [state.masks.B]]]
          : [["the visible input", [state.visible]]];
        if (state.view === "pairs" && canChooseRegions) {
          states.push(["the local pair comparison", pairSelections().map(([, visible]) => visible)]);
        }
        const evaluating = [];
        const unavailable = [];
        const failures = new Set();
        for (const [label, masks] of states) {
          const missing = masks.filter((visible) => !predictionFor(visible).sample);
          if (!missing.length) continue;
          const errors = missing.map((visible) => failedMasks.get(coalitionKey(visible, players.length))).filter(Boolean);
          if (errors.length) {
            errors.forEach((error) => failures.add(error));
            unavailable.push(label);
          } else evaluating.push(label);
        }
        const keepFocus = evaluationStatus.contains(document.activeElement);
        evaluationStatus.hidden = !evaluating.length && !unavailable.length;
        modeNote.style.visibility = evaluationStatus.hidden ? "" : "hidden";
        retryPredictions.hidden = !unavailable.length;
        predictionStatus.textContent = [
          unavailable.length ? `Could not evaluate ${unavailable.join(" and ")}. ${[...failures].join(" ")}` : "",
          evaluating.length ? `Evaluating ${evaluating.join(" and ")}…` : "",
        ].filter(Boolean).join(" ");
        if (keepFocus) {
          const statusControl = retryPredictions.hidden ? predictionStatus : retryPredictions;
          const next = evaluationStatus.hidden ? resultHeading : statusControl;
          next.scrollIntoView({ block: "nearest", behavior: "instant" });
          next.focus({ preventScroll: true });
        }
      }

      function visibleInputLabel() {
        const description = describeVisible(state.visible, players.length);
        return comparing() ? `Editing ${state.active} · ${description}` : description;
      }

      function announceInput() {
        announcement.textContent = predictionFor(state.visible).sample
          ? `${visibleInputLabel()}. ${feedback.textContent}`
          : visibleInputLabel();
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
            state.active, "B − A",
          ));
        } else {
          const { sample, index } = predictionFor(state.visible);
          const strip = metricList(Object.keys(measures).map(
            (name) => [scoreNames[name], sample ? scoreValue(sample, index, name) : "—"],
          ));
          Object.keys(measures).forEach((name, i) => { strip.children[i].dataset.measure = name; });
          strip.classList.add("probly-demo-score-strip");
          scores.replaceChildren(strip);
        }
        renderPredictionDetails();
        renderFeedback();
        highlightMeasure();
        renderEvaluationStatus();
      }

      function highlightMeasure() {
        scores.querySelectorAll("[data-measure]").forEach((entry) => {
          entry.toggleAttribute("data-explained", entry.dataset.measure === measure);
        });
        const guide = state.guide;
        scopeNote.textContent = guide?.finding?.(getSample().scores, row(guide.before), row(guide.after))
          ?? interpretation[measure];
      }

      function renderFeedback() {
        const { sample, index } = predictionFor(state.visible);
        const active = comparing() ? `${state.active} · ` : "";
        const shown = measure === "P" ? ["P"] : ["P", measure];
        const values = sample
          ? shown.map((key) => `${key} ${scoreValue(sample, index, key)}`).join(" · ")
          : failedMasks.has(coalitionKey(state.visible, players.length)) ? "Unavailable" : "Evaluating…";
        feedback.textContent = `${active}${target} · ${values}`;
      }

      function renderPredictionDetails() {
        const drawName = methodField.select.value === "dropout" ? "Dropout draw" : "Head";
        const verifiedLabel = scene.truth?.[data.encoder?.labels?.indexOf(target)];
        truth.hidden = verifiedLabel !== 0 && verifiedLabel !== 1;
        truth.textContent = verifiedLabel === 1 ? "Full-image label: present." : "Full-image label: absent.";
        const expanded = [...predictions.querySelectorAll(".probly-demo-member-details")].map((item) => item.open);
        const chart = (visible, title) => {
          const { sample, index } = predictionFor(visible);
          if (sample) return predictionDetails(sample, index, title, target, drawName);
          const key = coalitionKey(visible, players.length);
          return element("p", "caption", `${title} · ${failedMasks.has(key) ? "Unavailable" : "Evaluating…"}`);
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
        const indexName = pairs ? "Pairwise k-SII" : "Shapley values";
        const title = game.exact ? indexName : `Estimated ${pairs ? "pairwise k-SII" : indexName}`;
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
        contrast.hidden = !pairs || !canChooseRegions;
        if (pairs && canChooseRegions) {
          loadMeasurements();
          renderPairContrast();
        }
        renderEvaluationStatus();
        const baseline = measure === "P" ? formatProbability(sample.baseline[measure]) : formatNats(sample.baseline[measure]);
        const end = sample.scores[measure][row(players)];
        const full = measure === "P" ? formatProbability(end) : formatNats(end);
        const kind = game.exact
          ? `${players.length} regions · ${2 ** players.length} coalitions`
          : `${players.length} regions · estimated contributions`;
        scope.textContent = `Empty input ${baseline} · full image ${full}. ${kind}.`;
        const detailsWasOpen = diagnostics.firstElementChild?.open;
        diagnostics.replaceChildren(approximationChecks(game, methodField.select.value, label, measure, pairs));
        if (detailsWasOpen && diagnostics.firstElementChild) diagnostics.firstElementChild.open = true;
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
          return `${label}: ${contribution(values[id], measure)}\u00a0${unit(measure)}`;
        }
        readout.hidden = pairs || regionName(game, focus) === `Region ${focus}`;
        readout.textContent = describe(pairs ? partner : focus);
        previewRegion(pointed === null ? "" : describe(pointed));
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
        const values = selections.map(([, ids]) => {
          const { sample, index } = predictionFor(ids);
          return sample?.scores[measure][index];
        });
        const actions = element("div", "pair-cells");
        for (const [index, [name, ids]] of selections.entries()) {
          const action = button("", "metric-button");
          const value = values[index];
          const text = value === undefined ? "—" : measure === "P" ? formatProbability(value) : formatNats(value);
          action.append(element("span", "", name), element("strong", "", text));
          setPressed(action, sameRegions(ids, state.visible));
          action.disabled = value === undefined;
          action.addEventListener("click", () => changeVisible(ids, contrast));
          actions.append(action);
        }
        const expression = "Both − first only − second only + neither";
        const local = values.every(Number.isFinite)
          ? `${contribution(values[3] - values[1] - values[2] + values[0], measure)}\u00a0${unit(measure)}`
          : null;
        const effect = local ? `${expression}: ${local}.` : expression;
        const context = [...selections[0][1]].sort((a, b) => a - b);
        const fixed = context.length
          ? `All four inputs also show ${context.length === 1 ? "region" : "regions"} ${context.join(", ")}.`
          : "All other regions stay hidden.";
        if (state.guide?.pair && local) {
          scopeNote.textContent = `Interaction with no other regions: ${local}. The map averages across contexts.`;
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

      function renderReadouts() {
        renderTargets();
        renderPredictions();
        if (state.view === "pairs" && canChooseRegions) renderPairContrast();
      }

      function updateVisible(control) {
        renderInput();
        loadMeasurements(control);
        renderReadouts();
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
          updateVisible(control);
        });
        announceInput();
      }

      function toggleRegion(id, control = sketch.frame) {
        changeVisible(state.visible.includes(id)
          ? state.visible.filter((region) => region !== id)
          : [...state.visible, id], control);
      }

      function chooseMeasure(nextMeasure) {
        if (measure !== nextMeasure) clearGuide();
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
        } else state.focus = id;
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
      retryPredictions.addEventListener("click", () => {
        for (const visible of currentMasks()) failedMasks.delete(coalitionKey(visible, players.length));
        loadMeasurements();
        renderReadouts();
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
        if (state.view === "pairs" && region !== state.focus) clearGuide();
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
      return (preferred) => {
        const labels = Object.keys(game.methods[methodField.select.value]);
        const requested = preferred ?? target;
        target = labels.includes(requested) ? requested : labels[0];
        if (state.guide !== null && (state.guide.label !== target || state.guide.method !== methodField.select.value)) {
          clearGuide();
        }
        updateVisible();
        renderExplanation();
        if (firstRender && guided) focusInputControls();
        firstRender = false;
      };
    }

    sceneField.select.addEventListener("change", () => chooseScene());
    layoutField.select.addEventListener("change", () => chooseLayout());
    methodField.select.addEventListener("change", () => renderSelection());
    reset.addEventListener("click", async () => {
      await restoreStart(true);
      if (document.activeElement === reset) {
        reset.scrollIntoView({ block: "nearest", behavior: "instant" });
      }
    });
    return restoreStart();
  }

  function approximationChecks(game, method, label, measure, pairs) {
    const order = pairs ? 2 : 1;
    const rows = game.diagnostics?.rows?.filter(
      (row) => row.method === method && row.label === label && row.measure === measure
        && (row.order ?? 1) === order,
    ) ?? [];
    if (!rows.length) return document.createDocumentFragment();
    const details = element("details", "details");
    const summary = element("summary", "", "Approximation checks");
    const list = element("ol", "value-list");
    for (const { budget, seed, rmse, signAgreement } of rows) {
      const displayRmse = measure === "P" ? 100 * rmse : rmse;
      list.append(element(
        "li", "",
        `Budget ${budget}, seed ${seed}: RMSE ${displayRmse.toPrecision(3)} ${unit(measure)}, sign agreement for the five largest reference terms by magnitude ${formatProbability(signAgreement)}`,
      ));
    }
    const reference = game.exact
      ? "Deviations from the exact explanation."
      : "The reference is the largest-budget estimate with seed 0. Its exact error is unknown.";
    details.append(
      summary, list,
      element("p", "help", `${reference} This compares explanations of a fixed score.`),
    );
    return details;
  }

  async function renderCoverage(root, data) {
    const study = data.coverage;
    const source = sceneById(data, study.scene);
    const layout = source.layouts.find(({ id }) => id === study.layout);
    const [{ game, scene }, evaluation] = await Promise.all([
      loadView(root, source, layout), requestAsset(root, study.studyFile, study.digest),
    ]);
    const { methodBefore, methodAfter, label } = study;
    const ensembleBefore = game.methods[methodBefore][label];
    const ensembleAfter = game.methods[methodAfter][label];
    const row = availableRows(game);
    const players = game.names.map((_, id) => id);
    const initialPreset = game.presets.find(({ visible }) => visible.length === players.length)
      ?? game.presets[0];
    let visible = [...initialPreset.visible];
    let focus = players[0];
    let pointed = null;
    let values;
    const section = element("section", "section probly-demo-explorer");
    const workspace = element("div", "workspace");
    const results = element("div", "results");
    const scores = element("div");
    results.append(
      element("h3", "pane-heading", `${label} predictions`),
      element("p", "caption", `Verified absent in the full image · Seed ${evaluation.sample_seed}`),
      scores,
    );

    const input = element("section", "stack probly-demo-input-pane");
    const preset = selectField("Visible regions in both models");
    const choices = game.presets.map(({ name }, index) => [String(index), name]);
    populate(preset.select, [["", "Custom"], ...choices]);
    preset.select.options[0].hidden = true;
    const inputControls = element("div", "pane-controls");
    inputControls.append(preset.field);
    const sketch = map(scene, game, true, { choose: toggleRegion });
    const inputBody = element("div", "pane-body");
    const visibleNote = element("p", "caption");
    const announcement = liveRegion();
    const regionKeys = regionControls(game, "Toggle regions in both models", toggleRegion, highlightRegion);
    const feedback = element("p", "input-feedback");
    const inputTools = element("details", "input-tools");
    inputTools.append(
      element("summary", "", "Input options"),
      feedback,
      regionKeys,
    );
    inputBody.append(visibleNote, announcement);
    input.append(element("h3", "pane-heading", "Visible input"), inputControls, sketch.frame, inputBody);

    const explanation = element("section", "stack probly-demo-map-pane");
    const explain = selectField("Explain coverage");
    populate(explain.select, [[methodBefore, "Limited"], [methodAfter, "Broader"], ["difference", "Difference"]], "difference");
    const { body, legend, scope, readout, previewRegion } = mapDetails(game.exact);
    const mapControls = element("div", "pane-controls");
    const preview = element("p", "map-preview");
    mapControls.append(explain.field, preview);
    const heat = map(scene, game, false, { choose: chooseRegion, overlay: true });
    heat.frame.setAttribute("role", "img");
    const picker = selectField("Inspect coverage region");
    populate(picker.select, regionChoices(game));
    const mapOptions = element("details", "map-options");
    const overlayField = imageOverlay(false);
    overlayField.control.addEventListener("change", () => heat.overlay(overlayField.control.checked));
    mapOptions.append(element("summary", "", "Map options"), picker.field, overlayField);
    explanation.append(element("h3", "pane-heading", "Epistemic (EU) · Shapley values"), mapControls, heat.frame, body);
    const panes = regionPanes(input, explanation, pointAt);

    const observation = element("p", "help");
    const details = element("details", "details probly-demo-prediction-details");
    const predictions = element("div", "predictions");
    details.append(
      element("summary", "", "Coverage prediction details"),
      element("p", "help", railNote), predictions,
      element("p", "help", entropyNote),
    );
    const options = element("div", "options");
    options.append(inputTools, mapOptions);
    workspace.append(results, panes, options, observation, details, credit(scene));
    const studyDetails = element("details", "details");
    studyDetails.append(element("summary", "", "Results on held-out images"), coverageResults(evaluation));
    section.append(workspace, studyDetails);
    root.append(section);

    function updatePredictionDetails() {
      const index = row(visible);
      const disclosures = [...predictions.querySelectorAll(".probly-demo-member-details")];
      predictions.replaceChildren(
        predictionDetails(ensembleBefore, index, methods[methodBefore], label),
        predictionDetails(ensembleAfter, index, methods[methodAfter], label),
      );
      predictions.querySelectorAll(".probly-demo-member-details").forEach((list, side) => {
        list.open = disclosures[side]?.open ?? false;
      });
    }

    function renderCoverageScores(index) {
      scores.replaceChildren(scoreTable(
        { label: methods[methodBefore], sample: ensembleBefore, index },
        { label: methods[methodAfter], sample: ensembleAfter, index },
        methods[explain.select.value],
      ));
    }

    function updatePredictions() {
      const index = row(visible);
      const selectedPreset = game.presets.findIndex((entry) => row(entry.visible) === index);
      preset.select.value = selectedPreset < 0 ? "" : String(selectedPreset);
      sketch.show(visible);
      visibleNote.textContent = describeVisible(visible, players.length);
      showRegions(regionKeys, visible);
      feedback.textContent = `${label} · Limited ${scoreValue(ensembleBefore, index, "P")} · Broader ${scoreValue(ensembleAfter, index, "P")}`;
      renderCoverageScores(index);
      const full = visible.length === players.length;
      const allWrong = full && ensembleBefore.members[index].every((value) => value > 0.5);
      const corrected = ensembleAfter.scores.P[index] < 0.5;
      const moreDisagreement = ensembleAfter.scores.EU[index] > ensembleBefore.scores.EU[index];
      const note = allWrong
        ? `With limited coverage, all ${ensembleBefore.members[index].length} heads give Guitar a probability above 50%. The verified label is no guitar.`
        : "";
      observation.textContent = corrected && moreDisagreement && note
        ? `${note} Broader coverage corrects the prediction at the 50% cutoff. EU rises for this image in this run. Compare the group averages below.`
        : note;
      observation.hidden = !observation.textContent;
      updatePredictionDetails();
    }

    function changeVisible(regions) {
      visible = [...regions];
      updatePredictions();
      const index = row(visible);
      announcement.textContent = `${visibleNote.textContent}. ${label} probability: ${scoreValue(ensembleBefore, index, "P")} with limited coverage, ${scoreValue(ensembleAfter, index, "P")} with broader coverage.`;
    }

    function toggleRegion(id, control = sketch.frame) {
      keepInPlace(control, () => {
        changeVisible(visible.includes(id)
          ? visible.filter((region) => region !== id)
          : [...visible, id]);
      });
    }

    function renderCoverageMap() {
      const selected = explain.select.value;
      const isDifference = selected === "difference";
      const sample = game.methods[selected]?.[label];
      const exp = isDifference ? game.delta : {
        sv: sample.sv.EU,
        baseline: sample.baseline.EU,
        full: sample.scores.EU[row(players)],
      };
      values = exp.sv;
      const limit = isDifference
        ? Math.max(0.0001, ...values.map(Math.abs))
        : attributionLimit(game, label, "EU", false);
      heat.color(values, limit);
      const title = isDifference ? "EU with limited minus broader coverage" : `EU with ${methods[selected].toLowerCase()}`;
      heat.frame.setAttribute("aria-label", title);
      const format = isDifference ? (value) => contribution(value, "EU") : (value) => value.toFixed(4);
      legend.replaceChildren(scale(limit, "EU"));
      const direction = isDifference ? "Limited − broader · " : "";
      preview.textContent = `${direction}Full image: ${format(exp.full)} nats`;
      scope.textContent = `All coalitions · Empty input: ${format(exp.baseline)} nats.`;
      renderFocus();
    }

    function highlightRegion(key) {
      sketch.focus([focus], pointed ?? key);
      heat.focus([focus], pointed ?? key);
    }

    function renderFocus() {
      highlightRegion();
      const describe = (id) => `${regionName(game, id)}: ${contribution(values[id], "EU")} nats`;
      readout.textContent = describe(focus);
      previewRegion(pointed === null ? "" : describe(pointed));
    }

    function pointAt(id) {
      if (pointed === id) return;
      pointed = id;
      renderFocus();
    }

    function chooseRegion(id) {
      focus = id;
      pointed = null;
      picker.select.value = String(id);
      renderFocus();
      announcement.textContent = readout.textContent;
    }

    preset.select.addEventListener("change", () => {
      if (preset.select.value) changeVisible(game.presets[Number(preset.select.value)].visible);
    });
    explain.select.addEventListener("change", () => {
      renderCoverageScores(row(visible));
      renderCoverageMap();
    });
    picker.select.addEventListener("change", () => chooseRegion(Number(picker.select.value)));
    updatePredictions();
    renderCoverageMap();
  }

  function coverageResults(study) {
    const count = (role) => study.counts[role].positive + study.counts[role].negative;
    const panel = element("div", "stack");
    const training = element(
      "p", "help",
      `Limited coverage uses ${count("train_common") + count("train_limited")} training images. Broader coverage uses ${count("train_common") + count("train_covered")} training images, including ${count("train_covered")} examples from the lookalike group.`,
    );
    const details = element("details", "details");
    const table = element("table", "coverage-table");
    const caption = element(
      "caption", "",
      `Means over ${study.seeds.length} paired training runs with ${study.heads_per_seed} heads per ensemble. Log-loss, AU and EU in nats.`,
    );
    const header = element("thead");
    const heading = element("tr");
    for (const label of ["Score", "Limited", "Broader"]) {
      heading.append(Object.assign(element("th", "", label), { scope: "col" }));
    }
    header.append(heading);
    table.append(caption, header);
    const seedComparison = element("ul", "value-list");
    for (const [role, title] of [
      ["test_hard", "Similar instruments without a guitar"],
      ["test_ordinary", "Ordinary inputs"],
    ]) {
      const body = element("tbody");
      const group = element("tr");
      group.append(Object.assign(element("th", "", `${title} (${count(role)})`), {
        scope: "rowgroup", colSpan: 3,
      }));
      body.append(group);
      for (const [label, key] of [
        ["Log-loss", "log_loss_nats"], ["Brier", "brier"],
        ["AU", "aleatoric_nats"], ["EU", "epistemic_nats"],
      ]) {
        const row = element("tr");
        row.append(Object.assign(element("th", "", label), { scope: "row" }));
        for (const condition of ["limited", "covered"]) {
          const trials = study.trials.filter((trial) => trial.condition === condition);
          const mean = trials.reduce((sum, trial) => sum + trial.scores[role][key], 0) / trials.length;
          appendScoreCell(row, heading, mean.toFixed(4));
        }
        body.append(row);
      }
      table.append(body);
      const differences = study.seeds.map((seed) => {
        const limited = study.trials.find((trial) => trial.seed === seed && trial.condition === "limited");
        const covered = study.trials.find((trial) => trial.seed === seed && trial.condition === "covered");
        return covered.scores[role].epistemic_nats - limited.scores[role].epistemic_nats;
      });
      const lower = differences.filter((value) => value < -1e-12).length;
      const higher = differences.filter((value) => value > 1e-12).length;
      const equal = differences.length - lower - higher;
      const unchanged = equal ? ` and unchanged in ${equal}` : "";
      seedComparison.append(element(
        "li", "",
        `${title}: broader coverage yields lower EU in ${lower} of ${differences.length} runs, higher EU in ${higher}${unchanged}.`,
      ));
    }
    details.append(
      element("summary", "", "Check the change in EU across training runs"),
      seedComparison,
    );
    panel.append(
      training, table,
      element("p", "help", "Lower log-loss and Brier scores indicate better predictions on these test groups."),
      details,
    );
    return panel;
  }

  function showLoadFailure(root, retry) {
    const message = element("p", "help", "The interactive explanation could not be loaded.");
    message.setAttribute("role", "status");
    root.replaceChildren(message, retryLoading(root, retry));
  }

  async function start(root, data) {
    try {
      root.replaceChildren();
      if (root.dataset.step === "coverage") await renderCoverage(root, data);
      else await renderExplorer(root, data, root.dataset.step === "detail");
    } catch (error) {
      console.error("Could not start the probly demo:", error);
      showLoadFailure(root, () => start(root, data));
    }
  }

  function pageData() {
    const data = window.SHAPIQ_PROBLY;
    if (data?.version !== 2 || !data.home || !data.coverage || !Array.isArray(data.scenes)) return null;
    if (!data.scenes.length || data.scenes.some((scene) => !scene?.imageDigest)) return null;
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
