// The browser selects measured inputs and their precomputed global explanations.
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
  const methods = {
    ensemble: "Ensemble",
    dropout: "MC dropout",
  };
  const railNote = "Each dot shows one prediction. The diamond marks their mean.";
  const entropyNote = "The bar stacks AU (within predictions) and EU (between predictions). Its end shows their total.";
  const svgNamespace = "http://www.w3.org/2000/svg";
  const fetches = new Map();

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
    field.append(select);
    return { field, select };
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

  function requestAsset(root, file) {
    const path = `${root.dataset.root}${file}?v=${root.dataset.version ?? ""}`;
    if (!fetches.has(path)) {
      fetches.set(path, fetch(path).then((response) => {
        if (!response.ok) throw new Error(`Could not load ${file}`);
        return response.json();
      }).catch((error) => {
        fetches.delete(path);
        throw error;
      }));
    }
    return fetches.get(path);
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

  function regionName(game, id) {
    const numbered = `Region ${id}`;
    const name = game.names[id];
    return name && name !== numbered ? `${numbered} · ${name}` : numbered;
  }

  function describeVisible(visible, count) {
    if (visible.length === count) return `All ${count} regions visible`;
    if (!visible.length) return "Empty coalition · class token only";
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

  function map(root, scene, game, showImage, { choose, point, overlay = false } = {}) {
    const [rows, cols] = game.grid;
    const frame = element("div", showImage ? "map probly-demo-input" : "map");
    frame.style.aspectRatio = `${cols} / ${rows}`;
    frame.toggleAttribute("data-many", game.names.length > 16);
    if (showImage || overlay) {
      const photo = element("img", overlay ? "overlay-photo" : "map-photo");
      photo.src = `${root.dataset.root}${scene.image}`;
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
      layer.addEventListener("click", (event) => {
        const id = event.target.dataset.player;
        if (id !== undefined) choose(Number(id));
      });
    }
    if (point) {
      layer.addEventListener("pointerover", (event) => {
        const id = event.target.dataset.player;
        if (event.pointerType !== "touch" && id !== undefined) point(Number(id));
      });
      layer.addEventListener("pointerleave", () => point(null));
    }
    const markers = markerPositions(locations, rows, cols).map(([row, col], id) => {
      const marker = element("span", "marker", id);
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
      `${label}: ${members.length} ${kind} from ${formatProbability(Math.min(...members))} to ${formatProbability(Math.max(...members))}; mean ${formatProbability(P[index])}`,
    );
    for (const [member, value] of members.entries()) {
      const mark = element("span", "dot");
      mark.title = `${drawName} ${member + 1} · ${formatProbability(value)}`;
      mark.style.setProperty("--probly-position", `${100 * value}%`);
      mark.style.setProperty("--probly-vertical", `${25 + 25 * (member % 3)}%`);
      rail.append(mark);
    }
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

  function renderExplorer(root, data) {
    const home = data.home;
    const initialTarget = home.defaultLabel ?? "Dog";
    const sceneField = selectField("Image");
    const layoutField = selectField("Regions");
    const methodField = selectField("Model sample");
    const controls = element("div", "controls");
    controls.append(sceneField.field, layoutField.field);
    const settings = element("details", "settings");
    settings.append(
      element("summary", "", "Image and layout"), controls,
      element("p", "help", "Changing the image or region layout starts a new input."),
    );
    populate(sceneField.select, data.scenes.filter(({ id }) => id !== data.coverage.scene).map(({ id, title }) => [id, title]), home.scene);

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
    context.append(methodField.field, settings);
    const targetHelp = element("p", "presence-help",
      "Each percentage estimates whether that object is present, based on the visible regions. Several objects can be present at once.");
    toolbar.append(targets, context);
    section.append(targetHelp, toolbar, status, content, announcement);
    root.append(section);

    let sequence = 0;
    let target = initialTarget;
    let measure = "EU";
    let renderSelection = () => {};

    function chooseScene() {
      const scene = sceneById(data, sceneField.select.value);
      populate(layoutField.select, scene.layouts.map(({ id, title }) => [id, title]), scene.layouts[0].id);
      return chooseLayout();
    }

    async function chooseLayout() {
      const scene = sceneById(data, sceneField.select.value);
      const layout = scene.layouts.find(({ id }) => id === layoutField.select.value);
      const revision = ++sequence;
      content.replaceChildren();
      targets.replaceChildren();
      status.hidden = false;
      status.textContent = "Loading saved predictions and explanations.";
      methodField.select.disabled = true;
      renderSelection = () => {};

      try {
        const game = await requestAsset(root, layout.file);
        if (revision !== sequence) return;
        populate(methodField.select, Object.keys(game.methods).map((id) => [id, methods[id] ?? id]));
        methodField.select.disabled = false;
        status.hidden = true;
        renderSelection = buildViews(scene, layout, game);
        renderSelection();
      } catch (error) {
        if (revision !== sequence) return;
        if (revision === 1) throw error;
        status.hidden = false;
        status.textContent = "This region game could not be loaded.";
        console.error(error);
      }
    }

    function buildViews(scene, layout, game) {
      const players = game.names.map((_, id) => id);
      const row = availableRows(game);
      const presets = game.presets;
      const canChooseRegions = game.exact && (!game.rows || game.rows.length === 2 ** players.length);
      const hasPairs = Object.values(game.methods).every((labels) => Object.values(labels).every(
        (sample) => Object.keys(measures).every((name) => sample.pairs?.[name]?.length > 0),
      ));
      const initial = presets.find(({ visible }) => visible.length === players.length) ?? presets[0];
      const focus = players[0];
      const state = {
        visible: [...initial.visible], view: "regions", focus, partner: players[1], pointed: null,
      };
      const sameRegions = (a, b) => coalitionKey(a, players.length) === coalitionKey(b, players.length);
      const getSample = () => game.methods[methodField.select.value][target];

      const workspace = element("div", "workspace");
      const panes = element("div", "panes");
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

      const sketch = map(root, scene, game, true, {
        choose: canChooseRegions ? toggleRegion : undefined,
        point: pointAt,
      });
      const visibleNote = element("p", "caption");
      const modeNote = element("p", "caption");
      modeNote.hidden = game.exact;
      modeNote.textContent = "Four measured inputs. Global maps are estimated from sampled coalitions.";
      const inputControls = element("div", "pane-controls");
      inputControls.append(presetsField.field);

      const actions = element("div", "controls");
      const showAll = button("Show all");
      const clearAll = button("Clear all");
      actions.append(showAll, clearAll);
      const inputTools = element("details", "input-tools");
      inputTools.append(element("summary", "", "Input options"));
      inputTools.append(actions);
      const regionButtons = [];
      if (canChooseRegions) {
        const keys = element("div", "chip-list");
        keys.setAttribute("role", "group");
        keys.setAttribute("aria-label", "Toggle visible regions");
        for (const id of players) {
          const key = button(id);
          key.setAttribute("aria-label", regionName(game, id));
          key.addEventListener("click", () => toggleRegion(id));
          key.addEventListener("focus", () => pointAt(id));
          key.addEventListener("blur", () => pointAt(null));
          keys.append(key);
          regionButtons.push(key);
        }
        inputTools.append(element("p", "help", "Toggle a region on the image or with these buttons."), keys);
      }
      const inputBody = element("div", "pane-body");
      inputBody.append(visibleNote, modeNote, inputTools);
      inputs.append(inputHeading, inputControls, sketch.frame, inputBody);

      const results = element("div", "results");
      const resultHeading = element("h3", "pane-heading");
      resultHeading.tabIndex = -1;
      const scores = element("div");
      results.append(resultHeading, scores);

      const details = element("details", "details probly-demo-prediction-details");
      const predictions = element("div", "predictions");
      const truth = element("p", "caption");
      details.append(
        element("summary", "", "Prediction details"), truth,
        element("p", "help", railNote),
        predictions,
        element("p", "help", entropyNote),
      );

      const explanation = element("section", "stack probly-demo-map-pane");
      const heading = element("h3", "pane-heading");

      const measureOptions = element("div", "measure-buttons");
      measureOptions.setAttribute("role", "group");
      measureOptions.setAttribute("aria-label", "Measure to explain");
      const measureButtons = Object.keys(measures).map((name) => {
        const control = button(name, "measure-button");
        control.setAttribute("aria-label", `Explain ${measures[name]}`);
        control.addEventListener("click", () => chooseMeasure(name));
        return [name, control];
      });
      measureOptions.append(...measureButtons.map(([, control]) => control));
      const mapControls = element("div", "pane-controls");
      const readout = element("p", "map-readout");
      const mapPreview = element("p", "map-preview");
      mapControls.append(mapPreview, measureOptions);

      const viewField = selectField("Explanation view");
      populate(viewField.select, [["regions", "Regions"], ["pairs", "Pairs"]], state.view);
      viewField.field.hidden = !hasPairs;
      const picker = selectField("Inspect region");
      const partnerField = selectField("Pair partner");
      const regionChoices = players.map((id) => [String(id), regionName(game, id)]);
      populate(picker.select, regionChoices, String(focus));
      const overlayField = element("label", "check");
      const overlay = element("input");
      overlay.type = "checkbox";
      overlay.checked = true;
      overlayField.append(overlay, "Image overlay");
      const mapOptions = element("details", "map-options");
      const mapOptionsFields = element("div", "controls");
      mapOptionsFields.append(viewField.field, picker.field, partnerField.field, overlayField);
      mapOptions.append(
        element("summary", "", "Map options"), mapOptionsFields,
        element("p", "help", game.exact
          ? "This map summarizes effects over all coalitions. Editing the input changes the prediction scores above."
          : "This map estimates contributions from sampled coalitions. Editing the input changes the model predictions above."),
        element("p", "help", "Blue marks a negative contribution. Red marks a positive contribution."),
        element("p", "help", "Turn off Image overlay to compare solid contribution colors."),
      );

      const scoreMap = map(root, scene, game, false, {
        choose: chooseRegion, point: pointAt, overlay: true,
      });
      const legend = element("div");
      const scope = element("p", "map-scope");
      const mapBody = element("div", "pane-body");
      mapBody.append(legend, readout, scope, mapOptions);
      explanation.append(heading, mapControls, scoreMap.frame, mapBody);
      const contrast = element("div", "stack probly-demo-pair-contrast");
      const diagnostics = element("div");
      const workspaceDetails = element("div", "stack probly-demo-workspace-details");
      workspaceDetails.append(details, diagnostics, credit(scene));
      panes.append(inputs, explanation);
      workspace.append(results, panes, contrast, workspaceDetails);
      content.replaceChildren(workspace);

      let targetControls = new Map();

      function renderTargets() {
        const available = game.methods[methodField.select.value];
        const labels = Object.keys(available);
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
        const method = methodField.select.value;
        const index = row(visible);
        if (index === undefined) throw new Error("This input is missing from the measured game.");
        return { sample: game.methods[method][label], index };
      }

      function renderInput() {
        const preset = presets.findIndex(({ visible }) => sameRegions(visible, state.visible));
        presetsField.select.value = preset < 0 ? "" : String(preset);
        sketch.show(state.visible);
        visibleNote.textContent = describeVisible(state.visible, players.length);
        regionButtons.forEach((key, id) => setPressed(key, state.visible.includes(id)));
      }

      function renderPredictions() {
        const method = methodField.select.value;
        resultHeading.textContent = `${target} · ${methods[method] ?? method}`;
        const { sample, index } = predictionFor(state.visible);
        const strip = metricList(Object.keys(measures).map(
          (name) => [scoreNames[name], scoreValue(sample, index, name)],
        ));
        strip.classList.add("probly-demo-score-strip");
        scores.replaceChildren(strip);
        renderPredictionDetails();
      }

      function renderPredictionDetails() {
        if (!details.open) return;
        const drawName = methodField.select.value === "dropout" ? "Dropout draw" : "Head";
        const verifiedLabel = scene.truth?.[data.encoder?.labels?.indexOf(target)];
        truth.hidden = verifiedLabel !== 0 && verifiedLabel !== 1;
        truth.textContent = verifiedLabel === 1 ? "Full-image label: present." : "Full-image label: absent.";
        const expanded = predictions.querySelector(".probly-demo-member-details")?.open;
        const { sample, index } = predictionFor(state.visible);
        predictions.replaceChildren(predictionDetails(sample, index, "Current input", target, drawName));
        predictions.querySelector(".probly-demo-member-details").open = expanded ?? false;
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
        scoreMap.overlay(overlay.checked);
        legend.replaceChildren(scale(limit, measure));
        const indexName = pairs ? "Pairwise k-SII" : "Shapley values";
        const title = game.exact ? indexName : `Estimated ${pairs ? "pairwise k-SII" : indexName}`;
        heading.textContent = title;
        const id = pairs ? partner : focus;
        const region = pairs ? `Regions ${focus} + ${id}` : `Region ${id}`;
        mapPreview.textContent = `${region}: ${contribution(values[id], measure)} ${unit(measure)}`;
        scoreMap.frame.setAttribute("role", "img");
        scoreMap.frame.setAttribute("aria-label", `${target} · ${measures[measure]} · ${title}`);
        measureButtons.forEach(([name, control]) => setPressed(control, name === measure));
        picker.field.firstChild.textContent = pairs ? "First region" : "Inspect region";
        picker.select.value = String(focus);
        partnerField.field.hidden = !pairs;
        if (pairs) populate(partnerField.select, regionChoices.filter(([id]) => Number(id) !== focus), String(partner));
        contrast.hidden = !pairs || !canChooseRegions;
        if (pairs && canChooseRegions) renderPairContrast();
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

      function renderFocus() {
        const { focus, partner, view, pointed } = state;
        const pairs = view === "pairs";
        const selected = pairs ? [focus, partner] : [focus];
        sketch.focus(selected, pointed);
        scoreMap.focus(selected, pointed);
        const sample = getSample();
        const id = pointed ?? (pairs ? partner : focus);
        const value = pairs
          ? pairedValues(sample.pairs[measure], players.length, focus)[id]
          : sample.sv[measure][id];
        const label = pairs ? `Regions ${focus} and ${id}` : regionName(game, id);
        const valueText = value === undefined ? "Select a different partner" : `${contribution(value, measure)} ${unit(measure)}`;
        readout.hidden = pointed === null && (pairs || label === `Region ${id}`);
        readout.textContent = `${pointed === null ? "" : "Preview · "}${label}: ${valueText}`;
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
          const text = measure === "P" ? formatProbability(value) : formatNats(value);
          action.append(element("span", "", name), element("strong", "", text));
          setPressed(action, sameRegions(ids, state.visible));
          action.addEventListener("click", () => changeVisible(ids));
          actions.append(action);
        }
        const expression = "Both − first only − second only + neither";
        const effect = values.every(Number.isFinite)
          ? `${expression}: ${contribution(values[3] - values[1] - values[2] + values[0], measure)} ${unit(measure)}.`
          : expression;
        contrast.replaceChildren(
          element("h4", "", "Local pair comparison"),
          element("p", "help", `Keep the same context in all four inputs. ${describeVisible(selections[0][1], players.length)} with neither region selected.`),
          actions,
          element("p", "", effect),
          element("p", "help", "This difference uses the current context. k-SII summarizes the interaction across the game."),
        );
        if (focusedIndex >= 0) actions.children[focusedIndex]?.focus({ preventScroll: true });
      }

      function renderReadouts() {
        renderTargets();
        renderPredictions();
        if (state.view === "pairs" && canChooseRegions) renderPairContrast();
      }

      function updateVisible() {
        renderInput();
        renderReadouts();
      }

      function changeVisible(ids) {
        state.visible = [...ids];
        updateVisible();
        announcement.textContent = describeVisible(state.visible, players.length);
      }

      function toggleRegion(id) {
        changeVisible(state.visible.includes(id)
          ? state.visible.filter((region) => region !== id)
          : [...state.visible, id]);
      }

      function chooseMeasure(nextMeasure) {
        measure = nextMeasure;
        renderExplanation();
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
            state.partner = id;
          }
        } else state.focus = id;
        renderExplanation();
      }

      presetsField.select.addEventListener("change", () => {
        if (presetsField.select.value) changeVisible(presets[Number(presetsField.select.value)].visible);
      });
      showAll.addEventListener("click", () => changeVisible(players));
      clearAll.addEventListener("click", () => changeVisible([]));
      details.addEventListener("toggle", renderPredictionDetails);
      overlay.addEventListener("change", () => {
        scoreMap.overlay(overlay.checked);
        renderFocus();
      });
      viewField.select.addEventListener("change", () => {
        state.view = viewField.select.value;
        if (state.focus === state.partner) state.partner = players.find((id) => id !== state.focus);
        renderExplanation();
      });
      picker.select.addEventListener("change", () => {
        const region = Number(picker.select.value);
        state.focus = region;
        if (state.focus === state.partner) state.partner = players.find((id) => id !== state.focus);
        renderExplanation();
      });
      partnerField.select.addEventListener("change", () => {
        const partner = Number(partnerField.select.value);
        state.partner = partner;
        renderExplanation();
      });

      return () => {
        const labels = Object.keys(game.methods[methodField.select.value]);
        if (!labels.includes(target)) target = labels[0];
        updateVisible();
        renderExplanation();
      };
    }

    sceneField.select.addEventListener("change", () => chooseScene());
    layoutField.select.addEventListener("change", () => chooseLayout());
    methodField.select.addEventListener("change", () => renderSelection());
    return chooseScene();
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
        `Budget ${budget}, seed ${seed}: RMSE ${displayRmse.toPrecision(3)} ${unit(measure)}, sign agreement for the five largest reference terms ${formatProbability(signAgreement)}`,
      ));
    }
    const reference = game.exact
      ? "Deviations from the exact explanation."
      : "Stability relative to the estimate at the largest budget with seed 0.";
    details.append(
      summary, list,
      element("p", "help", `${reference} This compares explanations of a fixed score.`),
    );
    return details;
  }

  async function start(root, data) {
    const fallback = root.querySelector("noscript")?.textContent ?? "";
    try {
      if (data?.version !== 1) throw new Error("Missing or unsupported probly demo data.");
      root.replaceChildren();
      await renderExplorer(root, data);
    } catch (error) {
      console.error("Could not start the probly demo:", error);
      root.replaceChildren(element("p", "help", "The interactive explanation could not be loaded."));
      if (fallback) root.insertAdjacentHTML("beforeend", fallback);
    }
  }

  roots.forEach((root) => start(root, window.SHAPIQ_PROBLY));
})();
