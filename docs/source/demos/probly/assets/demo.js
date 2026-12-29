/* Two players, one fixed reference game per training condition. */
(() => {
  const inputs = ["Cat on yellow", "Cat on blue", "Dog on yellow", "Dog on blue"];
  const measures = {
    probability: {label: "Mean P(dog)", short: "P(dog)", name: "Mean probability of dog"},
    total: {label: "Total · TU", short: "TU", name: "Entropy of the mean prediction"},
    aleatoric: {label: "Within · AU", short: "AU", name: "Mean entropy within heads"},
    epistemic: {label: "Disagreement · EU", short: "EU", name: "Disagreement between heads"},
  };
  // At 50% the colour effect for the dog would otherwise round to +0.00000.
  const number = value => value.toFixed(value !== 0 && Math.abs(value) < 1e-5 ? 7 : 5);
  const signed = value => (value < 0 ? "−" : value > 0 ? "+" : "") + number(Math.abs(value));
  function percent(p) {
    if (p > 0.99999) return ">99.999%";
    if (p < 0.00001) return "<0.001%";
    return (p * 100).toFixed(3) + "%";
  }
  const buttons = (group, entries) => Object.entries(entries).map(([id, label]) =>
    `<button type="button" data-${group}="${id}" aria-pressed="false">${label}</button>`
  ).join("");

  function mount(root, data) {
    const state = {rate: "90", input: 1, measure: "epistemic", member: "entropy"};
    const image = input =>
      `${root.dataset.root}${input < 2 ? "cat" : "dog"}.webp?v=${root.dataset.version}`;
    const colour = input => input % 2 ? "#2588dd" : "#eeab2f";
    const get = selector => root.querySelector(selector);
    const all = selector => root.querySelectorAll(selector);
    root.innerHTML = `
      <div class="pr-controls">
        <div><strong>Training pattern</strong><small>Cat on yellow · Dog on blue</small></div>
        <div role="group" aria-label="Share of training images per class following the pattern">
          ${buttons("rate", {50: "50%", 90: "90%", 100: "100%"})}
        </div>
      </div>
      <div class="pr-main">
        <div class="pr-input">
          <img width="384" height="384" alt="">
          <div role="group" aria-label="Portrait">${buttons("pet", ["Cat", "Dog"])}</div>
          <div role="group" aria-label="Background">${buttons("colour", ["Yellow", "Blue"])}</div>
        </div>
        <div class="pr-scores">
          <div class="pr-title"><strong class="pr-prediction"></strong><small class="pr-vote"></small></div>
          <div class="pr-heads" role="group" aria-label="Dog probabilities of the five heads">
            ${Array.from({length: 5}, (_, i) =>
              `<div><small>Head ${i + 1}</small><div class="pr-track"><div></div></div><span></span></div>`
            ).join("")}
          </div>
          <small>Explain one measure across all four images.</small>
          <div class="pr-measures" role="group" aria-label="Measure">
            ${buttons("measure", Object.fromEntries(Object.entries(measures).map(
              ([key, {label}]) => [key, `<span>${label}</span><b></b>`]
            )))}
          </div>
        </div>
      </div>
      <div class="pr-game">
        <div class="pr-title"><strong class="pr-metric"></strong><small class="pr-units"></small></div>
        <div class="pr-matrix" role="group" aria-label="Select any of the four inputs">
          ${buttons("input", inputs.map((name, i) =>
            `<img alt="" src="${image(i)}" style="background:${colour(i)}"><span>${name}</span><b></b>`
          ))}
        </div>
        <div class="pr-contrast"></div>
        <small>Fixed comparison · Cat on yellow → Dog on blue</small>
        <div class="pr-results">
          <div>Portrait SV<b></b></div><div>Colour SV<b></b></div><div>Pair (k-SII)<b></b></div>
        </div>
        <details>
          <summary>Compare the five heads’ explanations</summary>
          <div role="group" aria-label="Member measure">
            ${buttons("member", {probability: "P(dog)", entropy: "Individual entropy"})}
          </div>
          <table>
            <caption></caption>
            <thead><tr><th>Head</th><th>Portrait SV</th><th>Colour SV</th><th>Pair</th></tr></thead>
            <tbody></tbody>
          </table>
          <small class="pr-member-note"></small>
        </details>
      </div>
      <span class="pr-status" role="status" aria-atomic="true"></span>`;

    function render() {
      const {rate, input, measure, member} = state;
      const {outputs, members} = data.conditions[rate];
      const p = outputs.probability.values[input];
      const heads = Object.values(members);
      const votes = heads.filter(head => head.probability.values[input] >= 0.5).length;
      const correct = (p >= 0.5) === (input >= 2);
      const chosen = {...state, pet: input >> 1, colour: input % 2};
      for (const [key, value] of Object.entries(chosen)) {
        all(`[data-${key}]`).forEach(button => {
          button.setAttribute("aria-pressed", String(button.dataset[key] === String(value)));
        });
      }
      const portrait = get(".pr-input img");
      portrait.src = image(input);
      portrait.alt = inputs[input];
      portrait.style.backgroundColor = colour(input);
      const label = p >= 0.5 ? "Dog" : "Cat";
      get(".pr-prediction").textContent = `Prediction: ${label} · ${correct ? "correct" : "wrong"}`;
      get(".pr-vote").textContent = `P(dog) per head · ${votes} of 5 predict dog`;
      all(".pr-heads > div").forEach((item, i) => {
        const value = heads[i].probability.values[input];
        item.querySelector(".pr-track div").style.width = `${value * 100}%`;
        item.querySelector("span").textContent = percent(value);
      });
      all("[data-measure]").forEach(button => {
        const key = button.dataset.measure;
        const value = outputs[key].values[input];
        button.querySelector("b").textContent = key === "probability" ? percent(value) : number(value) + " nats";
        button.title = measures[key].name;
      });
      const {values, sv, pair} = outputs[measure];
      const {name, short} = measures[measure];
      get(".pr-metric").textContent = name;
      get(".pr-units").textContent = measure === "probability" ? "Probability scale · 0 to 1" : "Nats";
      all("[data-input] b").forEach((item, i) => { item.textContent = number(values[i]); });
      const [catYellow, catBlue, dogYellow, dogBlue] = values;
      get(".pr-contrast").textContent =
        `Yellow → blue changes ${short} by ${signed(catBlue - catYellow)} for the cat ` +
        `and ${signed(dogBlue - dogYellow)} for the dog.`;
      const terms = [...sv, pair];
      all(".pr-results b").forEach((el, i) => {
        const value = terms[i];
        el.textContent = signed(value);
        el.dataset.sign = value < 0 ? "negative" : "positive";
      });
      get("caption").textContent = member === "probability" ? "Changes in P(dog) · Δp" : "Changes in entropy · nats";
      get(".pr-member-note").textContent = member === "probability"
        ? "Averaging each column gives the contributions to the ensemble’s mean P(dog)."
        : "Averaging each column gives the contributions to AU. EU is defined across heads.";
      get("tbody").innerHTML = heads.map((head, i) => {
        const {sv, pair} = head[member];
        const cells = [...sv, pair].map(value => `<td>${signed(value)}</td>`).join("");
        return `<tr><th scope="row">${i + 1}</th>${cells}</tr>`;
      }).join("");
      const selected = get(`[data-measure="${measure}"] b`).textContent;
      get(".pr-status").textContent =
        `${rate}% training pattern. ${inputs[input]}. ${get(".pr-prediction").textContent}. ` +
        `${name} ${selected}. ${get(".pr-contrast").textContent}`;
    }

    root.addEventListener("click", event => {
      const button = event.target.closest("button");
      if (!button) return;
      const choice = button.dataset;
      if (choice.pet) state.input = 2 * Number(choice.pet) + state.input % 2;
      if (choice.colour) state.input = (state.input & 2) + Number(choice.colour);
      if (choice.input) state.input = Number(choice.input);
      if (choice.measure) state.measure = choice.measure;
      if (choice.rate) state.rate = choice.rate;
      if (choice.member) state.member = choice.member;
      render();
    });
    render();
  }

  document.querySelectorAll(".probly-demo").forEach(root => {
    const fallback = root.querySelector("noscript")?.textContent ?? "";
    const showFallback = () => {
      root.innerHTML = `<p>Interactive data unavailable. Showing the 90% example.</p>${fallback}`;
    };
    const start = () => {
      try {
        mount(root, window.shapiqProbly);
      } catch (error) {
        console.error("Could not display the uncertainty demo:", error);
        showFallback();
      }
    };
    if (window.shapiqProbly) {
      start();
    } else {
      // WebKit can cache a failed script request for the lifetime of the page.
      const loader = document.createElement("script");
      loader.src = `${root.dataset.root}data.js?v=${root.dataset.version}&retry=1`;
      loader.onload = start;
      loader.onerror = showFallback;
      document.head.appendChild(loader);
    }
  });
})();
