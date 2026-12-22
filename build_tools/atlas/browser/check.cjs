"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

const path = process.argv[2];
assert(path, "Pass the generated atlas HTML path.");
const html = readFileSync(path, "utf8");
const model = html.match(/<script type="application\/json" id="model">([\s\S]*?)<\/script>/);
assert(model, "Missing atlas data.");
const { nodes, files, usage, phases, bridges, projects } = JSON.parse(model[1]);

async function assertFits(page) {
    const size = await page.evaluate(() => ({
        actual: document.documentElement.scrollWidth,
        viewport: document.documentElement.clientWidth,
    }));
    assert(size.actual <= size.viewport, JSON.stringify(size));
}

async function open(page, tab) {
    const link = page.getByRole("navigation").getByRole("link", { name: tab, exact: true });
    if ((await link.getAttribute("aria-current")) !== "page") await link.click();
    await page.locator("nav [aria-current]").filter({ hasText: tab }).waitFor();
}

async function checkPipelines(page) {
    for (const phase of phases) {
        await page
            .getByRole("link", { name: new RegExp("^" + phase.id + "\\b", "i") })
            .first()
            .click();
        const detail = page.getByRole("complementary");
        await detail.getByRole("heading", { name: phase.title, exact: true }).waitFor();
        assert((await detail.innerText()).includes(phase.output));
        await assertFits(page);
    }
    for (const bridge of bridges) {
        await page.getByRole("link", { name: bridge.title }).first().click();
        await page.getByRole("heading", { name: bridge.title, exact: true }).waitFor();
        for (const name of bridge.anchors) {
            await page
                .getByRole("complementary")
                .getByText(name, { exact: true })
                .first()
                .waitFor();
        }
        await assertFits(page);
    }
}

async function checkExplorer(page) {
    await page.keyboard.press("Control+k");
    const search = page.getByRole("searchbox", { name: "Search symbols" });
    const name = "shapiq.game.Game";
    await search.fill(name);
    await page.getByRole("heading", { name, exact: true }).waitFor();
    await page.getByLabel("All kinds").selectOption("class");
    await page.locator("#results a.result").filter({ hasText: name }).first().click();
    await page.getByRole("link", { name: "Read code" }).click();
    const definition = nodes.find((n) => n.q === name);
    await page.getByRole("heading", { name: files[definition.file].path, exact: true }).waitFor();
    assert.match(
        await page
            .locator(".line.selected")
            .allTextContents()
            .then((lines) => lines.join("\n")),
        /class Game\b/,
    );
    await page.goBack();
    await page.getByRole("heading", { name, exact: true }).waitFor();
    await page.reload();
    await page.getByRole("heading", { name, exact: true }).waitFor();
    await assertFits(page);
    await search.fill('"><img src=x onerror=alert(1)>');
    await page.getByText(/No symbols match/).waitFor();
    assert.equal(await page.locator("img").count(), 0);
    await page.getByRole("link", { name: "Reset" }).click();
    await page.getByRole("button", { name: "Next", exact: true }).first().click();
    await page.getByRole("button", { name: "Previous" }).first().click();

    const [id, file, line] = usage.find(
        ([, f, , , negative]) => files[f].role === "test" && !negative,
    );
    await search.fill(nodes[id].q);
    await page.getByRole("heading", { name: nodes[id].q, exact: true }).waitFor();
    const reference = page
        .getByRole("complementary")
        .getByRole("link")
        .filter({ hasText: files[file].path })
        .filter({ hasText: new RegExp("L" + line + "\\b") });
    await reference.first().click();
    await page.getByRole("heading", { name: files[file].path, exact: true }).waitFor();
    const text = await page.locator(".line.selected").first().textContent();
    assert.equal(text, line + files[file].source.split("\n")[line - 1]);
    await assertFits(page);
}

async function checkExperiments(page) {
    const notebook = (file) =>
        file.path.startsWith("experiments/") &&
        !file.path.includes("/tests/") &&
        file.path.endsWith(".ipynb");
    const notebooks = files.filter(notebook);
    if (!notebooks.length) return;
    for (const file of notebooks) assert.equal(file.role, "experiment", file.path);
    const [id, file] = usage.find(
        ([, f, , , negative]) =>
            files[f].lib === "shapiq" && files[f].role === "experiment" && !negative,
    );
    await open(page, "Explorer");
    await page.getByLabel("Any evidence").selectOption("experiment");
    await page.getByRole("searchbox", { name: "Search symbols" }).fill(nodes[id].q);
    await page.getByRole("heading", { name: nodes[id].q, exact: true }).waitFor();
    await page
        .getByRole("complementary")
        .getByRole("link")
        .filter({ hasText: files[file].path })
        .filter({ hasText: "Experiment · L" })
        .first()
        .click();
    await page.getByRole("heading", { name: files[file].path, exact: true }).waitFor();
    await page.getByLabel("All file types").selectOption("experiment");
    const search = page.getByRole("searchbox", { name: "Search files and code" });
    for (const notebook of notebooks) {
        await search.fill(notebook.path);
        await page.getByRole("heading", { name: notebook.path, exact: true }).waitFor();
        await page
            .locator("#results")
            .getByText(/· Experiment/)
            .first()
            .waitFor();
    }
    await assertFits(page);
}

async function checkCode(page) {
    await open(page, "Code");
    const search = page.getByRole("searchbox", { name: "Search files and code" });
    await search.fill("def quantify(");
    await page.locator(".line.selected").filter({ hasText: "def quantify(" }).first().waitFor();
    await assertFits(page);
    await search.fill("import");
    const next = page.getByRole("button", { name: "Next match" });
    await next.click();
    const chosen = await page.getByRole("spinbutton").inputValue();
    await page.reload();
    assert.equal(await page.getByRole("spinbutton").inputValue(), chosen);
    const go = page.getByRole("spinbutton");
    await go.fill("1");
    await go.press("Enter");
    await page
        .locator(".line.selected")
        .getByRole("link", { name: "Line 1", exact: true })
        .waitFor();
    await page.getByRole("heading", { name: "Source browser" }).waitFor();
}

// A rebuilt snapshot may assign the selected file a different numeric ID.
// Exercise the same reload handshake as the local preview without a network server.
async function checkRestore(page) {
    const title = page.getByRole("complementary").getByRole("heading").first();
    const expected = await title.textContent();
    const zoom = await page.locator("output").textContent();
    await page.evaluate(() => {
        window.dispatchEvent(new Event("atlas:reload"));
        const params = new URLSearchParams(location.hash.split("?")[1]);
        params.set("file", "0");
        history.replaceState(history.state, "", "#map?" + params);
    });
    await page.reload();
    assert.equal(await title.textContent(), expected);
    assert.equal(await page.locator("output").textContent(), zoom);
}

async function checkMap(page) {
    await open(page, "Map");
    const canvas = page.locator("canvas");
    await canvas.focus();
    await page.keyboard.press("+");
    assert.notEqual(await page.locator("output").textContent(), "100%");
    const box = await canvas.boundingBox();
    await page.mouse.move(box.x + 100, box.y + 100);
    await page.mouse.down();
    const original = page.url();
    await page.mouse.move(box.x + 140, box.y + 125, { steps: 4 });
    await page.mouse.up();
    await page.waitForURL((url) => url.href !== original);
    const panned = page.url();
    await page.reload();
    await canvas.waitFor();
    assert.equal(page.url(), panned);
    await page.getByRole("button", { name: "Fit all" }).click();
    assert.equal(await page.locator("output").textContent(), "100%");
    await page.getByLabel("Filter modules").fill("src/shapiq/game.py");
    const file = files.findIndex((f) => f.path === "src/shapiq/game.py");
    await page.getByLabel("Select module").selectOption(String(file));
    await page.getByRole("heading", { name: files[file].path, exact: true }).waitFor();
    await assertFits(page);
    await checkRestore(page);
    await page.getByRole("link", { name: "Read code" }).click();
    await page.getByRole("heading", { name: "Source browser" }).waitFor();
}

async function run() {
    const browser = await chromium.launch({ executablePath: process.env.ATLAS_CHROMIUM });
    try {
        const page = await browser.newPage({ offline: true });
        page.setDefaultTimeout(5000);
        const errors = [];
        page.on("pageerror", (error) => errors.push(error.message));
        page.on("console", (message) => {
            if (message.type() === "error") errors.push(message.text());
        });
        page.on("request", (request) => {
            if (!request.url().startsWith("file:")) errors.push(request.url());
        });
        for (const [width, height] of [
            [1440, 900],
            [390, 844],
        ]) {
            await page.setViewportSize({ width, height });
            await page.goto(pathToFileURL(path).href);
            await checkPipelines(page);
            await checkExplorer(page);
            await checkCode(page);
            await checkExperiments(page);
            await checkMap(page);
            await open(page, "Sources");
            for (const project of Object.values(projects)) {
                await page.getByText(project.commit, { exact: true }).waitFor();
            }
            await page.getByText("LICENSE", { exact: true }).first().click();
            await assertFits(page);
            assert.deepEqual(errors, []);
            console.log("Atlas passed at", width, "×", height);
        }
    } catch (error) {
        const currentPage = browser.contexts()[0]?.pages()[0];
        if (currentPage) {
            console.error("At", currentPage.url().split("#")[1]);
            console.error(
                "Fields",
                await currentPage
                    .locator("input")
                    .evaluateAll((items) => items.map((i) => i.value)),
            );
        }
        throw error;
    } finally {
        await browser.close();
    }
}

run().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
