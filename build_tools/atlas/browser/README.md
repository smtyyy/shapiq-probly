# Browser check for the architecture atlas

Run this opt-in check against an HTML file built from both complete source trees. The check
uses Playwright and Chromium only for development. The generated atlas has no browser dependencies.

From the repository root with Node.js 22 and npm available, install Playwright under
the ignored working directory and install its Chromium build once.

```sh
npm install --prefix .local-checks/atlas-check --no-save --no-audit --no-fund playwright@1.58.2
.local-checks/atlas-check/node_modules/.bin/playwright install chromium
```

On Linux add `--with-deps` to the browser install command if system dependencies are missing.
Pass the generated HTML path as the first argument.

```sh
NODE_PATH="$PWD/.local-checks/atlas-check/node_modules" \
  node build_tools/atlas/browser/check.cjs .local-checks/atlas/site/index.html
```

The check opens the local file offline. It exercises all phases and integration points,
source evidence, keyboard and pointer navigation, empty searches, saved selections,
full-text search, licenses and page width on narrow and wide screens. It exits with
a failure on JavaScript errors or network requests. Set `ATLAS_CHROMIUM` to an existing
Chromium executable to override the bundled browser.
