# Hexrex website

The project site is static HTML, CSS and JavaScript. GitHub Pages serves the contents of [public/](public/) plus a copy of the [MIT license](../LICENSE) at the project path `/hexrex/`. The site displays recorded results. It does not run inference.

## Preview locally

From the repository root with Node.js 20 or later, run

```sh
node website/server.mjs
```

Open [127.0.0.1:3000/hexrex/](http://127.0.0.1:3000/hexrex/). The preview uses the same project path and license file as Pages. Set `PORT` to choose another port. The server binds to loopback by default.

Check the workflow tabs, copy button, benchmark selector, mobile navigation and footer. Visit `/hexrex/missing/page` to test the nested 404 page.

## Publish with GitHub Pages

In **Settings → Pages → Build and deployment**, set the source to **GitHub Actions**. The [Pages workflow](../.github/workflows/pages.yml) publishes the site when `main` changes the public assets, license or workflow in a public repository. Use **Actions → GitHub Pages → Run workflow** on `main` for an initial deployment or after a visibility change. The deployment environment reports the live URL.

Private repositories require [a plan that supports Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages). Automatic publishing stays off while the repository is private. The workflow only uploads `website/public/` after copying the license there. Keep models, binaries, credentials and device logs outside that directory.

Use relative URLs for page assets and links. If the project URL changes, update the canonical URL and Open Graph metadata in `public/index.html`, the base URL in `public/404.html` and the preview path in `server.mjs`.

## Sources

- The Japanese chat table uses the grouped draft and causal prefill rows in the [Fold8 measurements](../docs/FOLD8_PERFORMANCE.md#longer-dflash2-context-and-causal-prefill-on-v81). Keep the [project README](../README.md#performance) and table in sync.
- The [simulator measurements](https://github.com/upamune/hexrex/blob/3b88d65e61cc01a7dfc6b28d165fb1b04fbe4b6e/README.md#verified-gate-results-summary) compare one and six HVX workers. The initial GEMV values in `index.html` and the selector in `app.js` use the same cycle counts.
- The [brand assets](../docs/brand/) and chip concept rendering are local. The [font and icon notices](public/assets/licenses.txt) cover Geist, Geist Mono and Phosphor.
