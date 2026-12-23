# HEXREX landing page

From the repository root, run the preview with Node.js 20 or later.

```sh
node website/server.mjs
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000). The server serves only `website/public/` and needs no package installation or build step. To use another port, set `PORT`. Only set `HOST=0.0.0.0` on a trusted network or behind an authenticated proxy. The server has no login of its own.

## Content and assets

- The four kernel comparisons come from the [Hexagon v81 simulator results](https://github.com/upamune/hexrex/blob/3b88d65e61cc01a7dfc6b28d165fb1b04fbe4b6e/README.md#verified-gate-results-summary). When updating them, check the initial GEMV values in the HTML, the selector in `public/app.js` and the source link. The site runs no inference or benchmarks.
- The setup examples use locally supplied LFM3 weights. Device deployment requires the Android and Hexagon tools listed in the [project README](../README.md).
- The [brand assets](../docs/brand/) are bundled locally. Keep `logo.svg`, `favicon.svg` and `tokens.css` in `public/assets/` in sync with `hexrex-dark.svg`, `avatar.svg` and `tokens.css` in the brand directory. The chip artwork is a concept rendering.
- [Geist and Phosphor licenses](public/assets/licenses.txt) accompany the fonts and icons.

The preview uses `noindex` and links to a private repository. No deployment workflow is configured here.
