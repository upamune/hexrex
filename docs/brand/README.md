# HEXREX brand and design tokens

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./hexrex-dark.svg">
  <img src="./hexrex.svg" width="320" alt="HEXREX">
</picture>

The R doubles as a T. rex. The lettering leans forward by 12°. Use the SVG at its original proportions. All letters are paths, so the logo needs no installed fonts.

| Asset | Use |
| --- | --- |
| [Ink wordmark](./hexrex.svg) | Light backgrounds and print |
| [White wordmark with a mint R](./hexrex-dark.svg) | Dark backgrounds, including the README in dark mode |
| [Square avatar](./avatar.svg) | Small icons and profile images |
| [Loading animation](./loading.svg) | A decorative indicator while a request is running |

<img src="./avatar.svg" width="72" alt="The R on a mint background">
<img src="./loading.svg" width="128" alt="The R eating tokens">

The animation takes one bite per second and blinks every four seconds. It respects reduced motion. Use a separate text label for progress or throughput.

## Design tokens

[Data for design tools](./tokens.json) uses the [Design Tokens Community Group format](https://www.designtokens.org/tr/2025.10/format/). [CSS custom properties](./tokens.css) follow the same names. For example, `ui.accent` becomes `--hexrex-ui-accent`.

| Group | What it controls |
| --- | --- |
| `brand` | Ink, paper, navy, mint and sky. Use mint on navy or navy on mint for the R. |
| `ui` | The embedded dark theme. Sky marks actions and mint highlights healthy metrics. Use `ui.on-accent` for button text. |
| `font` | System text at 14 px, captions at 12 px, monospace metrics, weights and line height |
| `space`, `radius`, `size` | Padding and gaps, control and message corners, input height and maximum content width |
| `motion` | Bite duration and time between blinks |

Load `tokens.css` before using the variables in a page.

```css
.metric {
  background: var(--hexrex-ui-surface);
  color: var(--hexrex-ui-success);
  font: var(--hexrex-font-weight-bold) var(--hexrex-font-size-caption) / var(--hexrex-font-line-height) var(--hexrex-font-mono);
  padding: var(--hexrex-space-8) var(--hexrex-space-12);
  border-radius: var(--hexrex-radius-control);
}
```

## Updating the tokens

Edit `tokens.json` and regenerate the CSS with Python 3 from the repository root. The second command checks that the committed CSS matches the JSON.

```sh
python3 docs/brand/build_css.py
python3 docs/brand/build_css.py --check
```

The tokens document the styles in [the embedded server UI](../../host/hexrex_server.c). The server bundles its own CSS. Keep the corresponding tokens in sync when changing those styles.
