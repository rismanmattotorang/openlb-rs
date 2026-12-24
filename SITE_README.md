# The website

The folder `site/` is the website of openlb-rs, published at <https://rismanmattotorang.github.io/openlb-rs/>. It is plain HTML, CSS and JavaScript. There is no build step, no dependency at run time and no tracking.

| Path | Content |
|---|---|
| `site/index.html` | the page, one section per topic, each with an `id` |
| `site/404.html` | shown for unknown addresses; it carries its own style, because GitHub serves it at any depth |
| `site/assets/css/site.css` | all styles; colours, fonts and spacing are variables at the top |
| `site/assets/js/site.js` | theme, menu, copy buttons, tabs, scroll reveal, the moving flow |
| `site/assets/fonts/` | Red Hat Display, Text and Mono (SIL Open Font License, `OFL.txt`) |
| `site/assets/img/` | logo, icons, the flow of the hero, the preview image for links |
| `site/paper/openlb-rs.pdf` | copy of `paper/openlb-rs.pdf` |
| `.github/workflows/pages.yml` | publishes `site/` on every push to `main` |

## Turn it on, once

In the repository on GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**. Until then the workflow `pages` stops at the step `configure-pages` with "Not Found", and nothing is published. Afterwards start the workflow `pages` again under **Actions**, or push.

## Preview

```bash
python3 -m http.server -d site
```

Then open <http://localhost:8000>. All links inside the site are relative, so it works below `/openlb-rs/` as well. Only `404.html`, `sitemap.xml`, `robots.txt` and the canonical and Open Graph tags hold the full address; change them there if the site moves.

## Edit

- **Text.** Edit `site/index.html`. Every number must come from the paper, `SPECS.md`, `docs/benchmarks.md` or a command in the repository. When one of these changes, change the page in the same commit.
- **Features, evidence, roadmap.** Copy an existing `article class="card"`, table row or `li` and change its text. The badge of a roadmap entry is `done`, `part` or `wait`.
- **Diagrams.** They are inline SVG in `index.html`. Boxes use the class `bx` (`hot` for the main one, `plan` for dashed), lines `ln`, and they follow the theme. Change text and coordinates directly.
- **Charts.** Bars are HTML. `--v` is the length between 0 and 1: the value divided by the largest value of the axis (75 for speed, 600 for operations). Change the printed number, `--v` and the table together.
- **Colours.** Change the variables at the top of `site.css`. The dark theme is there twice, once for the choice of the reader and once for that of the system; keep both equal. Text needs a contrast of 4.5 to 1.
- **Paper.** The workflow copies the current PDF from `paper/`. Copy it by hand for a local preview.

## The flow in the hero

The picture is a result of openlb-rs, not an illustration: `cases/cylinder2d_unsteady.toml` on 30 cells per diameter, run to 10 s and then continued from its checkpoint in steps of 5 ms (`max_time`, `--resume`), which gives the frames of one period of the vortex shedding. The colours show the vorticity, computed from the velocity in each `.vti` file. `wake-frames.webp` holds its frames in rows, `wake.webp` is the first one. The attributes `data-w`, `data-h`, `data-frames` and `data-cols` of the canvas describe the layout. Visitors who prefer less motion see the still picture, and everyone can pause it.

## Limits

- `robots.txt` has an effect only at the root of a domain. Below `/openlb-rs/` search engines ignore it; hand the sitemap to them directly if that matters.
- The site does not change the README, the paper or the source code.
