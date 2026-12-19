# L3G-World Project Page — GitHub Pages

This directory contains the prepared static project page. `index.html` is the
entry point; no build step, Python backend, or external media host is required.
Videos, figures, chart data, 3D scenes, and viewer libraries are included locally.

## Publish

1. Put **this directory's contents** at the root of the repository's `gh-pages`
   branch. Keep `index.html`, `.nojekyll`, `assets/`, and `embeds/` together.
2. In the GitHub repository, open **Settings → Pages**.
3. Select **Deploy from a branch**, then **gh-pages** and **/(root)**, and save.
4. The project site will be available at
   `https://<owner>.github.io/<repository>/` after deployment completes.

Do not publish the parent `github/` directory or nest this directory inside the
selected publishing root. All application asset paths are relative, so the page
works under a repository URL as well as a domain root. No custom domain is set.

GitHub's instructions:
https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site

## Preview

From this directory:

```bash
python3 -m http.server 8000
```

Open `http://localhost:8000/`. Keep this local preview separate from the editable
project-page preview. The interactive Gaussian viewer requires WebGL2.

## Editing

- `index.html`: writing, author/resource links, section headings,
  TL;DR, and citation. The supplied BibTeX is also saved in `assets/data/l3g-world.bib`.
- `style.css`: typography, colors, and layout.
- `app.js`: qualitative galleries, tables, and synchronized playback.
- `assets/data/`: the current metrics and media manifests.
- `embeds/online/`: synchronized online-reconstruction input/RGB/VAE previews.
- `embeds/reconstruction/`: interactive Gaussian scenes and bundled libraries.

### Footer sizing

Search for `FOOTER SIZING CONTROLS` at the end of `style.css`.

| Variable | Current value | Example adjustment |
| --- | --- | --- |
| `--footer-font-size` | `16px` | Both the project name and subtitle in the footer. |

The footer is one paragraph, with only the project name in bold. On narrow windows
it wraps naturally while keeping the same font size.

### Hero sizing

Search for `HERO SIZING CONTROLS` near the end of `style.css`. Both title and
subtitle scale smoothly with window width using `clamp(minimum, preferred,
maximum)`. The subtitle uses one variable, with no separate narrow-desktop
override. Phones at 700px wide or less retain their existing mobile layout,
with a 24px subtitle.

| Variable | Current value | Controls |
| --- | --- | --- |
| `--hero-title-size` | `clamp(60px, 8.4vw, 118px)` | L3G-World title |
| `--hero-subtitle-size` | `clamp(29px, 2.7vw, 34px)` | Real-Time subtitle |
| `--hero-venue-size` | `20px` | ICLR 2027 label (18px on phones) |
| `--hero-author-size` | `16px` | Author names |
| `--hero-affiliation-size` | `16px` | Institution names |
| `--hero-note-size` | `14px` | Equal-contribution and corresponding-author notes |
| `--hero-top-space` | `24px` | Space above the title |
| `--hero-subtitle-gap` | `10px` | Title-to-subtitle gap |
| `--hero-venue-gap` | `16px` | Subtitle-to-venue gap (14px on phones) |
| `--hero-authors-gap` | `26px` | Venue-to-authors gap |
| `--hero-author-rows-gap` | `2px` | Gap between the first and second author rows |
| `--hero-affiliations-gap` | `12px` | Authors-to-institutions gap |
| `--hero-notes-gap` | `2px` | Institutions-to-contribution/correspondence-notes gap |
| `--hero-buttons-top` | `25px` | Space above resource buttons |
| `--hero-buttons-bottom` | `24px` | Buttons-to-teaser gap |
| `--hero-teaser-width` | `1180px` | Teaser width limit within the content column |

Reduce a font value to shrink that text, or a gap value to bring sections
closer. For example, change the title expression to `clamp(50px, 7vw, 90px)`
for a smaller title that still scales with window width. The teaser fits the
content column and retains its aspect ratio.

For tighter author spacing, try `--hero-author-rows-gap: 1px`,
`--hero-affiliations-gap: 8px`, and `--hero-notes-gap: 1px`.

### TL;DR sizing

Search for `TL;DR SIZING CONTROLS` near the end of `style.css`.

| Variable | Current desktop value | Example adjustment |
| --- | --- | --- |
| `--tldr-max-width` | `1180px` | Use `1000px` for a narrower box, or `90%` of the content column. |
| `--tldr-gap-before` | `20px` | Use `16px` to bring the box closer to the teaser. |
| `--tldr-gap-after` | `40px` | Use `24px` to bring the divider below the box closer. |
| `--tldr-padding-y` | `20px` | Use `18px` for less empty space inside the top/bottom border. |
| `--tldr-padding-x` | `32px` | Use `24px` for less empty space inside the left/right border. |
| `--tldr-line-height` | `1.6` | Use `1.5` for tighter text lines. |
| `--overview-top-space` | `52px` | Use `24px` to bring the Overview heading closer to the divider. |

The box width also fits within the whole-page content column. If that column
is already narrower than the TL;DR limit, increasing the limit has no effect.
The teaser's bottom margin is cleared so `--tldr-gap-before` alone controls
the outside gap above the box. The gap below the box has two parts: the space
before the divider and the space after it, controlled separately above.
Phones keep 22px before the box, 36px before/after the divider, and 20px inner
padding; edit the phone overrides below the main block to change those.

### Whole-page content width

Search for `GLOBAL CONTENT WIDTH CONTROLS` near the end of `style.css`. The
current responsive width settings are preserved across all `.wrap` sections:

| Variable | Current value | Example adjustment |
| --- | --- | --- |
| `--content-max-width` | `1240px` | Use `1040px` for a narrower desktop page. |
| `--content-screen-width` | `88vw` | Use `82vw` to limit width to 82% of the window. |
| `--content-screen-height` | `125vh` | Use `110vh` for narrower content in short windows. |
| `--content-height-floor` | `760px` | Use `640px` if very short windows should shrink further. |
| `--content-mobile-side-space` | `16px` | Use `24px` for narrower phone content, with 24px on each side. |

The smallest limit determines the desktop width. The height-based limit uses
`--content-height-floor`; narrower window widths can still reduce content below
that floor. Content
is 1240px wide at 1920x1080, 1000px at 1440x800, and 875px at 1280x700. These
are browser viewport dimensions. If changing one value has no visible effect,
another limit is already smaller. Phones retain their 16px side margins.
After saving, hard-refresh the preview with Cmd+Shift+R on macOS.

The original local page remains the editable source. This is a publication
snapshot, not a live synchronization of future edits. Internal filesystem paths
were removed from copied metadata; numerical measurements and media were kept.
Two unlinked legacy review directories are omitted; all sections of the current
project page are included.

Paper and arXiv link to the paper PDF and abstract. Models and any unfinished
author links remain inert placeholders. Real author links and the Code button
remain as in the source page.

This preparation does not commit, push, or enable GitHub Pages.
