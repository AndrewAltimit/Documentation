# Authoring guide

How to write pages, figures and interactive labs for the notebook. People and AI agents follow the same rules.

## Pages

A page is Markdown under `github-pages/docs/` with this front matter and nothing else:

```yaml
---
layout: docs
title: "Relativity: Black Holes"     # "Topic: Page". The topic prefix is dropped in the on-page heading.
description: "One or two sentences, shown under the title and used by search."
permalink: /docs/physics/relativity/black-holes.html
---
```

The layout supplies the `h1`, the description, breadcrumbs, the contents list, previous/next links and the footer. **Do not write any of these in the page.** Start with a short opening paragraph, not a heading that repeats the title. Use `##` and `###` for structure.

Every page must be listed once in `github-pages/_data/nav.yml`. The build fails if the two disagree. Link to other pages relatively, to the `.html` (or directory) permalink.

### Writing

- Reference style: precise, direct, no filler. Say what the thing is, then how it works, then when it fails.
- Open with what the reader will be able to do or understand. Give the intuition or a concrete example before the formalism.
- Prefer a worked example with real numbers over another paragraph of description.
- State the date or version for anything that ages ("as of December 2026", "PostgreSQL 18"). Verify it; do not guess. Leave out figures you cannot source.
- Do not restate content another page owns. Link to it.
- End with a `## See also` list of the few most useful pages, one line each. Skip other closing sections.

### Building blocks

Callouts are blockquotes, with an optional tone: `tip`, `warning`, `danger`, `key`, `quote`.

```markdown
> **The one thing to remember.** Text of the callout.
{: .key }
```

Long proofs and listings can collapse:

```html
<details markdown="1">
<summary>Proof</summary>

Markdown and $math$ work here.

</details>
```

Math uses `$...$` inline and `$$...$$` on its own lines for display. Write ordinary TeX: the build shields inline math from the Markdown parser, so `_`, `\{` and `\\` need no extra escaping. Avoid math in headings. Write LaTeX commands, never Unicode symbols, inside display math (`scripts/lint_math.rb` checks). In a table cell use `\vert` or `\mid`, because `|` ends the cell. Escape literal dollars as `\$`; only `$...$` spans written as math are typeset.

Code goes in fenced blocks with a language. It must be correct and runnable as shown. Keep listings short enough to read.

`mermaid` blocks suit flows, sequences and state machines of up to about a dozen nodes. Do not set colours, `classDef` or `style`; the site themes them. For anything spatial or quantitative, draw an SVG figure.

## Figures

Inline SVG in a `figure`, using the class vocabulary from `assets/css/site.css` so it works in light and dark. Never hard-code a colour, font or `style`.

```html
<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="What the figure shows, in words">
  <rect class="box" x="20" y="40" width="160" height="60" rx="6"/>
  <text x="100" y="75" text-anchor="middle">Client</text>
  <path class="s1" d="M180 70H320"/>
</svg>
<figcaption>What to notice, not just what it is.</figcaption>
</figure>
```

| Class | Use |
|---|---|
| `box`, `hot` | Neutral container; emphasised container |
| `w1`-`w8` | Tinted fill with a matching stroke, data colour 1-8 |
| `s1`-`s8`, `sa` | Stroke only (curves), data colour 1-8 or the section accent |
| `f1`-`f8`, `fa` | Solid fill |
| `axis`, `grid`, `edge`, `dash` | Axes, gridlines, connectors, dashed modifier |
| `head` | Fill for arrowheads. Marker ids must be unique on the page |
| `t2`, `th`, `tm`, `ti`, `inv` on text | Secondary, bold, monospace, italic serif (symbols), text on a solid fill |

Rules: no blank lines inside the `<svg>`. Text 12px or larger at a viewBox width near 720 (the column is about 880px wide). Add `fig--small` for compact drawings, or `fig--wide` for dense ones that should scroll on a phone. Data colours have a fixed order: use `1` first, then `2`. Label lines directly instead of using a legend when you can. Never rely on colour alone. Compute curves (write a short script and paste the path); do not sketch them by eye.

## Labs

A lab is an interactive figure: a small ES module in `github-pages/assets/js/labs/<id>.js`, embedded with

```liquid
{% include lab.html id="double-pendulum" title="Double pendulum" caption="What to try, and what to notice." %}
```

on its own line with blank lines around it. Labs appear in the gallery automatically. Build one when *operating* the thing teaches something a static picture cannot: a parameter with a surprising effect, an algorithm with steps, a system with emergent behaviour.

The module's default export receives a `lab`:

```js
export default function (lab) {
  const s = lab.canvas({ aspect: 0.5, label: 'Damped oscillator, position against time' });
  const q = lab.slider({ label: 'Damping ratio', min: 0, max: 2, step: 0.01, value: 0.2 });
  const out = lab.readout('Overshoot');
  lab.draw(() => {
    s.clear();                                   // always first; returns the 2D context
    const p = s.plot({ x: [0, 20], y: [-1, 1], xlabel: 'time (s)', ylabel: 'position' });
    p.line((t) => response(t, q.value), { color: lab.colors.c1 });
    out(`${(100 * overshoot(q.value)).toFixed(0)}%`);
  });
}
```

| API | Purpose |
|---|---|
| `lab.canvas({aspect, height, minHeight, maxHeight, label, drag, parent})` | Crisp responsive canvas, CSS-pixel coordinates `s.w`, `s.h`, context `s.ctx` |
| `lab.row(n)` | `n` side-by-side containers to pass as `parent`; they stack on phones |
| `lab.draw(fn)`, `lab.redraw()` | Register the renderer. It re-runs on control, resize and theme changes |
| `lab.loop((dt, t) => {}, {autoplay})` | Advance a simulation. Adds Play/Pause, stops off screen, honours reduced motion |
| `lab.slider`, `select`, `toggle`, `button` | Controls. Read `.value`; `onInput` / `onChange` fire before the redraw |
| `lab.readout(label)` | Returns a setter for a live value under the figure |
| `lab.legend([['c1', 'Exact'], ...])` | Legend swatches |
| `lab.colors` | Current theme's `bg surface ink ink2 ink3 line line2 grid accent c1..c8`. Read inside `draw`, never cache |
| `s.plot({x, y, xlabel, ylabel, log, box, xticks, yticks, xfmt, yfmt})` | Axes; returns `line area points vline hline X Y invX invY box` |
| `s.text`, `s.dot`, `s.arrow` | Drawing helpers |
| `s.pointer({onDown, onMove, onUp, onHover, onLeave})` | Mouse and touch, in canvas coordinates. Return `false` from `onDown` when nothing was grabbed, or pass `sideways: true` for left-right scrubbing, so that a finger can still scroll the page. Pass `drag: true` to the canvas if it can be dragged |
| `lab.rng(seed)`, `clamp`, `mix`, `fmt`, `ticks`, `pow10` | Utilities |

`assets/js/labs/double-pendulum.js` and `light-bending.js` are worked examples.

Standards: the science or algorithm must be right (use a real integrator, the real update rule; say so in a comment). It must look meaningful before anyone touches it and with animation paused. Label axes with units. Two to four controls. No text under 12px. It must work at 340px wide and by touch, in both themes. Do not load libraries or data from the network. Keep the module under about 250 lines.
