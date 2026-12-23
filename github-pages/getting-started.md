---
layout: docs
title: Getting Started
description: "How the notebook is organised, how to find a page, and where to begin."
---

Andrew's Notebook is a technical reference: platform and cloud engineering, software systems, AI, games and graphics, physics, and the mathematics and theory beneath them. It is built for looking things up. Each topic also opens with an overview, and the introductory ones assume no background.

## Three ways in

- **You know what you want.** Press <kbd>/</kbd> or <kbd>Ctrl</kbd>+<kbd>K</kbd> (<kbd>Cmd</kbd>+<kbd>K</kbd> on a Mac) on any page. Search covers every page's title, headings and most distinctive words, and jumps straight to a section.
- **You want to learn something.** The [Topic Map](docs/topic-map.html) shows what each topic builds on, and has [reading paths by goal](docs/topic-map.html#reading-paths-by-role).
- **You want to look around.** The [Labs](docs/labs.html) page collects every interactive figure. Each one links to the explanation behind it.

## How it is organised

There are six sections. Each holds topics, each topic opens with an overview, and the pages after the overview go from introductory to advanced.

<figure class="fig fig--wide">
<svg viewBox="0 0 880 400" role="img" aria-label="Anatomy of a page: sections along the top bar with search, the current section's topics in the left sidebar, breadcrumbs, title and text with interactive figures in the middle, the page's own contents on the right, and previous and next links at the bottom">
  <defs><marker id="gs-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="140" y="10" width="600" height="380" rx="8"/>
  <path class="grid" d="M140 48H740M280 48V390M610 48V390"/>
  <text class="t2" x="156" y="34">Platform</text><text class="t2" x="216" y="34">Systems</text><text class="t2" x="274" y="34">AI</text><text class="t2" x="300" y="34">Games</text><text class="t2 th" x="350" y="34">Physics</text><text class="t2" x="406" y="34">Theory</text><text class="t2" x="458" y="34">Labs</text>
  <path class="sa" d="M350 47H393"/>
  <rect class="hot" x="640" y="19" width="86" height="21" rx="4"/><text class="t2" x="650" y="34">Search  /</text>
  <text class="t2" x="154" y="76">Classical</text>
  <text class="t2" x="154" y="98">Spacetime</text><text class="t2 th" x="164" y="118">Relativity</text>
  <text class="t2" x="174" y="138">Special</text><text class="t2" x="174" y="156">General</text><rect class="hot" x="168" y="164" width="100" height="21" rx="4"/><text class="t2" x="174" y="179">Black Holes</text><text class="t2" x="174" y="202">Cosmology</text>
  <text class="t2" x="154" y="226">Quantum</text>
  <text class="t2" x="296" y="76">Home / Physics / Relativity</text>
  <text class="th" x="296" y="104">Black Holes</text>
  <path class="grid" d="M296 122H590M296 136H570M296 150H584"/>
  <rect class="w1" x="296" y="166" width="298" height="120" rx="6"/><text class="t2" x="308" y="186">Interactive</text>
  <path class="s2" d="M320 262C390 262 430 240 440 232C458 214 430 206 428 224C427 246 480 262 570 262"/><circle class="head" cx="438" cy="222" r="5"/>
  <path class="grid" d="M296 304H588M296 318H560M296 332H578"/>
  <text class="t2" x="296" y="372">Previous</text><text class="t2" x="594" y="372" text-anchor="end">Next</text>
  <text class="t2" x="626" y="76">On this page</text><path class="grid" d="M626 94H712M626 110H700M626 126H720M626 142H690"/>
  <text class="t2" x="122" y="28" text-anchor="end">Six sections,</text><text class="t2" x="122" y="44" text-anchor="end">plus the labs</text>
  <text class="t2" x="122" y="146" text-anchor="end">Topics here,</text><text class="t2" x="122" y="162" text-anchor="end">and the pages</text><text class="t2" x="122" y="178" text-anchor="end">of this one</text>
  <text class="t2" x="758" y="28">Every page,</text><text class="t2" x="758" y="44">from any page</text>
  <text class="t2" x="758" y="96">Sections of</text><text class="t2" x="758" y="112">this page</text>
  <text class="t2" x="758" y="216">Labs: drag,</text><text class="t2" x="758" y="232">click, change</text><text class="t2" x="758" y="248">a parameter</text>
  <text class="t2" x="758" y="372">Reading order</text>
  <path class="edge" marker-end="url(#gs-ar)" d="M754 222H600"/><path class="edge" marker-end="url(#gs-ar)" d="M754 368H602"/><path class="edge" marker-end="url(#gs-ar)" d="M754 104H718"/>
</svg>
<figcaption>The parts of a page. The sidebar lists the current section only; the bar across the top moves between sections. On a phone both are behind the menu button.</figcaption>
</figure>

| Section | What is in it |
|---|---|
{% for s in site.data.nav -%}
| [{{ s.title }}]({{ s.url | relative_url }}) | {{ s.blurb }} |
{% endfor %}

Outside the sections there is a [Quick Reference](docs/reference/) for commands, constants and formulas, and a list of [all pages](docs/).

## Where to start

| If you are | Start with | Then |
|---|---|---|
| New to software tools | [Git Crash Course](docs/technology/git-crash-course.html) | [Docker Fundamentals](docs/technology/docker/fundamentals.html), [Database Crash Course](docs/technology/database-crash-course.html) |
| Running services | [Linux](docs/linux/) | [Kubernetes](docs/technology/kubernetes/), [Observability](docs/observability/) |
| Designing systems | [Databases](docs/technology/database-design/) | [Distributed Systems](docs/distributed-systems/), [API Design](docs/api-design/) |
| Curious about AI | [AI Fundamentals (No Math)](docs/technology/ai-fundamentals-simple.html) | [Language Models Explained](docs/technology/ai-lecture-2023.html), [LLMs & Agents](docs/llm/) |
| Generating images | [Diffusion Fundamentals](docs/ai-ml/stable-diffusion-fundamentals.html) | [ComfyUI](docs/ai-ml/comfyui-guide.html) |
| Making a game | [Game Development](docs/gamedev/) | [3D Rendering](docs/graphics/3d-rendering.html), [Multiplayer Networking](docs/gamedev/multiplayer-networking.html) |
| Learning physics | [Physics](docs/physics/) | [Newtonian Mechanics](docs/physics/classical-mechanics/newtonian.html), [Maxwell's Equations](docs/physics/electromagnetism/maxwell-and-waves.html) |
| Here for the mathematics | [Mathematical Foundations](docs/math/) | [Automata & Formal Languages](docs/advanced/automata-and-formal-languages/), [Computational Complexity](docs/advanced/complexity-theory/) |

## Reading the pages

Overviews assume little. Later pages in a topic assume the earlier ones, and pages marked graduate or research state their prerequisites at the top. Anything that ages, such as a version, a price or a record, carries the date it was checked; treat an old date as a prompt to verify.

The pages are written largely by AI agents and maintained by one person, so errors are possible even where the tone is confident. Please report them, or send a correction, on [GitHub](https://github.com/AndrewAltimit/Documentation). Every longer page has an "Edit this page" link under its title.
