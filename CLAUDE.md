# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

This is **Andrew's Notebook**, a technical reference site on GitHub Pages. It is a **single-maintainer project** by @AndrewAltimit, written largely by AI agents.

- **Site**: https://andrewaltimit.github.io/Documentation/
- **Content**: platform and cloud, systems and engineering, AI, games and graphics, physics, mathematics and theory
- **Stack**: Jekyll with its own layouts, stylesheet and plugin. No remote theme, no JavaScript build step
- **CI/CD**: self-hosted GitHub Actions runners

**Read `CONTRIBUTING.md` before writing or editing pages, figures or labs.** It defines the front matter, the SVG figure classes, the lab API and the writing rules.

## Site Structure

```
_config.yml, Gemfile        Jekyll config (copied into github-pages/ at build time)
CONTRIBUTING.md             Authoring guide
scripts/lint_math.rb        Display-math linter
github-pages/
  docs/                     Pages (Markdown)
  _data/nav.yml             Single source of truth for structure and reading order
  _plugins/notebook.rb      Nav context and validation, lab gallery data, search index
  _layouts/, _includes/     Templates (docs.html, home.html; lab.html, section-map.html, ...)
  assets/css/site.css       The only stylesheet; colours are tokens for light and dark
  assets/js/site.js         Theme, contents list, mermaid, MathJax, copy buttons, search entry
  assets/js/lab-kit.js      Toolkit for interactive figures
  assets/js/labs/<id>.js    One module per interactive figure
```

What the layout generates, so pages must not: the `h1`, lead paragraph, breadcrumbs, "On this page", previous/next links. `docs/index.md`, `docs/labs.html`, the home page cards and the sidebar are all generated from `nav.yml` and from the lab includes; adding a page means adding the file and one line in `nav.yml`. The build **fails** when a nav entry has no page, a page has no nav entry (or `nav_exclude: true`), or a page embeds a missing lab.

## Commands

### Building the Site

Both workflows build inside the **multi-arch `ruby:3.2-slim`** image, NOT the
`jekyll/jekyll` image — the latter is amd64-only and segfaults under QEMU on arm64
hosts/runners. `bundle install` compiles native gems for the host architecture
inside the container, so the same commands work on amd64 and arm64. (There is no
Dockerfile or docker-compose in this repo; the workflows invoke `docker run` inline.)

```bash
# Assemble build inputs into github-pages/ exactly as both workflows do
cp _config.yml Gemfile Gemfile.lock github-pages/

# Build with the same multi-arch ruby image CI uses
docker run --rm \
  -v "$PWD/github-pages:/srv/jekyll" \
  -w /srv/jekyll \
  ruby:3.2-slim \
  /bin/bash -c '
    set -e
    apt-get update -qq && apt-get install -y -qq build-essential git libcurl4 >/dev/null
    gem install bundler -q
    bundle install
    bundle exec jekyll build
  '

# Serve locally for testing (http://localhost:4000/Documentation/)
docker run --rm \
  -v "$PWD/github-pages:/srv/jekyll" \
  -w /srv/jekyll \
  -p 4000:4000 \
  ruby:3.2-slim \
  /bin/bash -c '
    set -e
    apt-get update -qq && apt-get install -y -qq build-essential git >/dev/null
    gem install bundler -q
    bundle install
    bundle exec jekyll serve --host 0.0.0.0
  '
```

Note: on a shared/self-hosted runner the container runs as root and leaves
root-owned `_site/` and `.jekyll-cache/` behind; the workflows add a `chown` trap
to hand ownership back so the next checkout can clean up. For one-off local builds
that is usually unnecessary.

### Link Checking

Links are validated with **html-proofer** against the built `_site` (not the raw
`.md` sources), so it understands Jekyll's `.md`→`.html` permalinks. `pr-validation.yml`
runs it in the same `ruby:3.2-slim` container right after the build — append the
html-proofer line to the build command above (it needs `libcurl4`, already installed):

```bash
    bundle exec jekyll build
    bundle exec htmlproofer ./_site \
      --checks Links --disable-external --no-enforce-https \
      --swap-urls "^/Documentation/:/"
```

`--swap-urls` strips the `/Documentation` baseurl so root-relative links resolve;
`--checks Links` scopes it to link/anchor integrity (not image alt-text or
HTTPS-enforcement). Note: the site's `advanced/` pages use directory-style
permalinks (`/docs/advanced/foo/`), so links to them must be `../foo/`, and links
out of them need an extra `../`.

### Math Rendering Lint

Display equations are math-heavy and easy to regress (a unicode `iℏ ∂ψ/∂t` or an
ASCII-art `|0 1|` matrix renders wrong under MathJax but breaks neither the build
nor html-proofer). `scripts/lint_math.rb` guards against this — it flags non-ASCII
characters and pipe-matrices inside `$$ ... $$` (text-mode `\text{…}` accents are
allowed). It's stdlib-only and runs as a step in `pr-validation.yml`:

```bash
ruby scripts/lint_math.rb   # exits non-zero if any display-math problem is found
```

### Browser checks

The build cannot see runtime failures. After touching labs, diagrams or math, open the
affected pages in a browser in light and dark and at phone width, and check the console:
a mermaid syntax error, an invalid TeX command or a lab exception appears only there.

## GitHub Actions Integration

Two workflows, both on self-hosted runners:

- **`pr-validation.yml`** — on PRs: lints display-math rendering
  (`scripts/lint_math.rb`), builds the site, and runs html-proofer link
  validation against the rendered `_site`. No AI/agent code review runs in this
  pipeline.
- **`jekyll.yml`** — on push to `main`/`update-docs`: builds the site and deploys
  the output to the `gh-pages` branch.

## Development Reminders

- **Content Focus**: This is a documentation site - focus on clear, accurate technical writing
- **Wiki Style**: Professional reference documentation, not tutorials
- **Visual Elements**: Prefer a computed SVG figure or a lab over another paragraph (see `CONTRIBUTING.md`)
- **Link Integrity**: Always verify internal links when moving/renaming pages
- After editing content, build the site locally (above) to catch Liquid/front-matter errors
- NEVER commit changes unless the user explicitly asks you to

## GitHub Etiquette

**IMPORTANT**: When working with GitHub issues, PRs, and comments:

- **NEVER use @ mentions** unless referring to actual repository maintainers
- Only @ mention the repository owner (@AndrewAltimit)

### PR Comments and Reactions

**Use Custom Reaction Images**: When commenting on PRs and issues, use our custom reaction images.

- **Available reactions**: https://raw.githubusercontent.com/AndrewAltimit/Media/refs/heads/main/reaction/config.yaml
- **Format**: `![Reaction](https://raw.githubusercontent.com/AndrewAltimit/Media/refs/heads/main/reaction/[filename])`

**CRITICAL: Proper Method for GitHub Comments with Reaction Images**

When posting PR/issue comments with reaction images:

1. **Use the Write tool** to create a temporary markdown file (e.g., `/tmp/comment.md`)
2. Use `gh pr comment --body-file /tmp/filename.md` to post the comment

**DO NOT USE** direct `--body` flag, heredocs, or echo commands - they will escape the `!` in `![Reaction]`.
