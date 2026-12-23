# Andrew's Notebook

Source for a technical reference site covering software infrastructure, AI, physics and theory, with interactive figures.

**Live site:** https://andrewaltimit.github.io/Documentation/

## Layout

```
_config.yml, Gemfile        Jekyll configuration (copied into github-pages/ at build time)
CONTRIBUTING.md             How to write pages, figures and labs
scripts/lint_math.rb        Display-math linter, run in CI
github-pages/
  docs/                     Pages, in Markdown
  _data/nav.yml             Site structure: sections, topics and reading order
  _plugins/notebook.rb      Navigation context, nav validation, lab gallery, search index
  _layouts/, _includes/     Templates
  assets/css/site.css       The stylesheet; all colours are tokens at the top
  assets/js/site.js         Theme, contents list, diagrams, math, search
  assets/js/lab-kit.js      Toolkit for interactive figures
  assets/js/labs/           One module per interactive figure
  code-examples/            Longer listings referenced by pages
```

There is no remote theme and no JavaScript build step.

## Build

Docker is the only requirement. The commands work on amd64 and arm64.

```bash
cp _config.yml Gemfile Gemfile.lock github-pages/
docker run --rm -it -v "$PWD/github-pages:/srv/jekyll" -w /srv/jekyll -p 4000:4000 ruby:3.2-slim bash -c '
  apt-get update -qq && apt-get install -y -qq build-essential git libcurl4 >/dev/null
  bundle install && bundle exec jekyll serve --host 0.0.0.0'
```

Then open http://localhost:4000/Documentation/.

## Continuous integration

- **Pull requests** (`pr-validation.yml`): lint display math, build, and check every internal link and anchor. The build itself fails if `nav.yml` and the pages disagree, or if a page embeds a lab that does not exist.
- **Pushes to `main`** (`jekyll.yml`): build and deploy to the `gh-pages` branch.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before editing pages. `CLAUDE.md` holds the instructions for AI agents working in the repository. Licensed under [LICENSE](LICENSE).
