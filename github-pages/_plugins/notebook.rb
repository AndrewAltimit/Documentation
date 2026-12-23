# frozen_string_literal: true
#
# Build-time support for the notebook:
#   * resolves every page against _data/nav.yml (section, topic, previous/next)
#   * fails the build when the nav and the pages disagree
#   * collects every {% include lab.html %} into site.data["labs"] for the gallery
#   * shields inline $math$ from the Markdown parser
#   * writes /search-index.json from the *rendered* headings, so anchors are exact

require "cgi"
require "json"

module Notebook
  STOP = %w[the and for that with this from are was were not but its can has have had which when where what who how
            into than then them they their there these those each other such only also more most over under between
            both same will would should could may might must one two use used using uses does done being been because
            while about after before any all some per via very just like your you our out see page pages example
            true false null none return value name type data here let make makes given gives called].to_h { |w| [w, true] }.freeze

  class Generator < Jekyll::Generator
    safe true
    priority :low

    def generate(site)
      nav = site.data["nav"] or return
      pages = site.pages.to_h { |p| [p.url, p] }
      missing = []
      listed = {}

      nav.each do |section|
        flat = section["groups"].flat_map { |g| g["topics"] }.flat_map do |t|
          [[t, t, nil]] + (t["pages"] || []).map { |p| [p, t, p] }
        end
        flat.each_with_index do |(entry, topic, page_entry), i|
          page = pages[entry["url"]]
          missing << entry["url"] unless page
          next if page.nil? || listed[entry["url"]]

          listed[entry["url"]] = true
          page.data.merge!(
            "nav_section" => section, "nav_topic" => topic, "nav_page" => page_entry,
            "nav_prev" => i.positive? ? flat[i - 1][0] : nil, "nav_next" => flat[i + 1]&.first
          )
        end
        hub = pages[section["url"]]
        missing << section["url"] unless hub
        hub.data["nav_section"] ||= section if hub
      end

      orphans = pages.values.select { |p| p.url.start_with?("/docs/") && p.data["layout"] == "docs" }
                     .reject { |p| p.data["nav_section"] || p.data["nav_exclude"] }.map(&:url)
      report("nav.yml lists pages that do not exist", missing)
      report("pages missing from nav.yml (add them, or set nav_exclude: true)", orphans)

      site.data["labs"] = collect_labs(site)
      site.pages << Jekyll::PageWithoutAFile.new(site, site.source, "", "search-index.json").tap do |p|
        p.content = "[]"
        p.data["layout"] = nil
      end
    end

    private

    def report(message, urls)
      return if urls.empty?
      raise Jekyll::Errors::FatalException, "#{message}: #{urls.join(', ')}" unless ENV["NAV_LENIENT"]

      Jekyll.logger.warn "Notebook:", "#{message}: #{urls.join(', ')}"
    end

    def collect_labs(site)
      site.pages.flat_map do |page|
        next [] unless page.data["nav_section"] && page.content

        page.content.scan(/\{%\s*include lab\.html\s+(.*?)%\}/m).map do |(args)|
          attrs = args.scan(/(\w+)="([^"]*)"/).to_h
          file = File.join(site.source, "assets/js/labs/#{attrs['id']}.js")
          raise Jekyll::Errors::FatalException, "#{page.path}: no lab module #{attrs['id']}.js" unless File.exist?(file)

          attrs.merge("url" => "#{page.url}#lab-#{attrs['id']}", "page" => page.data["title"],
                      "section" => page.data["nav_section"]["id"])
        end
      end
    end
  end

  # kramdown treats the inside of $...$ as Markdown: it pairs underscores into
  # emphasis and eats the backslash of \{ and \\. Swap each inline span for an
  # opaque token before conversion and restore it afterwards as \( ... \).
  # Code, SVG, display math and headings (whose ids derive from their text) are left alone.
  INLINE_MATH = %r{
      (?<skip> ^[ \t]*(?<fence>```+|~~~+).*?^[ \t]*\k<fence>[`~]*[ \t]*$
             | <(?<tag>svg|pre|script|style|code)\b.*?</\k<tag>> | <!--.*?-->
             | (?<tick>`+)(?!`).*?(?<!`)\k<tick>(?!`)
             | \$\$.*?\$\$ | ^\#{1,6}[ ][^\n]*$ | \\\$ )
    | (?<![\w$])\$(?![\s$])(?<tex>(?:[^$\n]|\n(?![ \t]*\n))+?)(?<![\s\\])\$(?![\d$])
    | (?<=[A-Za-z0-9)\]])\$(?<tex>[_^\\a-zA-Z][^\s$]*)(?<!\\)\$(?![\w$])  # N$_2$, D$p$-brane
  }mx.freeze

  def self.shield_math(text)
    store = []
    out = text.gsub(INLINE_MATH) do
      m = Regexp.last_match
      next m[0] if m[:skip]

      store << m[:tex].gsub("&lt;", "<").gsub("&gt;", ">").gsub("&amp;", "&")
      "xMJ#{store.size - 1}Xx"
    end
    [out, store]
  end

  def self.plain(html)
    CGI.unescapeHTML(html.gsub(/<[^>]+>/, "")).gsub(/\s+/, " ").strip
  end

  # The most characteristic words of each page (tf-idf), for matching body text
  # without shipping the full text of the site.
  def self.keywords(texts)
    counts = texts.transform_values do |t|
      t.downcase.scan(/[a-z][a-z0-9+#-]{2,24}/).reject { |w| STOP[w] }.tally
    end
    df = Hash.new(0)
    counts.each_value { |c| c.each_key { |w| df[w] += 1 } }
    n = counts.size.to_f
    counts.transform_values do |c|
      c.max_by(45) { |w, k| (1 + Math.log(k)) * Math.log(n / df[w]) }.map(&:first)
    end
  end
end

Jekyll::Hooks.register :pages, :pre_render do |page|
  next unless page.name.end_with?(".md") && page.content.include?("$")

  page.content, page.data["_math"] = Notebook.shield_math(page.content)
end

Jekyll::Hooks.register :pages, :post_convert do |page|
  store = page.data["_math"] or next
  # Headings were not shielded; give their math the same delimiters.
  html = page.content.gsub(%r{<h([1-6])\b.*?</h\1>}m) { |h| h.gsub(/(?<![\\\w])\$([^$<>\n]+)\$/) { "\\(#{Regexp.last_match(1)}\\)" } }
  page.content = html.gsub(/xMJ(\d+)Xx/) { "\\(#{CGI.escapeHTML(store[Regexp.last_match(1).to_i])}\\)" }
end

Jekyll::Hooks.register :site, :post_render do |site|
  index = site.pages.find { |p| p.name == "search-index.json" }
  docs = site.pages.select { |p| p.data["layout"] == "docs" && p.data["title"] && p.data["search"] != false }
  if index
    bodies = docs.to_h do |p|
      [p.url, p.output[%r{<div class="prose">(.*)</article>}m, 1].to_s.gsub(%r{<(svg|pre|script|style)\b.*?</\1>}m, " ")]
    end
    words = Notebook.keywords(bodies.transform_values { |b| Notebook.plain(b) })
    index.output = JSON.generate(docs.map do |p|
      heads = bodies[p.url].scan(%r{<h[23] id="([^"]+)"[^>]*>(.*?)</h[23]>}m).map { |id, h| [id, Notebook.plain(h)] }
      { u: p.url, t: p.data["title"], d: p.data["description"].to_s, s: p.data.dig("nav_section", "short") || "Site",
        c: p.data.dig("nav_section", "id") || "", h: heads, k: words[p.url].join(" ") }
    end)
  end
end
