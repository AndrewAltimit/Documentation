---
layout: docs
title: "Git: Command Reference"
description: "Git commands by task, from configuration and staging to rebasing, recovery, signing and very large repositories."
permalink: /docs/technology/git-reference.html
---

Commands are grouped by what you are trying to do. Syntax is current for Git 2.98 (December 2026), and anything newer than about 2020 is marked with the version that introduced it. To learn Git from the start, read the [Git Crash Course](git-crash-course.html). For what happens inside, see [Git](git/).

> **Two habits prevent almost all lost work.** Commit before you do anything drastic, because `git reflog` remembers every commit `HEAD` has been on and `git reset --hard HEAD@{n}` takes you back. When you must overwrite a remote branch, use `git push --force-with-lease`, never `--force`.
{: .key }

## Naming commits and ranges

Wherever this page says `<commit>`, any of these will do: a hash or unique prefix, a branch or tag, `HEAD` (or `@`), or an expression relative to one.

<figure class="fig">
<svg viewBox="0 0 720 196" role="img" aria-label="Commit graph with a merge at HEAD, each ancestor labelled with its relative name.">
<path class="edge" d="M70 60L210 60"/>
<path class="edge" d="M210 60L350 60"/>
<path class="edge" d="M350 60L630 60"/>
<path class="edge" d="M210 60C280.0 60 280.0 150 350 150"/>
<path class="edge" d="M350 150L490 150"/>
<path class="edge" d="M490 150C560.0 150 560.0 60 630 60"/>
<circle class="f1" cx="70" cy="60" r="12"/>
<circle class="f1" cx="210" cy="60" r="12"/>
<circle class="f1" cx="350" cy="60" r="12"/>
<circle class="fa" cx="630" cy="60" r="12"/>
<circle class="f2" cx="350" cy="150" r="12"/>
<circle class="f2" cx="490" cy="150" r="12"/>
<text x="70" y="40" class="tm" text-anchor="middle">HEAD~3</text>
<text x="210" y="24" class="tm" text-anchor="middle">HEAD~2</text>
<text x="210" y="40" class="tm" text-anchor="middle">HEAD^^</text>
<text x="350" y="24" class="tm" text-anchor="middle">HEAD~1</text>
<text x="350" y="40" class="tm" text-anchor="middle">HEAD^1</text>
<text x="630" y="40" class="tm" text-anchor="middle">HEAD</text>
<text x="350" y="182" class="tm" text-anchor="middle">HEAD^2~1</text>
<text x="490" y="182" class="tm" text-anchor="middle">HEAD^2</text>
<text x="420" y="82" class="t2" text-anchor="middle">first parent</text>
<text x="608" y="132" class="t2">second parent</text>
</svg>
<figcaption><code>~n</code> walks back <em>n</em> generations, always through first parents. <code>^n</code> picks the <em>n</em>-th parent of one merge. In a history without merges, <code>^</code> and <code>~</code> are the same thing.</figcaption>
</figure>

| Expression | Means |
|------------|-------|
| `HEAD~2`, `main^` | Ancestors, as in the figure |
| `main@{1}`, `main@{yesterday}` | Where your local `main` was one move ago, or yesterday (from the reflog) |
| `@{u}` | The upstream of the current branch, for example `origin/main` |
| `@{push}` | Where `git push` would send it. Short form `@{p}` since 2.98 |
| `:/timeout` | The youngest commit whose message matches |
| `main:src/app.py` | A file as it was in that commit |

Two dots and three dots select ranges, and `log` and `diff` read them differently:

<figure class="fig fig--wide">
<svg viewBox="0 0 730 320" role="img" aria-label="Four panels highlighting which commits two-dot and three-dot notation select for git log and git diff.">
<rect class="box" x="5" y="5" width="350" height="150" rx="8"/>
<text x="17" y="27" class="tm">git log main..feature</text>
<path class="edge" d="M65 80L120 80"/>
<path class="edge" d="M120 80C147.5 80 147.5 57 175 57"/>
<path class="edge" d="M175 57L230 57"/>
<path class="edge" d="M120 80C147.5 80 147.5 103 175 103"/>
<path class="edge" d="M175 103L230 103"/>
<circle class="box" cx="65" cy="80" r="13"/>
<text x="65" y="85" class="t2" text-anchor="middle">A</text>
<circle class="box" cx="120" cy="80" r="13"/>
<text x="120" y="85" class="t2" text-anchor="middle">B</text>
<circle class="box" cx="175" cy="57" r="13"/>
<text x="175" y="62" class="t2" text-anchor="middle">C</text>
<circle class="box" cx="230" cy="57" r="13"/>
<text x="230" y="62" class="t2" text-anchor="middle">D</text>
<circle class="fa" cx="175" cy="103" r="13"/>
<text x="175" y="108" class="inv th" text-anchor="middle">E</text>
<circle class="fa" cx="230" cy="103" r="13"/>
<text x="230" y="108" class="inv th" text-anchor="middle">F</text>
<text x="251" y="62" class="t2">main</text>
<text x="251" y="108" class="t2">feature</text>
<text x="17" y="143" class="t2">commits on feature that main lacks</text>
<rect class="box" x="375" y="5" width="350" height="150" rx="8"/>
<text x="387" y="27" class="tm">git log main...feature</text>
<path class="edge" d="M435 80L490 80"/>
<path class="edge" d="M490 80C517.5 80 517.5 57 545 57"/>
<path class="edge" d="M545 57L600 57"/>
<path class="edge" d="M490 80C517.5 80 517.5 103 545 103"/>
<path class="edge" d="M545 103L600 103"/>
<circle class="box" cx="435" cy="80" r="13"/>
<text x="435" y="85" class="t2" text-anchor="middle">A</text>
<circle class="box" cx="490" cy="80" r="13"/>
<text x="490" y="85" class="t2" text-anchor="middle">B</text>
<circle class="fa" cx="545" cy="57" r="13"/>
<text x="545" y="62" class="inv th" text-anchor="middle">C</text>
<circle class="fa" cx="600" cy="57" r="13"/>
<text x="600" y="62" class="inv th" text-anchor="middle">D</text>
<circle class="fa" cx="545" cy="103" r="13"/>
<text x="545" y="108" class="inv th" text-anchor="middle">E</text>
<circle class="fa" cx="600" cy="103" r="13"/>
<text x="600" y="108" class="inv th" text-anchor="middle">F</text>
<text x="621" y="62" class="t2">main</text>
<text x="621" y="108" class="t2">feature</text>
<text x="387" y="143" class="t2">commits on either side, but not both</text>
<rect class="box" x="5" y="165" width="350" height="150" rx="8"/>
<text x="17" y="187" class="tm">git diff main..feature</text>
<path class="edge" d="M65 240L120 240"/>
<path class="edge" d="M120 240C147.5 240 147.5 217 175 217"/>
<path class="edge" d="M175 217L230 217"/>
<path class="edge" d="M120 240C147.5 240 147.5 263 175 263"/>
<path class="edge" d="M175 263L230 263"/>
<circle class="box" cx="65" cy="240" r="13"/>
<text x="65" y="245" class="t2" text-anchor="middle">A</text>
<circle class="box" cx="120" cy="240" r="13"/>
<text x="120" y="245" class="t2" text-anchor="middle">B</text>
<circle class="box" cx="175" cy="217" r="13"/>
<text x="175" y="222" class="t2" text-anchor="middle">C</text>
<circle class="fa" cx="230" cy="217" r="13"/>
<text x="230" y="222" class="inv th" text-anchor="middle">D</text>
<circle class="box" cx="175" cy="263" r="13"/>
<text x="175" y="268" class="t2" text-anchor="middle">E</text>
<circle class="fa" cx="230" cy="263" r="13"/>
<text x="230" y="268" class="inv th" text-anchor="middle">F</text>
<text x="251" y="222" class="t2">main</text>
<text x="251" y="268" class="t2">feature</text>
<text x="17" y="303" class="t2">compares snapshot D with snapshot F</text>
<rect class="box" x="375" y="165" width="350" height="150" rx="8"/>
<text x="387" y="187" class="tm">git diff main...feature</text>
<path class="edge" d="M435 240L490 240"/>
<path class="edge" d="M490 240C517.5 240 517.5 217 545 217"/>
<path class="edge" d="M545 217L600 217"/>
<path class="edge" d="M490 240C517.5 240 517.5 263 545 263"/>
<path class="edge" d="M545 263L600 263"/>
<circle class="box" cx="435" cy="240" r="13"/>
<text x="435" y="245" class="t2" text-anchor="middle">A</text>
<circle class="fa" cx="490" cy="240" r="13"/>
<text x="490" y="245" class="inv th" text-anchor="middle">B</text>
<circle class="box" cx="545" cy="217" r="13"/>
<text x="545" y="222" class="t2" text-anchor="middle">C</text>
<circle class="box" cx="600" cy="217" r="13"/>
<text x="600" y="222" class="t2" text-anchor="middle">D</text>
<circle class="box" cx="545" cy="263" r="13"/>
<text x="545" y="268" class="t2" text-anchor="middle">E</text>
<circle class="fa" cx="600" cy="263" r="13"/>
<text x="600" y="268" class="inv th" text-anchor="middle">F</text>
<text x="621" y="222" class="t2">main</text>
<text x="621" y="268" class="t2">feature</text>
<text x="387" y="303" class="t2">compares merge base B with F</text>
</svg>
<figcaption>The same dots mean different things. <code>log</code> selects a <em>set</em> of commits; <code>diff</code> compares <em>two</em> snapshots. <code>git diff main...feature</code> is what a pull request shows. The two-dot diff also includes the reverse of everything new on <code>main</code>.</figcaption>
</figure>

## Configuration

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config list --show-origin          # all settings and where each comes from (2.46+; older: --list)
git config get user.email              # read one value (2.46+; older: git config user.email)
git config --global --edit             # open ~/.gitconfig in the editor
git config --global alias.lg "log --oneline --graph --decorate --all"
```

Settings are read from `/etc/gitconfig` (`--system`), `~/.gitconfig` or `~/.config/git/config` (`--global`), and `.git/config` (`--local`, the default when writing); later scopes override earlier ones. `includeIf` lets you switch identity per directory, for example a work email for everything under `~/work/`:

```ini
# ~/.gitconfig
[includeIf "gitdir:~/work/"]
    path = ~/.gitconfig-work
```

`includeIf` also accepts `hasconfig:remote.*.url:<pattern>` (2.36+), which selects by remote address instead of location.

Widely recommended settings:

| Setting | Effect |
|---------|--------|
| `init.defaultBranch main` | Name of the first branch in new repositories |
| `pull.rebase true` (or `pull.ff only`) | How `git pull` reconciles diverged branches |
| `rebase.autoStash true` | Stash and restore uncommitted changes around a rebase |
| `rebase.updateRefs true` | Move dependent branches along when rebasing a stack (2.38+) |
| `merge.conflictStyle zdiff3` | Show the common ancestor in conflict markers (2.35+) |
| `rerere.enabled true` | Record conflict resolutions and replay them automatically |
| `push.autoSetupRemote true` | First `git push` of a new branch sets its upstream (2.37+) |
| `fetch.prune true` | Delete remote-tracking branches that were deleted on the remote |
| `diff.algorithm histogram` | Usually produces more readable diffs than the default Myers |
| `help.autocorrect prompt` | Offer to run the intended command after a typo |

## Creating and cloning repositories

```bash
git init                                   # new repository in the current directory
git init --object-format=sha256 <dir>      # SHA-256 object IDs (cannot exchange objects with SHA-1 remotes)
git clone <url>                            # full clone into ./<repo-name>
git clone <url> <dir>                      # into a chosen directory
git clone --branch <branch> <url>          # check out a specific branch or tag
git clone --recurse-submodules <url>       # include submodules
```

For large repositories, clone less (see also [Large repositories](#large-repositories)):

<figure class="fig">
<svg viewBox="0 0 710 252" role="img" aria-label="Bar chart of pack size for four kinds of clone of the Git source repository.">
<path class="grid" d="M190.0 14V206"/>
<text x="190" y="224" class="t2" text-anchor="middle">0</text>
<path class="grid" d="M252.9 14V206"/>
<text x="252.857" y="224" class="t2" text-anchor="middle">50</text>
<path class="grid" d="M315.7 14V206"/>
<text x="315.714" y="224" class="t2" text-anchor="middle">100</text>
<path class="grid" d="M378.6 14V206"/>
<text x="378.571" y="224" class="t2" text-anchor="middle">150</text>
<path class="grid" d="M441.4 14V206"/>
<text x="441.429" y="224" class="t2" text-anchor="middle">200</text>
<path class="grid" d="M504.3 14V206"/>
<text x="504.286" y="224" class="t2" text-anchor="middle">250</text>
<path class="grid" d="M567.1 14V206"/>
<text x="567.143" y="224" class="t2" text-anchor="middle">300</text>
<path class="grid" d="M630.0 14V206"/>
<text x="630" y="224" class="t2" text-anchor="middle">350</text>
<text x="10" y="35" class="th">Full</text>
<text x="10" y="52" class="tm">git clone</text>
<rect class="f1" x="190" y="23" width="414.3" height="28" rx="2"/>
<text x="612.323" y="42" class="th">330 MiB</text>
<text x="10" y="82" class="th">Blobless</text>
<text x="10" y="99" class="tm">--filter=blob:none</text>
<rect class="f1" x="190" y="70" width="164.8" height="28" rx="2"/>
<text x="362.801" y="89" class="th">131 MiB</text>
<text x="10" y="129" class="th">Treeless</text>
<text x="10" y="146" class="tm">--filter=tree:0</text>
<rect class="f1" x="190" y="117" width="63.2" height="28" rx="2"/>
<text x="261.249" y="136" class="th">50 MiB</text>
<text x="10" y="176" class="th">Shallow</text>
<text x="10" y="193" class="tm">--depth 1</text>
<rect class="f1" x="190" y="164" width="16.7" height="28" rx="2"/>
<text x="214.663" y="183" class="th">13 MiB</text>
<text x="410" y="244" class="t2" text-anchor="middle">Pack size on disk after clone and checkout (MiB)</text>
</svg>
<figcaption>Measured on the Git project’s own repository (86,801 commits, December 2026). Working files, about 60 MiB more, are the same in every case. A blobless clone keeps all commits and trees, so <code>git log</code> and <code>git merge-base</code> stay local; <code>git blame</code> and <code>git log -p</code> download old file contents when they need them.</figcaption>
</figure>

| Clone type | Leaves out | Use it for |
|------------|------------|------------|
| Full | Nothing | Working offline; small and medium repositories |
| Blobless | Old file contents, fetched on demand | Development in a large repository |
| Treeless | Old trees and file contents, fetched on demand | CI builds that need commit history but not file history |
| Shallow | All earlier commits | A build that is thrown away afterwards. `git describe`, `blame` and merge bases do not work properly |

## Staging and committing

```bash
git status                     # working tree and index status
git status -s                  # short format
git add <path>                 # stage a file or directory
git add -A                     # stage everything, including deletions, in the whole tree
git add -p                     # choose hunks interactively
git add -u                     # stage modifications and deletions of tracked files only
git add --resolved             # stage only conflicted files with no markers left (2.56+)
git rm <file>                  # delete and stage the deletion
git rm --cached <file>         # stop tracking but keep the file on disk
git mv <old> <new>             # rename and stage

git commit -m "Message"        # commit the index
git commit                     # write the message in the editor
git commit -am "Message"       # stage all tracked modifications, then commit (skips untracked files)
git commit --amend             # replace the last commit with index + new message
git commit --amend --no-edit   # add staged changes to the last commit, keep its message
git commit --fixup=<commit>    # record a fix to be squashed into <commit> by rebase --autosquash
git commit -S -m "Message"     # sign the commit
```

## Inspecting changes and history

### Diffs

```bash
git diff                       # working tree vs index (unstaged changes)
git diff --staged              # index vs HEAD (what will be committed)
git diff HEAD                  # working tree vs HEAD (everything uncommitted)
git diff main...feature        # changes on feature since it diverged from main
git diff --stat                # per-file summary
git diff --name-status         # file names with A/M/D status
git diff --word-diff           # word-level changes (prose, long lines)
git diff --check               # whitespace errors and leftover conflict markers
git range-diff main old-feature new-feature   # compare two versions of a rebased branch
```

### Log

```bash
git log --oneline --graph --decorate --all
git log -p <path>                         # patches touching a path
git log --follow -p <file>                # continue across renames
git log --stat -5                         # last five commits with file statistics
git log --author="Ada" --since="2 weeks ago"
git log --grep="timeout" -i               # search commit messages
git log -S "parse_config"                 # commits that add or remove this string ("pickaxe")
git log -G "retr(y|ies)"                  # commits whose diff matches a regex
git log -L :parse_config:src/config.py    # history of one function
git log main..feature                     # commits on feature not yet on main
git log --format="%h %an %ar %s"          # custom format
```

### Commits, files and authorship

```bash
git show <commit>                  # message and diff
git show <commit>:<path>           # file contents at that commit
git blame <file>                   # last commit to touch each line
git blame -w -C <file>             # ignore whitespace; detect lines moved from other files
git shortlog -sn                   # commit counts per author
git describe --tags                # nearest tag, e.g. v2.3.0-14-g1a2b3c4
git grep -n "TODO"                 # search tracked files (fast, respects .gitignore)
git last-modified                  # last commit to touch each path (2.52+, experimental)
git repo structure                 # counts and sizes of refs and objects (2.52+, experimental)
```

To keep bulk reformatting commits out of `git blame`, list their full hashes in a `.git-blame-ignore-revs` file at the top of the repository. Git 2.98 and GitHub's blame view use that file automatically. For older versions, set `git config blame.ignoreRevsFile .git-blame-ignore-revs`.

## Branches

```bash
git branch                         # local branches (* marks the current one)
git branch -a                      # include remote-tracking branches
git branch -vv                     # with upstream and ahead/behind counts
git branch --merged main           # branches already merged into main
git branch <name> [<start>]        # create without switching
git branch -m <old> <new>          # rename
git branch -d <name>               # delete if merged
git branch -D <name>               # delete regardless
git branch --delete-merged origin/main   # delete branches that track origin/main and are merged into it (2.56+)

git switch <branch>                # change branch
git switch -c <branch> [<start>]   # create and switch
git switch -                       # previous branch
git switch --detach <commit>       # inspect an arbitrary commit
git checkout <branch>              # pre-2.23 equivalent of switch
git checkout -b <branch>           # pre-2.23 equivalent of switch -c
```

## Merging and rebasing

### Merge

```bash
git merge <branch>                 # merge into the current branch
git merge --no-ff <branch>         # always create a merge commit
git merge --ff-only <branch>       # succeed only if no merge commit is needed
git merge --squash <branch>        # stage the branch's combined changes; you then commit
git merge --continue               # conclude after resolving conflicts
git merge --abort                  # abandon a conflicted merge
git mergetool                      # open the configured merge tool on conflicts
```

The [interactive commit graph](git-crash-course.html#practise-on-a-live-graph) shows what each of these does to the history, and [Merge vs. Rebase](branching.html#integrating-merge-vs-rebase) covers how to choose.

| Style | Resulting history | Suits |
|-------|-------------------|-------|
| Fast-forward | No merge commit; the branch pointer simply advances | Linear history when the target has not moved |
| `--no-ff` | A merge commit joins the two lines | Recording that a feature was a unit of work |
| `--squash` | One new ordinary commit; the branch's individual commits are not kept | One tidy commit per feature on `main` |
| Rebase then fast-forward | Branch commits replayed onto the target, then advanced | Linear history that keeps individual commits |

### Rebase

```bash
git rebase <upstream>              # replay current branch's commits onto <upstream>
git rebase --onto <new> <old> <b>  # move commits after <old> on <b> onto <new>
git rebase -i HEAD~5               # edit the last five commits interactively
git rebase -i --autosquash main    # apply --fixup commits automatically
git rebase --update-refs main      # also move branches stacked on this one (2.38+)
git rebase --rebase-merges main    # preserve merge commits in the rebased range
git rebase --continue              # after resolving a conflict
git rebase --skip                  # drop the conflicting commit
git rebase --abort                 # return to the pre-rebase state
```

Interactive rebase opens a to-do list, one line per commit, oldest first. Change the verb to rewrite history:

| Verb | Effect |
|------|--------|
| `pick` | Keep the commit as is |
| `reword` | Keep the changes, edit the message |
| `edit` | Stop after applying, to amend or split the commit |
| `squash` | Meld into the previous commit and combine messages |
| `fixup` | Meld into the previous commit and discard this message |
| `drop` | Remove the commit (or delete the line) |
| `exec <cmd>` | Run a shell command, for example tests, at that point |

Rebasing creates new commits with new IDs. Do not rebase commits that others have based work on unless the team has agreed to it.

### Editing one commit: `git history`

`git history` does the most common rewrites without a to-do list. It also moves every local branch that contains the rewritten commit. The command is experimental, and it refuses to act if the rewrite would conflict or would have to replay a merge.

```bash
git history reword <commit>        # edit a message (2.54+)
git history split <commit>         # split into two, choosing hunks (2.54+)
git history fixup <commit>         # fold the staged changes into <commit> (2.55+)
git history drop <commit>          # remove a commit (2.56+)
git history squash HEAD~3..HEAD    # fold a range into one commit (2.98+)
```

### Cherry-pick and revert

```bash
git cherry-pick <commit>           # apply one commit's changes onto the current branch
git cherry-pick A^..B              # a range, A through B inclusive
git cherry-pick -x <commit>        # append "(cherry picked from ...)" to the message
git cherry-pick --continue        # after resolving a conflict (or --abort)
git revert <commit>                # new commit that undoes <commit>
git revert -m 1 <merge-commit>     # undo a merge, keeping parent 1 (the branch merged into)
git revert --no-commit A..B        # stage the reversal of everything after A up to B; then commit once
```

## Remotes and synchronization

```bash
git remote -v                      # list remotes with URLs
git remote add <name> <url>
git remote set-url origin <url>    # e.g. switch from HTTPS to SSH
git remote rename <old> <new>
git remote remove <name>

git fetch                          # update remote-tracking branches from the upstream remote
git fetch --all --prune            # every remote; drop branches deleted upstream
git pull                           # fetch, then merge or rebase (see pull.rebase)
git pull --rebase                  # fetch, then rebase
git push                           # push the current branch to its upstream
git push -u origin <branch>        # first push; set upstream
git push origin --delete <branch>  # delete a remote branch
git push --force-with-lease        # overwrite only if the remote is where you last saw it
git push --force-with-lease --force-if-includes   # also require that you have integrated it (2.30+)
```

`git fetch` only updates remote-tracking branches (`origin/main`) and never touches your own branches or files, so it is always safe; inspect with `git log HEAD..origin/main`, then merge or rebase deliberately. `git pull` combines both steps.

`--force-with-lease` alone can be defeated by a background fetch in an IDE, which silently updates what "last seen" means; `--force-if-includes` closes that gap by also checking that the remote tip appears in your branch's reflog.

## Undoing changes

Choose the command by where the change currently is:

```mermaid
flowchart TD
    Q1{"Is the change committed?"} -->|No| Q2{"Is it staged?"}
    Q2 -->|Yes| U1["git restore --staged file<br/>(unstage, keep edits)"]
    Q2 -->|No| U2["git restore file<br/>(discard edits)"]
    Q1 -->|Yes| Q3{"Pushed to a shared branch?"}
    Q3 -->|Yes| U3["git revert commit<br/>(new undo commit)"]
    Q3 -->|No| Q4{"Keep the changes?"}
    Q4 -->|Yes| U4["git reset --soft or --mixed"]
    Q4 -->|No| U5["git reset --hard"]
```

```bash
git restore <file>                     # discard working-tree changes (2.23+; older: git checkout -- <file>)
git restore --staged <file>            # unstage (2.23+; older: git reset HEAD <file>)
git restore --source=<commit> <file>   # restore a file's content from another commit
git clean -n                           # preview untracked files that would be deleted
git clean -fd                          # delete untracked files and directories
git reset --soft HEAD~1                # undo the last commit, keep changes staged
git reset HEAD~1                       # undo the last commit, keep changes unstaged (--mixed)
git reset --hard HEAD~1                # undo the last commit and discard its changes
git reset --hard @{u}                  # make the branch match its upstream exactly
```

`git reset` moves the current branch to another commit. The mode decides what else is overwritten:

<figure class="fig">
<svg viewBox="0 0 660 238" role="img" aria-label="Which snapshot the branch, index and working tree hold after each reset mode.">
<text x="200" y="22" class="t2 th" text-anchor="middle">before</text>
<text x="330" y="22" class="tm" text-anchor="middle">--soft</text>
<text x="460" y="22" class="tm" text-anchor="middle">--mixed</text>
<text x="590" y="22" class="tm" text-anchor="middle">--hard</text>
<text x="10" y="62" class="th">Branch (HEAD)</text>
<rect class="w1" x="148" y="38" width="104" height="38" rx="6"/>
<text x="200" y="62" text-anchor="middle">C</text>
<rect class="w2" x="278" y="38" width="104" height="38" rx="6"/>
<text x="330" y="62" text-anchor="middle">B</text>
<rect class="w2" x="408" y="38" width="104" height="38" rx="6"/>
<text x="460" y="62" text-anchor="middle">B</text>
<rect class="w2" x="538" y="38" width="104" height="38" rx="6"/>
<text x="590" y="62" text-anchor="middle">B</text>
<text x="10" y="112" class="th">Index</text>
<rect class="w1" x="148" y="88" width="104" height="38" rx="6"/>
<text x="200" y="112" text-anchor="middle">C</text>
<rect class="w1" x="278" y="88" width="104" height="38" rx="6"/>
<text x="330" y="112" text-anchor="middle">C</text>
<rect class="w2" x="408" y="88" width="104" height="38" rx="6"/>
<text x="460" y="112" text-anchor="middle">B</text>
<rect class="w2" x="538" y="88" width="104" height="38" rx="6"/>
<text x="590" y="112" text-anchor="middle">B</text>
<text x="10" y="162" class="th">Working tree</text>
<rect class="w1" x="148" y="138" width="104" height="38" rx="6"/>
<text x="200" y="162" text-anchor="middle">C</text>
<rect class="w1" x="278" y="138" width="104" height="38" rx="6"/>
<text x="330" y="162" text-anchor="middle">C</text>
<rect class="w1" x="408" y="138" width="104" height="38" rx="6"/>
<text x="460" y="162" text-anchor="middle">C</text>
<rect class="w2" x="538" y="138" width="104" height="38" rx="6"/>
<text x="590" y="162" text-anchor="middle">B</text>
<text x="200" y="210" class="t2" text-anchor="middle"></text>
<text x="200" y="210" class="t2 th" text-anchor="middle">clean</text>
<text x="330" y="210" class="t2" text-anchor="middle">C’s changes</text>
<text x="330" y="227" class="t2 th" text-anchor="middle">staged</text>
<text x="460" y="210" class="t2" text-anchor="middle">C’s changes</text>
<text x="460" y="227" class="t2 th" text-anchor="middle">unstaged</text>
<text x="590" y="210" class="t2" text-anchor="middle">C’s changes</text>
<text x="590" y="227" class="t2 th" text-anchor="middle">gone</text>
<text x="10" y="210" class="t2">What you see</text>
</svg>
<figcaption>Commits B then C, with nothing uncommitted, after <code>git reset &lt;mode&gt; HEAD~1</code>. Each mode does what the one to its left does, then overwrites one more place. C still exists, and the reflog can find it.</figcaption>
</figure>

`git reset --keep <commit>` is a safer `--hard`: it moves the branch and updates the files, but stops if that would overwrite uncommitted edits.

`reset` rewrites history and is safe only for commits that exist nowhere else. For commits already pushed to a shared branch, use `git revert`, which adds a new commit and leaves existing history intact.

## Stashing

```bash
git stash                          # stash tracked changes (staged and unstaged)
git stash -u                       # include untracked files
git stash push -m "wip: parser" -- src/parser.py   # stash specific paths with a message
git stash list
git stash show -p stash@{1}        # view a stash's diff
git stash pop                      # apply the most recent stash and drop it
git stash apply stash@{1}          # apply without dropping
git stash branch <name> stash@{1}  # new branch from the stash's base, with the stash applied
git stash drop stash@{1}
git stash clear                    # delete all stashes
```

## Tags

```bash
git tag                            # list
git tag -l "v2.*"                  # list matching a pattern
git tag v2.3.0                     # lightweight tag (a bare pointer)
git tag -a v2.3.0 -m "Release 2.3.0"   # annotated tag (tagger, date, message)
git tag -s v2.3.0 -m "Release 2.3.0"   # signed annotated tag
git push origin v2.3.0             # push one tag
git push --follow-tags             # push annotated tags reachable from pushed commits
git tag -d v2.3.0                  # delete locally
git push origin --delete v2.3.0    # delete on the remote
```

Use annotated tags for releases; `git describe` and `--follow-tags` ignore lightweight tags by default.

## Finding bugs with bisect

`git bisect` binary-searches history for the commit that introduced a regression. Each test halves the candidates, so 1,000 commits take about 10 tests and 1,000,000 take about 20.

```bash
git bisect start
git bisect bad                     # the current commit is broken
git bisect good v2.2.0             # this one worked
# Git checks out a midpoint; test it, then mark it:
git bisect good                    # or: git bisect bad, or git bisect skip if untestable
git bisect reset                   # finish and return to the original branch

git bisect run ./test.sh           # automate: exit 0 = good, 125 = skip, any other code up to 127 = bad
```

Write the test script outside the repository, or leave it untracked, so that it does not change as Git moves between commits. `--reset-when-found` (2.56+) returns you to your branch automatically at the end.

## Worktrees

A worktree is an additional checkout of the same repository in another directory, so you can work on two branches at once without stashing or cloning again.

```bash
git worktree add ../hotfix hotfix/login     # check out an existing branch in ../hotfix
git worktree add -b review ../review main   # create a new branch there
git worktree list
git worktree remove ../hotfix
git worktree prune                          # clean up records of deleted directories
```

A branch can be checked out in only one worktree at a time.

## Large repositories

| Technique | Command | Helps with |
|-----------|---------|------------|
| Partial clone | `git clone --filter=blob:none <url>` | Clone size and time |
| Sparse checkout | `git sparse-checkout set <dir>...` | Number of files in the working tree |
| Background maintenance | `git maintenance start` | Keeping commit-graph, packs and prefetch fresh |
| Filesystem monitor | `git config core.fsmonitor true` | `git status` speed (built-in daemon on Windows and macOS, and on Linux since 2.55) |
| Untracked cache | `git config core.untrackedCache true` | `git status` speed |
| Many-files preset | `git config feature.manyFiles true` | Enables index and untracked-file optimizations together |
| Scalar | `scalar clone <url>` | Partial clone, sparse checkout, maintenance and tuned settings in one step (bundled since 2.38) |
| Git LFS | `git lfs track "*.psd"` | Large binary assets |

```bash
# Monorepo: blobless clone limited to two directories
git clone --filter=blob:none --sparse <url>
cd repo
git sparse-checkout set services/api libs/common
git sparse-checkout list
git sparse-checkout add docs
git sparse-checkout disable        # back to a full working tree

# Manual maintenance
git maintenance run                # run maintenance once, now
git gc                             # repack and remove unreachable objects past expiry
git fsck                           # verify object integrity
```

`git sparse-checkout set` uses cone mode (whole directories) by default; the older `git sparse-checkout init` step is deprecated. Git LFS stores large files on a separate server and keeps small pointer files in the repository; run `git lfs install` once per machine and commit `.gitattributes` along with the tracking rules. See [Protocols and Performance](git/protocols-and-performance.html) for how packfiles and partial clone work.

## Signing commits and tags

Signing lets hosts mark commits as *verified*. SSH keys (Git 2.34+) are the simplest option because most developers already have one.

```bash
# SSH signing
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
git config --global tag.gpgsign true

# Local verification needs a list of trusted signers
mkdir -p ~/.config/git
git config --global gpg.ssh.allowedSignersFile ~/.config/git/allowed_signers
echo "you@example.com $(cat ~/.ssh/id_ed25519.pub)" >> ~/.config/git/allowed_signers

git log --show-signature -1
git verify-commit <commit>
git verify-tag v2.3.0
```

For OpenPGP signing, leave `gpg.format` at its default (`openpgp`) and set `user.signingkey` to the GPG key ID. Upload the public key (SSH signing key or GPG key) to your hosting account so the host can verify signatures.

## Removing sensitive data

Once a secret has been pushed, assume it is compromised: **rotate the credential first**, then clean history. Removing it from the latest commit is not enough; it remains in every earlier commit.

```bash
# In a fresh clone. git-filter-repo is a separate tool that the Git project recommends
git filter-repo --sensitive-data-removal --invert-paths --path config/secrets.yml   # drop a file everywhere
git filter-repo --sensitive-data-removal --replace-text ../expressions.txt          # or replace strings: SECRET==>REMOVED
git push --force --mirror origin
```

Every commit from the first affected one onwards gets a new ID. Collaborators should clone again, because one push from an old clone puts the secret back. Forks keep their copies. Hosts may also keep old commits in pull-request refs and caches; on GitHub, purging those takes a support request. Do not use `git filter-branch`, which is slow and easy to misuse.

Prevent leaks rather than cleaning them up: enable the host's push protection (GitHub secret scanning blocks pushes containing recognised credential formats) and run a scanner in pre-commit hooks and CI. TruffleHog and Betterleaks are two current ones; Gitleaks, which Betterleaks succeeds, now receives only security fixes.

## Hooks and tool integration

Hooks are scripts in `.git/hooks/` that Git runs at points such as `pre-commit`, `commit-msg` and `pre-push`; a non-zero exit aborts the operation. They are not cloned, so teams share them with a framework or a tracked directory:

```bash
git config core.hooksPath .githooks          # use hooks committed to the repository

pip install pre-commit                       # or: pipx install pre-commit
pre-commit install                           # install hooks from .pre-commit-config.yaml
pre-commit run --all-files
```

Since Git 2.54, hooks can also be defined in configuration files, with several commands for the same event. [Algorithms & Operations](git/algorithms-and-operations.html#config-based-hooks) has the syntax.

```bash
# VS Code as editor and diff tool
git config --global core.editor "code --wait"
git config --global diff.tool vscode
git config --global difftool.vscode.cmd 'code --wait --diff $LOCAL $REMOTE'

# GitHub CLI
gh repo clone <owner>/<repo>
gh pr create --fill
gh pr checkout <number>
gh pr view --web
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| **Detached HEAD** ("You are in 'detached HEAD' state") | You checked out a commit, not a branch. To keep work done there: `git switch -c <new-branch>`. To leave: `git switch <branch>`. |
| **Committed to the wrong branch** (not pushed) | `git switch correct-branch`, `git cherry-pick <commit>`, then `git switch wrong-branch` and `git reset --hard HEAD~1` |
| **Last *n* commits belong on a new branch** | `git branch <new>`, `git reset --hard HEAD~n`, `git switch <new>` |
| **Push rejected (non-fast-forward)** | The remote has commits you lack: `git pull --rebase`, resolve, push again |
| **Lost commits after reset or rebase** | `git reflog`, find the entry, `git branch rescue <hash>` |
| **Deleted a branch** | `git reflog` (or the hash printed by `git branch -D`), then `git branch <name> <hash>` |
| **Merge conflict** | Edit the files, remove the markers, `git add`, then `git merge --continue` or `git rebase --continue`. `--abort` instead goes back |
| **Line-ending noise on Windows** | Commit a `.gitattributes` with `* text=auto`, then `git add --renormalize .` |
| **Corrupted object errors** | `git fsck --full` to identify the damage; fetch the missing objects from a remote or re-clone and copy over uncommitted work |
| **Slow `git status`** | Enable `core.fsmonitor` and `core.untrackedCache`, or run `scalar register` |

Avoid `git reflog expire --expire=now --all` followed by `git gc --prune=now` unless you intend to destroy unreachable history: it deletes exactly the objects the reflog would let you recover.

## Toward Git 3.0

Git 3.0 is planned for spring 2027. It changes several defaults: SHA-256 object IDs, reftable reference storage, and `main` as the first branch. New repositories are affected; existing ones keep their formats. The full list, with how to opt in today, is under [Where Git is heading](git/#where-git-is-heading).

## See also

- [Git Crash Course](git-crash-course.html): the guided introduction
- [Git](git/): the design, and links to the internals pages
- [Conflicts & Recovery](git/conflict-and-recovery.html): conflicts, the reflog and repairing a repository
- [Branching Strategies](branching.html): team workflows
- [Git reference manual](https://git-scm.com/docs) and [Pro Git](https://git-scm.com/book)
