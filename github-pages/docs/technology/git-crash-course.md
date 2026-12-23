---
layout: docs
title: Git Crash Course
description: "A first pass through Git: commits, staging, branches, remotes, pull requests, conflicts and fixing mistakes."
permalink: /docs/technology/git-crash-course.html
---

This page takes you from an empty directory to a merged pull request, in the order you will meet each idea, and ends with how to get out of trouble. It needs no earlier Git knowledge. Everything here works in Git 2.35 or later unless a newer version is noted. When you only need syntax, use the [Command Reference](git-reference.html).

## What Git does

Git records a project's history as a series of **commits**. Each commit is a complete snapshot of the tracked files, plus an author, a time, a message, and a pointer to the commit before it. A clone holds the whole history, so committing, branching and searching are local and fast. You share work by exchanging commits with a **remote**, usually on GitHub, GitLab or Bitbucket.

## The three areas

Most confusion about Git disappears once you know that your files exist in three local places, plus the remote. Commands move content between them.

<figure class="fig fig--wide">
<svg viewBox="0 0 750 362" role="img" aria-label="Working tree, index, local repository and remote as four columns, with the commands that move or compare content between them.">
<rect class="box" x="18" y="14" width="144" height="48" rx="6"/>
<text x="90" y="34" class="th" text-anchor="middle">Working tree</text>
<text x="90" y="52" class="t2" text-anchor="middle">files you edit</text>
<path class="grid" d="M90 62V356"/>
<rect class="hot" x="208" y="14" width="144" height="48" rx="6"/>
<text x="280" y="34" class="th" text-anchor="middle">Index</text>
<text x="280" y="52" class="t2" text-anchor="middle">the next commit</text>
<path class="grid" d="M280 62V356"/>
<rect class="box" x="398" y="14" width="144" height="48" rx="6"/>
<text x="470" y="34" class="th" text-anchor="middle">Local repository</text>
<text x="470" y="52" class="t2" text-anchor="middle">commits in .git</text>
<path class="grid" d="M470 62V356"/>
<rect class="box" x="588" y="14" width="144" height="48" rx="6"/>
<text x="660" y="34" class="th" text-anchor="middle">Remote</text>
<text x="660" y="52" class="t2" text-anchor="middle">GitHub, GitLab, ...</text>
<path class="grid" d="M660 62V356"/>
<text x="8" y="86" class="t2 th">Forward</text>
<path class="s1" d="M90 108H277"/>
<path class="head" d="M280 108l-9 -5v10z"/>
<text x="185" y="101" class="tm" text-anchor="middle">git add</text>
<path class="s1" d="M280 108H467"/>
<path class="head" d="M470 108l-9 -5v10z"/>
<text x="375" y="101" class="tm" text-anchor="middle">git commit</text>
<path class="s1" d="M470 108H657"/>
<path class="head" d="M660 108l-9 -5v10z"/>
<text x="565" y="101" class="tm" text-anchor="middle">git push</text>
<text x="8" y="140" class="t2 th">Back</text>
<path class="s2" d="M660 162H473"/>
<path class="head" d="M470 162l9 -5v10z"/>
<text x="565" y="155" class="tm" text-anchor="middle">git fetch</text>
<path class="s2" d="M470 162H283"/>
<path class="head" d="M280 162l9 -5v10z"/>
<text x="375" y="155" class="tm" text-anchor="middle">restore --staged</text>
<path class="s2" d="M280 162H93"/>
<path class="head" d="M90 162l9 -5v10z"/>
<text x="185" y="155" class="tm" text-anchor="middle">git restore</text>
<path class="s2" d="M470 198H93"/>
<path class="head" d="M90 198l9 -5v10z"/>
<text x="280" y="191" class="tm" text-anchor="middle">git switch</text>
<path class="s2" d="M660 234H93"/>
<path class="head" d="M90 234l9 -5v10z"/>
<text x="375" y="227" class="tm" text-anchor="middle">git pull (fetch, then merge or rebase)</text>
<text x="8" y="264" class="t2 th">Compare</text>
<path class="s3" d="M90 286H280"/>
<circle class="f3" cx="90" cy="286" r="4.5"/><circle class="f3" cx="280" cy="286" r="4.5"/>
<text x="185" y="278" class="tm" text-anchor="middle">git diff</text>
<path class="s3" d="M280 286H470"/>
<circle class="f3" cx="280" cy="286" r="4.5"/><circle class="f3" cx="470" cy="286" r="4.5"/>
<text x="375" y="278" class="tm" text-anchor="middle">git diff --staged</text>
<path class="s3" d="M90 320H470"/>
<circle class="f3" cx="90" cy="320" r="4.5"/><circle class="f3" cx="470" cy="320" r="4.5"/>
<text x="280" y="312" class="tm" text-anchor="middle">git diff HEAD</text>
<path class="s3" d="M470 320H660"/>
<circle class="f3" cx="470" cy="320" r="4.5"/><circle class="f3" cx="660" cy="320" r="4.5"/>
<text x="565" y="312" class="tm" text-anchor="middle">after git fetch</text>
<text x="565" y="340" class="tm" text-anchor="middle">git diff origin/main main</text>
</svg>
<figcaption>Each command has a start and an end. If you know which two columns a command connects, you can predict what it changes and what it leaves alone.</figcaption>
</figure>

The **index**, or staging area, is the unusual one. It holds the snapshot that the next commit will record, so you decide exactly what goes in, down to individual hunks with `git add -p`. This is easiest to see by following one file:

<figure class="fig fig--wide">
<svg viewBox="0 0 730 236" role="img" aria-label="The version of one file held by the working tree, index and HEAD after each of five steps.">
<text x="190" y="22" class="t2 th" text-anchor="middle">start</text>
<text x="310" y="22" class="t2 th" text-anchor="middle">edit the file</text>
<text x="430" y="22" class="tm" text-anchor="middle">git add</text>
<text x="550" y="22" class="t2 th" text-anchor="middle">edit again</text>
<text x="670" y="22" class="tm" text-anchor="middle">git commit</text>
<text x="10" y="64" class="th">Working tree</text>
<rect class="w1" x="144" y="40" width="92" height="38" rx="6"/>
<text x="190" y="64" text-anchor="middle">version 1</text>
<rect class="w2" x="264" y="40" width="92" height="38" rx="6"/>
<text x="310" y="64" text-anchor="middle">version 2</text>
<rect class="w2" x="384" y="40" width="92" height="38" rx="6"/>
<text x="430" y="64" text-anchor="middle">version 2</text>
<rect class="w3" x="504" y="40" width="92" height="38" rx="6"/>
<text x="550" y="64" text-anchor="middle">version 3</text>
<rect class="w3" x="624" y="40" width="92" height="38" rx="6"/>
<text x="670" y="64" text-anchor="middle">version 3</text>
<text x="10" y="116" class="th">Index</text>
<rect class="w1" x="144" y="92" width="92" height="38" rx="6"/>
<text x="190" y="116" text-anchor="middle">version 1</text>
<rect class="w1" x="264" y="92" width="92" height="38" rx="6"/>
<text x="310" y="116" text-anchor="middle">version 1</text>
<rect class="w2" x="384" y="92" width="92" height="38" rx="6"/>
<text x="430" y="116" text-anchor="middle">version 2</text>
<rect class="w2" x="504" y="92" width="92" height="38" rx="6"/>
<text x="550" y="116" text-anchor="middle">version 2</text>
<rect class="w2" x="624" y="92" width="92" height="38" rx="6"/>
<text x="670" y="116" text-anchor="middle">version 2</text>
<text x="10" y="168" class="th">HEAD commit</text>
<rect class="w1" x="144" y="144" width="92" height="38" rx="6"/>
<text x="190" y="168" text-anchor="middle">version 1</text>
<rect class="w1" x="264" y="144" width="92" height="38" rx="6"/>
<text x="310" y="168" text-anchor="middle">version 1</text>
<rect class="w1" x="384" y="144" width="92" height="38" rx="6"/>
<text x="430" y="168" text-anchor="middle">version 1</text>
<rect class="w1" x="504" y="144" width="92" height="38" rx="6"/>
<text x="550" y="168" text-anchor="middle">version 1</text>
<rect class="w2" x="624" y="144" width="92" height="38" rx="6"/>
<text x="670" y="168" text-anchor="middle">version 2</text>
<text x="10" y="218" class="tm">git status -s</text>
<text x="190" y="218" class="tm" text-anchor="middle">(clean)</text>
<text x="310" y="218" class="tm" text-anchor="middle">_M</text>
<text x="430" y="218" class="tm" text-anchor="middle">M_</text>
<text x="550" y="218" class="tm" text-anchor="middle">MM</text>
<text x="670" y="218" class="tm" text-anchor="middle">_M</text>
</svg>
<figcaption>One file, three places. <code>git add</code> copies the file as it is at that moment, so the later edit (version 3) is not in the commit. In the status line the first letter compares the index with <code>HEAD</code> and the second compares the working tree with the index (<code>_</code> stands for a blank).</figcaption>
</figure>

`git status` tells you which of these states each file is in, and usually prints the command that moves it to another. A file Git has never been told about is *untracked* (`??` in short status), and stays out of commits until you `git add` it.

## Setup

### Identity and defaults

Git stamps every commit with a name and an email address. Set them once per machine:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global init.defaultBranch main       # name for the first branch
git config --global pull.rebase true              # on pull, replay local commits on top
git config --global merge.conflictStyle zdiff3    # show the original text in conflicts
git config --global core.editor "code --wait"     # or vim, nano, ...
```

The `pull.rebase` line answers a question Git will otherwise stop and ask. When you and the remote both have new commits, `git pull` refuses to guess how to combine them. `true` replays yours on top; `false` creates a merge commit. Setting `pull.ff only` instead makes pull refuse, so that you decide each time.

### Authenticating to a remote

Hosting services do not accept your account password for Git operations. Use one of these:

| Method | Setup |
|--------|-------|
| **HTTPS with a credential helper** | Run `gh auth login` for GitHub, or install Git Credential Manager. You sign in through the browser once |
| **SSH key** | Run `ssh-keygen -t ed25519`, then add `~/.ssh/id_ed25519.pub` to your account and use `git@github.com:owner/repo.git` addresses |

[Authentication & Access](git/auth-and-access-control.html) covers keys, tokens and signed commits.

## Starting a repository

```bash
git init                                      # start a new repository here
git clone https://github.com/owner/repo.git   # or copy an existing one into ./repo
```

`git init` creates a hidden `.git/` directory, and that directory *is* the repository. Delete it and the files remain but the history is gone. `git clone` downloads the history, checks out the default branch, and remembers the source as a remote named `origin`.

### Ignoring files

List files Git should never track in a `.gitignore` at the top of the repository, and commit it:

```text
node_modules/
dist/
__pycache__/
*.log
.env
.DS_Store
```

`.gitignore` affects only untracked files. If a file is already committed, stop tracking it with `git rm --cached <file>`. If that file held a secret, treat the secret as leaked, because it is still in the history (see [Removing sensitive data](git-reference.html#removing-sensitive-data)).

## The commit loop

Inspect, stage, commit. This is the cycle you repeat all day.

```bash
git status                  # what changed, what is staged
git diff                    # read the unstaged changes
git add app.py tests/       # stage specific paths
git add -p                  # or stage hunk by hunk
git diff --staged           # exactly what will be committed
git commit                  # write the message in your editor
```

A good commit contains **one logical change** and a message that explains it. Write a short summary in the imperative ("Add", "Fix"), a blank line, and then *why*, since the diff already shows what:

```text
Validate email format on signup

Users could register with addresses missing a domain, which later
failed silently when we sent verification mail. Reject them at the
form and return a specific error message.
```

To look back:

```bash
git log --oneline --graph --all   # compact graph of every branch
git log -p path/to/file           # every change to one file
git show <commit>                 # one commit's message and diff
git blame path/to/file            # which commit last changed each line
```

## Branches

A **branch** is a movable name for a commit, and `HEAD` is a marker for the branch you are on. A new commit gets the current commit as its parent, and the current branch moves to it. That is the whole mechanism, and it is why branches cost almost nothing. Use one per feature or fix, so that `main` stays releasable.

```bash
git switch -c feature/login   # create a branch here and switch to it
# ...edit, add, commit...
git switch main               # back to main
git switch -                  # back to the previous branch
git branch                    # list local branches
```

Older guides use `git checkout` for this. `git switch` (change branch) and `git restore` (discard file changes) split its two jobs in Git 2.23, and both spellings work.

### Bringing a branch up to date

While you work, `main` moves on. There are two ways to combine the lines:

- **Merge** (`git merge main`) adds one commit with two parents. Nothing that already exists is changed.
- **Rebase** (`git rebase main`) copies your commits, one at a time, onto the end of `main`. The result is a straight line, but the copies are *new commits* with new IDs.

### Practise on a live graph

{% include lab.html id="git-graph" title="Commit graph" caption="You are on <b>feature</b>. Press Rebase, and compare the copies C′ and D′ with the faded originals that no branch reaches any more. Then select the faded D and press Reset to get them back. Restart and try Merge, or select E and cherry-pick it. Dashed commits still exist, which is what makes most mistakes recoverable." %}

Because a rebase replaces commits, only rebase commits that nobody else has built on. If the branch is already pushed, update it with `git push --force-with-lease`. That refuses to overwrite the remote branch if it has moved since you last fetched.

## Remotes: fetch, pull and push

`origin/main` is a *remote-tracking branch*: your local note of where `main` was on the server when you last looked. It is not live, and only talking to the server updates it.

<figure class="fig fig--wide">
<svg viewBox="0 0 730 416" role="img" aria-label="Four stages of synchronising: before, after fetch, after rebase, after push, showing server and local commit graphs.">
<rect class="box" x="5" y="5" width="350" height="196" rx="8"/>
<text x="17" y="26" class="th">1. Before: the server has moved on</text>
<text x="17" y="63" class="t2">server</text>
<text x="17" y="127" class="t2">you</text>
<path class="grid" d="M17 89H343"/>
<path class="edge" d="M95 58L155 58"/>
<circle class="f1" cx="95" cy="58" r="13"/>
<text x="95" y="63" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="155" cy="58" r="13"/>
<text x="155" y="63" class="inv th" text-anchor="middle">Y</text>
<path class="edge" d="M95 122L155 122"/>
<circle class="f1" cx="95" cy="122" r="13"/>
<text x="95" y="127" class="inv th" text-anchor="middle">A</text>
<circle class="f3" cx="155" cy="122" r="13"/>
<text x="155" y="127" class="inv th" text-anchor="middle">X</text>
<rect class="box" x="197.2" y="47" width="45.6" height="22" rx="4"/>
<text x="220" y="62.5" class="t2" text-anchor="middle">main</text>
<rect class="hot" x="187.2" y="111" width="45.6" height="22" rx="4"/>
<text x="210" y="126.5" class="t2 th" text-anchor="middle">main</text>
<rect class="box" x="46.3" y="140" width="97.4" height="22" rx="4"/>
<text x="95" y="155.5" class="t2" text-anchor="middle">origin/main</text>
<rect class="box" x="375" y="5" width="350" height="196" rx="8"/>
<text x="387" y="26" class="th">2. After git fetch</text>
<text x="387" y="63" class="t2">server</text>
<text x="387" y="127" class="t2">you</text>
<path class="grid" d="M387 89H713"/>
<path class="edge" d="M465 58L525 58"/>
<circle class="f1" cx="465" cy="58" r="13"/>
<text x="465" y="63" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="525" cy="58" r="13"/>
<text x="525" y="63" class="inv th" text-anchor="middle">Y</text>
<path class="edge" d="M465 122L525 122"/>
<path class="edge" d="M465 122C495.0 122 495.0 171 525 171"/>
<circle class="f1" cx="465" cy="122" r="13"/>
<text x="465" y="127" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="525" cy="122" r="13"/>
<text x="525" y="127" class="inv th" text-anchor="middle">Y</text>
<circle class="f3" cx="525" cy="171" r="13"/>
<text x="525" y="176" class="inv th" text-anchor="middle">X</text>
<rect class="box" x="567.2" y="47" width="45.6" height="22" rx="4"/>
<text x="590" y="62.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="556.3" y="111" width="97.4" height="22" rx="4"/>
<text x="605" y="126.5" class="t2" text-anchor="middle">origin/main</text>
<rect class="hot" x="557.2" y="160" width="45.6" height="22" rx="4"/>
<text x="580" y="175.5" class="t2 th" text-anchor="middle">main</text>
<rect class="box" x="5" y="215" width="350" height="196" rx="8"/>
<text x="17" y="236" class="th">3. After git rebase origin/main</text>
<text x="17" y="273" class="t2">server</text>
<text x="17" y="337" class="t2">you</text>
<path class="grid" d="M17 299H343"/>
<path class="edge" d="M95 268L155 268"/>
<circle class="f1" cx="95" cy="268" r="13"/>
<text x="95" y="273" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="155" cy="268" r="13"/>
<text x="155" y="273" class="inv th" text-anchor="middle">Y</text>
<path class="edge" d="M95 332L155 332"/>
<path class="edge" d="M155 332L215 332"/>
<circle class="f1" cx="95" cy="332" r="13"/>
<text x="95" y="337" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="155" cy="332" r="13"/>
<text x="155" y="337" class="inv th" text-anchor="middle">Y</text>
<circle class="f3" cx="215" cy="332" r="13"/>
<text x="215" y="337" class="inv th" text-anchor="middle">X′</text>
<rect class="box" x="197.2" y="257" width="45.6" height="22" rx="4"/>
<text x="220" y="272.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="106.3" y="350" width="97.4" height="22" rx="4"/>
<text x="155" y="365.5" class="t2" text-anchor="middle">origin/main</text>
<rect class="hot" x="244.2" y="321" width="45.6" height="22" rx="4"/>
<text x="267" y="336.5" class="t2 th" text-anchor="middle">main</text>
<rect class="box" x="375" y="215" width="350" height="196" rx="8"/>
<text x="387" y="236" class="th">4. After git push</text>
<text x="387" y="273" class="t2">server</text>
<text x="387" y="337" class="t2">you</text>
<path class="grid" d="M387 299H713"/>
<path class="edge" d="M465 268L525 268"/>
<path class="edge" d="M525 268L585 268"/>
<circle class="f1" cx="465" cy="268" r="13"/>
<text x="465" y="273" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="525" cy="268" r="13"/>
<text x="525" y="273" class="inv th" text-anchor="middle">Y</text>
<circle class="f3" cx="585" cy="268" r="13"/>
<text x="585" y="273" class="inv th" text-anchor="middle">X′</text>
<path class="edge" d="M465 332L525 332"/>
<path class="edge" d="M525 332L585 332"/>
<circle class="f1" cx="465" cy="332" r="13"/>
<text x="465" y="337" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="525" cy="332" r="13"/>
<text x="525" y="337" class="inv th" text-anchor="middle">Y</text>
<circle class="f3" cx="585" cy="332" r="13"/>
<text x="585" y="337" class="inv th" text-anchor="middle">X′</text>
<rect class="box" x="614.2" y="257" width="45.6" height="22" rx="4"/>
<text x="637" y="272.5" class="t2" text-anchor="middle">main</text>
<rect class="hot" x="614.2" y="321" width="45.6" height="22" rx="4"/>
<text x="637" y="336.5" class="t2 th" text-anchor="middle">main</text>
<rect class="box" x="536.3" y="350" width="97.4" height="22" rx="4"/>
<text x="585" y="365.5" class="t2" text-anchor="middle">origin/main</text>
</svg>
<figcaption>You committed X while a teammate pushed Y. Fetch moves only <code>origin/main</code>. The rebase recreates X on top of Y as X′. Now the push is a fast-forward, and the server accepts it. <code>git pull --rebase</code> is steps 2 and 3 in one command.</figcaption>
</figure>

```bash
git push -u origin feature/login   # first push: create the remote branch and link to it
git push                           # later pushes from that branch
git fetch                          # update origin/*; never touches your branches or files
git pull                           # fetch, then merge or rebase into the current branch
git status                         # "ahead 2, behind 1" compared with the remote-tracking branch
```

A push is rejected when the server has commits you lack. That is the situation in panel 1. Pull, then push again.

## Pull requests

A **pull request** (GitLab: **merge request**) proposes merging a branch into `main`. Review, automated checks and discussion happen there before the change lands.

```mermaid
sequenceDiagram
    participant Dev as You
    participant Host as GitHub
    participant CI as CI checks
    participant Rev as Reviewer
    Dev->>Host: push feature/login, open pull request
    Host->>CI: run tests and linters
    CI-->>Host: checks pass
    Host->>Rev: request review
    Rev-->>Host: request changes
    Dev->>Host: push another commit
    Rev-->>Host: approve
    Dev->>Host: merge, delete the branch
    Dev->>Dev: git switch main, git pull
```

With the GitHub CLI:

```bash
gh pr create --fill                    # title and body from your commits
gh pr status                           # your pull requests and their checks
gh pr checkout 123                     # try someone else's pull request locally
gh pr merge --squash --delete-branch   # merge once approved
```

[Branching Strategies](branching.html) covers how teams organise this, and what the merge, squash and rebase buttons do.

## Merge conflicts

Git combines changes to different parts of a file by itself. A **conflict** means both sides changed the same lines, or one side edited a file the other deleted, and Git will not guess. It pauses and marks the place:

```text
<<<<<<< HEAD
greeting = "Hello, world"
||||||| 4b507bb
greeting = "Hello"
=======
greeting = "Hi there"
>>>>>>> feature/login
```

The middle section, shown by the `zdiff3` setting above, is the text before either change. It tells you what each side *did*: here one side added ", world" and the other replaced "Hello". The right answer keeps both intentions, `greeting = "Hi there, world"`. Edit the file to that, delete the marker lines, and continue:

```bash
git status                  # lists files under "Unmerged paths"
git add app.py              # mark as resolved
git merge --continue        # or: git rebase --continue

git merge --abort           # or: git rebase --abort, to go back to where you started
```

Run the tests before you continue. A merge without conflicts only means that no lines collided, not that the result is correct. [Conflicts & Recovery](git/conflict-and-recovery.html) goes further.

## Fixing common mistakes

Committed work is hard to lose. `git reflog` lists every commit `HEAD` has pointed at, and unreachable ones are kept for 30 days by default. *Uncommitted* work has no such net.

> **These commands destroy uncommitted changes.** `git restore <file>`, `git reset --hard` and `git clean -f`. Run `git status` first, and `git stash -u` if in doubt.
{: .warning }

| Situation | Fix |
|-----------|-----|
| Typo in the last message, or forgot a file | `git add <file>`, then `git commit --amend`. This replaces the commit, so not after pushing to a shared branch |
| Staged a file by mistake | `git restore --staged <file>`. Your edits stay |
| Want to throw away edits to a file | `git restore <file>` |
| Undo the last commit, keep its changes staged | `git reset --soft HEAD~1` |
| Committed on `main` instead of a branch | `git switch -c feature/x`, then `git branch -f main origin/main` |
| Need to change branch in the middle of something | `git stash -u`, `git switch other`; later `git stash pop` |
| Pushed a bad commit to a shared branch | `git revert <commit>`, which adds a new commit undoing it |
| A commit vanished after a reset or rebase | `git reflog`, then `git switch -c rescue <hash>` |

## See also

- [Command Reference](git-reference.html): stash, bisect, worktrees, tags, signing and everything else by task
- [Git](git/): how the pieces fit, with links to the internals pages
- [Branching Strategies](branching.html): choosing a workflow for a team
- [CI/CD](ci-cd/): running checks automatically on every push
- [Pro Git](https://git-scm.com/book): the free, comprehensive book
