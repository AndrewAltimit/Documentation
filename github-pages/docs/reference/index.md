---
layout: docs
nav_exclude: true
title: Quick Reference
description: "Commands, physical constants, formulas, complexity tables, HTTP codes, ports and regular expressions, for looking up rather than reading."
---

Everything here is a condensed extract; the last column links to the page that explains it. Constants are from the CODATA 2022 tables, current as of December 2026. Commands use the current syntax of each tool.

| Section | Contents | Full article |
|---------|----------|--------------|
| [Command line](#command-line-references) | [Git](#git), [Docker](#docker), [kubectl](#kubernetes-kubectl), [AWS CLI](#aws-cli-v2), [Terraform](#terraform--opentofu) | [Git reference](../technology/git-reference.html), [Docker essentials](../technology/docker-essentials.html), [Kubernetes](../technology/kubernetes/), [AWS](../technology/aws/), [Terraform](../technology/terraform/) |
| [Physics](#physics-formulas--constants) | Constants, energy scale, conversions, core equations | [Physics hub](../physics/) |
| [Mathematics](#mathematical-reference) | Calculus, linear algebra, probability | [Mathematical Foundations](../math/) |
| [Algorithms](#algorithms--data-structures) | Growth rates, Big-O tables, code templates | [Algorithms & Data Structures](../algorithms/) |
| [APIs](#api-reference-patterns) | REST conventions, status codes, error format | [API design](../api-design/) |
| [Networking](#network-protocols) | Well-known ports | [Networking](../technology/networking/) |
| [Regex](#regular-expressions) | Syntax and common patterns | [Automata & Formal Languages](../advanced/automata-and-formal-languages/) |
| [Troubleshooting](#troubleshooting-flowcharts) | Container and Git decision trees | [Conflicts & Recovery](../technology/git/conflict-and-recovery.html) |
| [Checklists](#best-practices-checklists) | Code review, deployment | [Testing](../testing/), [Deployment](../technology/ci-cd/deployment.html) |

## Command Line References

Placeholders are written `<name>`. Older tutorials use `git checkout` where this page uses `git switch` and `git restore`, the retired `docker-compose` binary for `docker compose`, and `terraform taint` for `-replace`.

### Git

<figure class="fig fig--wide">
<svg viewBox="0 0 880 400" role="img" aria-label="The four places a change can live in Git: working tree, index, local repository and remote, with the commands that move changes between them, the pairs that git diff compares, and how far each git reset mode reaches">
<defs><marker id="git-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<path class="grid" d="M95.0 66V384"/><rect class="box" x="20" y="12" width="150" height="54" rx="6"/><text class="th" x="95.0" y="35" text-anchor="middle">Working tree</text><text class="t2" x="95.0" y="54" text-anchor="middle">files on disk</text>
<path class="grid" d="M325.0 66V384"/><rect class="box" x="250" y="12" width="150" height="54" rx="6"/><text class="th" x="325.0" y="35" text-anchor="middle">Index</text><text class="t2" x="325.0" y="54" text-anchor="middle">the next commit</text>
<path class="grid" d="M555.0 66V384"/><rect class="box" x="480" y="12" width="150" height="54" rx="6"/><text class="th" x="555.0" y="35" text-anchor="middle">Local repository</text><text class="t2" x="555.0" y="54" text-anchor="middle">commits, branches, HEAD</text>
<path class="grid" d="M785.0 66V216"/><rect class="box" x="710" y="12" width="150" height="54" rx="6"/><text class="th" x="785.0" y="35" text-anchor="middle">Remote</text><text class="t2" x="785.0" y="54" text-anchor="middle">origin</text>
<path class="edge" marker-end="url(#git-ar)" d="M101.0 100H319.0"/><text class="tm" x="210.0" y="93" text-anchor="middle">git add</text>
<path class="edge" marker-end="url(#git-ar)" d="M331.0 100H549.0"/><text class="tm" x="440.0" y="93" text-anchor="middle">git commit</text>
<path class="edge" marker-end="url(#git-ar)" d="M561.0 100H779.0"/><text class="tm" x="670.0" y="93" text-anchor="middle">git push</text>
<path class="edge" marker-end="url(#git-ar)" d="M319.0 136H101.0"/><text class="tm" x="210.0" y="129" text-anchor="middle">git restore</text>
<path class="edge" marker-end="url(#git-ar)" d="M549.0 136H331.0"/><text class="tm" x="440.0" y="129" text-anchor="middle">git restore --staged</text>
<path class="edge" marker-end="url(#git-ar)" d="M779.0 136H561.0"/><text class="tm" x="670.0" y="129" text-anchor="middle">git fetch</text>
<path class="edge" marker-end="url(#git-ar)" d="M549.0 172H101.0"/><text class="tm" x="325.0" y="165" text-anchor="middle">git switch</text>
<path class="edge" marker-end="url(#git-ar)" d="M779.0 206H101.0"/><text class="tm" x="440.0" y="199" text-anchor="middle">git pull</text>
<path class="s1" d="M101.0 239V244H319.0V239"/><text class="tm" x="210.0" y="236" text-anchor="middle">git diff</text>
<path class="s1" d="M331.0 239V244H549.0V239"/><text class="tm" x="440.0" y="236" text-anchor="middle">git diff --staged</text>
<rect class="w2" x="480" y="276" width="150" height="26" rx="4"/><text class="tm" x="642" y="293">git reset --soft</text>
<rect class="w2" x="250" y="312" width="380" height="26" rx="4"/><text class="tm" x="642" y="329">git reset (--mixed)</text>
<rect class="w2" x="20" y="348" width="610" height="26" rx="4"/><text class="tm" x="642" y="365">git reset --hard</text>
</svg>
<figcaption>Most Git commands copy content between neighbouring places. The blue brackets show what each form of <code>git diff</code> compares. The orange bars show how far each reset mode reaches: only <code>--hard</code> touches your files, which is why it is the one that loses work.</figcaption>
</figure>

```bash
# Setup and remotes
git init                              # new repository
git clone <url>                       # copy a remote repository
git remote -v                         # list remotes
git remote add origin <url>           # add a remote

# Everyday work
git status                            # working-tree status
git add <path>                        # stage a file (git add -p: stage hunks interactively)
git commit -m "message"               # commit staged changes
git commit --amend                    # rewrite the last (unpushed) commit
git fetch --prune                     # update remote-tracking refs, drop deleted ones
git pull --rebase                     # fetch + rebase local commits on top
git push -u origin <branch>           # push and set upstream

# Branches
git branch                            # list local branches (-a: include remote)
git switch <branch>                   # change branch
git switch -c <branch>                # create and switch
git merge <branch>                    # merge into current branch
git rebase <branch>                   # replay current branch onto <branch>
git branch -d <branch>                # delete a merged branch (-D: force)
git push origin --delete <branch>     # delete a remote branch

# Inspecting history
git log --oneline --graph --all       # compact history graph
git diff                              # unstaged changes
git diff --staged                     # staged changes
git show <commit>                     # one commit's diff and metadata
git blame <file>                      # last change per line
git log -S "<text>"                   # commits that added/removed <text>

# Undoing
git restore <file>                    # discard unstaged changes to a file
git restore --staged <file>           # unstage, keep changes
git reset --soft HEAD~1               # undo last commit, keep changes staged
git reset HEAD~1                      # undo last commit, keep changes unstaged
git reset --hard HEAD~1               # undo last commit, discard changes (destructive)
git revert <commit>                   # new commit that inverts <commit> (safe on shared branches)
git push --force-with-lease           # force-push only if the remote is where you last saw it
git stash                             # shelve uncommitted work
git stash pop                         # bring it back

# Power tools
git cherry-pick <commit>              # apply one commit onto the current branch
git bisect start <bad> <good>         # binary-search for a regression
git reflog                            # every position HEAD has held (recovery)
git worktree add ../<dir> <branch>    # second working tree on another branch
```

### Docker

```bash
# Containers
docker run -d --name <n> -p 8080:80 <image>   # detached, publish port
docker run --rm -it <image> sh                # throwaway interactive shell
docker ps                                     # running containers (-a: all)
docker logs -f <container>                    # follow logs
docker exec -it <container> sh                # shell into a running container
docker stop <container> && docker rm <container>
docker inspect <container>                    # full JSON config and state
docker stats                                  # live CPU/memory usage

# Images
docker build -t <name>:<tag> .                # build from ./Dockerfile (BuildKit)
docker buildx build --platform linux/amd64,linux/arm64 -t <name>:<tag> --push .
docker images                                 # list images
docker pull <image>
docker push <image>
docker tag <source> <target>
docker rmi <image>

# Compose (v2 plugin syntax)
docker compose up -d                          # start services detached
docker compose up -d --build                  # rebuild then start
docker compose ps                             # service status
docker compose logs -f <service>              # follow a service's logs
docker compose exec <service> sh              # shell into a service
docker compose down                           # stop and remove (add -v to drop volumes)

# Housekeeping
docker system df                              # disk usage by type
docker system prune                           # remove stopped containers, dangling images, unused networks
docker volume ls
docker network ls
```

### Kubernetes (kubectl)

```bash
# Context and cluster
kubectl config get-contexts                   # available clusters/users
kubectl config use-context <ctx>              # switch cluster
kubectl config set-context --current --namespace=<ns>
kubectl get nodes -o wide                     # nodes with IPs and versions

# Reading resources
kubectl get pods -A                           # all namespaces
kubectl get deploy,svc,ingress -n <ns>
kubectl describe pod <pod>                    # events, probes, scheduling
kubectl get pod <pod> -o yaml                 # live spec and status
kubectl get events --sort-by=.lastTimestamp
kubectl explain deployment.spec.strategy      # built-in schema docs

# Changing resources
kubectl apply -f <file-or-dir>                # declarative create/update
kubectl diff -f <file>                        # preview what apply would change
kubectl delete -f <file>
kubectl scale deploy/<name> --replicas=3
kubectl set image deploy/<name> <container>=<image>:<tag>
kubectl rollout status deploy/<name>
kubectl rollout undo deploy/<name>
kubectl rollout restart deploy/<name>         # re-create pods with the same spec

# Debugging
kubectl logs <pod> [-c <container>] [-f] [--previous]
kubectl exec -it <pod> -- sh
kubectl debug -it <pod> --image=busybox --target=<container>   # ephemeral debug container
kubectl port-forward svc/<name> 8080:80
kubectl top pod                               # requires metrics-server
```

### AWS CLI (v2)

```bash
# Identity and auth
aws login                                     # use console credentials locally (CLI 2.32+)
aws configure sso                             # set up an IAM Identity Center profile
aws sso login --profile <p>
aws sts get-caller-identity                   # who am I? (first thing to check)

# S3
aws s3 ls s3://<bucket>/<prefix>/
aws s3 cp <file> s3://<bucket>/<key>
aws s3 sync ./dir s3://<bucket>/dir --delete  # mirror a directory
aws s3 rm s3://<bucket>/<key> [--recursive]
aws s3 presign s3://<bucket>/<key> --expires-in 3600

# EC2
aws ec2 describe-instances \
  --filters Name=instance-state-name,Values=running \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,PrivateIpAddress]' \
  --output table
aws ec2 start-instances --instance-ids <id>
aws ec2 stop-instances --instance-ids <id>
aws ssm start-session --target <instance-id>  # shell without SSH keys or open ports

# IAM
aws iam list-roles --query 'Roles[].RoleName'
aws iam get-role --role-name <name>

# Lambda
aws lambda list-functions
aws lambda invoke --function-name <name> --payload '{}' \
  --cli-binary-format raw-in-base64-out out.json
aws lambda update-function-code --function-name <name> --zip-file fileb://function.zip

# CloudFormation
aws cloudformation deploy --stack-name <name> --template-file template.yaml \
  --capabilities CAPABILITY_IAM              # create or update via change set
aws cloudformation describe-stack-events --stack-name <name>
aws cloudformation delete-stack --stack-name <name>

# Logs
aws logs tail /aws/lambda/<name> --follow
```

`--query` takes a JMESPath expression and `--output` accepts `json`, `yaml`, `text`, or `table`.

### Terraform / OpenTofu

The same commands work with OpenTofu by substituting `tofu` for `terraform`.

```bash
# Setup
terraform init                         # download providers/modules, configure backend
terraform init -upgrade                # upgrade within version constraints
terraform fmt -recursive               # canonical formatting (-check in CI)
terraform validate                     # static validation

# Plan and apply
terraform plan -out=tfplan             # preview and save the plan
terraform apply tfplan                 # apply exactly the saved plan
terraform plan -var-file=prod.tfvars
terraform apply -replace=<addr>        # force re-creation (replaces "taint")
terraform apply -refresh-only          # reconcile state with reality (replaces "refresh")
terraform plan -target=<addr>          # limit scope (exceptional use only)
terraform destroy

# State
terraform state list
terraform state show <addr>
terraform state mv <src> <dst>         # prefer a `moved` block in code
terraform state rm <addr>              # prefer a `removed` block in code
terraform force-unlock <lock-id>

# Import (prefer config-driven `import` blocks, Terraform 1.5+)
terraform import <addr> <id>
terraform plan -generate-config-out=generated.tf

# Inspection
terraform output [-json] [<name>]
terraform console                      # evaluate expressions
terraform graph | dot -Tsvg > graph.svg
terraform providers
terraform test                         # run *.tftest.hcl tests (1.6+)

# Environment variables
export TF_LOG=DEBUG TF_LOG_PATH=tf.log
export TF_VAR_region=us-east-1         # sets var.region
```

## Physics Formulas & Constants

### Fundamental Constants

Values are from the [CODATA 2022 adjustment](https://physics.nist.gov/cuu/Constants/) published by NIST. Since the 2019 SI redefinition, $c$, $h$, $e$, $k_B$ and $N_A$ are exact by definition; as a consequence $\mu_0$ is no longer exactly $4\pi\times10^{-7}$ H/m but a measured quantity (equal to it within about 1 part in $10^{10}$).

| Constant | Symbol | Value | Units | Status |
|----------|--------|-------|-------|--------|
| Speed of light in vacuum | $c$ | $299\,792\,458$ | m/s | exact |
| Planck constant | $h$ | $6.626\,070\,15 \times 10^{-34}$ | J·s | exact |
| Reduced Planck constant | $\hbar = h/2\pi$ | $1.054\,571\,817 \times 10^{-34}$ | J·s | exact (truncated) |
| Elementary charge | $e$ | $1.602\,176\,634 \times 10^{-19}$ | C | exact |
| Boltzmann constant | $k_B$ | $1.380\,649 \times 10^{-23}$ | J/K | exact |
| Avogadro constant | $N_A$ | $6.022\,140\,76 \times 10^{23}$ | mol⁻¹ | exact |
| Gravitational constant | $G$ | $6.674\,30(15) \times 10^{-11}$ | m³·kg⁻¹·s⁻² | measured |
| Electron mass | $m_e$ | $9.109\,383\,7139(28) \times 10^{-31}$ | kg | measured |
| Proton mass | $m_p$ | $1.672\,621\,925\,95(52) \times 10^{-27}$ | kg | measured |
| Neutron mass | $m_n$ | $1.674\,927\,500\,56(85) \times 10^{-27}$ | kg | measured |
| Atomic mass constant | $m_u$ | $1.660\,539\,068\,92(52) \times 10^{-27}$ | kg | measured |
| Fine-structure constant | $\alpha^{-1}$ | $137.035\,999\,177(21)$ | — | measured |
| Vacuum permittivity | $\varepsilon_0$ | $8.854\,187\,8188(14) \times 10^{-12}$ | F/m | measured |
| Vacuum permeability | $\mu_0$ | $1.256\,637\,061\,27(20) \times 10^{-6}$ | N/A² | measured |
| Bohr magneton | $\mu_B$ | $9.274\,010\,0657(29) \times 10^{-24}$ | J/T | measured |
| Bohr radius | $a_0$ | $5.291\,772\,105\,44(82) \times 10^{-11}$ | m | measured |
| Rydberg energy | $R_\infty hc$ | $13.605\,693\,122\,990(15)$ | eV | measured |
| Molar gas constant | $R = N_A k_B$ | $8.314\,462\,618$ | J·mol⁻¹·K⁻¹ | exact (truncated) |
| Faraday constant | $F = N_A e$ | $96\,485.332\,12$ | C/mol | exact (truncated) |
| Wien displacement constant | $b = \lambda_\text{max}T$ | $2.897\,771\,955 \times 10^{-3}$ | m·K | exact (truncated) |
| Stefan–Boltzmann constant | $\sigma$ | $5.670\,374\,419 \times 10^{-8}$ | W·m⁻²·K⁻⁴ | exact (truncated) |

Digits in parentheses are the standard uncertainty in the last digits. Combinations worth remembering: $\hbar c \approx 197.327$ MeV·fm, $k_B \approx 8.617\times10^{-5}$ eV/K, and $k_B T \approx 25.7$ meV at 298 K. The Planck length is $1.616\times10^{-35}$ m, the Planck time $5.391\times10^{-44}$ s, and the Planck mass $2.176\times10^{-8}$ kg.

### Unit Conversions

<figure class="fig fig--wide">
<svg viewBox="0 0 880 300" role="img" aria-label="Aligned logarithmic scales for photon energy, wavelength, frequency and equivalent temperature from 0.1 microelectronvolt to 10 megaelectronvolts, with the bands of the electromagnetic spectrum and typical energies marked">
<rect class="w1" x="20.0" y="30" width="65.6" height="34"/><text class="t2" x="52.8" y="51" text-anchor="middle">radio</text>
<rect class="w3" x="85.6" y="30" width="180.0" height="34"/><text class="t2" x="175.6" y="51" text-anchor="middle">microwave</text>
<rect class="w2" x="265.6" y="30" width="189.3" height="34"/><text class="t2" x="360.2" y="51" text-anchor="middle">infrared</text>
<rect class="w4" x="454.9" y="30" width="14.6" height="34"/><text class="t2" x="462.2" y="51" text-anchor="middle"></text>
<rect class="w5" x="469.5" y="30" width="96.1" height="34"/><text class="t2" x="517.5" y="51" text-anchor="middle">UV</text>
<rect class="w7" x="565.6" y="30" width="174.4" height="34"/><text class="t2" x="652.8" y="51" text-anchor="middle">X-ray</text>
<rect class="w8" x="740.0" y="30" width="120.0" height="34"/><text class="t2" x="800.0" y="51" text-anchor="middle">gamma ray</text>
<text class="t2" x="462.1" y="20" text-anchor="middle">visible</text>
<text class="th" x="20" y="99">Energy</text><path class="axis" d="M20 108H860"/>
<path class="axis" d="M80.0 108v5"/><text class="t2" x="80.0" y="128" text-anchor="middle">1 µeV</text>
<path class="axis" d="M200.0 108v5"/><text class="t2" x="200.0" y="128" text-anchor="middle">100 µeV</text>
<path class="axis" d="M320.0 108v5"/><text class="t2" x="320.0" y="128" text-anchor="middle">10 meV</text>
<path class="axis" d="M440.0 108v5"/><text class="t2" x="440.0" y="128" text-anchor="middle">1 eV</text>
<path class="axis" d="M560.0 108v5"/><text class="t2" x="560.0" y="128" text-anchor="middle">100 eV</text>
<path class="axis" d="M680.0 108v5"/><text class="t2" x="680.0" y="128" text-anchor="middle">10 keV</text>
<path class="axis" d="M800.0 108v5"/><text class="t2" x="800.0" y="128" text-anchor="middle">1 MeV</text>
<text class="th" x="20" y="147">Wavelength hc/E</text><path class="axis" d="M20 156H860"/>
<path class="axis" d="M80.0 156v5"/><text class="t2" x="80.0" y="176" text-anchor="middle">1.24 m</text>
<path class="axis" d="M200.0 156v5"/><text class="t2" x="200.0" y="176" text-anchor="middle">12.4 mm</text>
<path class="axis" d="M320.0 156v5"/><text class="t2" x="320.0" y="176" text-anchor="middle">124 µm</text>
<path class="axis" d="M440.0 156v5"/><text class="t2" x="440.0" y="176" text-anchor="middle">1.24 µm</text>
<path class="axis" d="M560.0 156v5"/><text class="t2" x="560.0" y="176" text-anchor="middle">12.4 nm</text>
<path class="axis" d="M680.0 156v5"/><text class="t2" x="680.0" y="176" text-anchor="middle">124 pm</text>
<path class="axis" d="M800.0 156v5"/><text class="t2" x="800.0" y="176" text-anchor="middle">1.24 pm</text>
<text class="th" x="20" y="195">Frequency E/h</text><path class="axis" d="M20 204H860"/>
<path class="axis" d="M80.0 204v5"/><text class="t2" x="80.0" y="224" text-anchor="middle">242 MHz</text>
<path class="axis" d="M200.0 204v5"/><text class="t2" x="200.0" y="224" text-anchor="middle">24.2 GHz</text>
<path class="axis" d="M320.0 204v5"/><text class="t2" x="320.0" y="224" text-anchor="middle">2.42 THz</text>
<path class="axis" d="M440.0 204v5"/><text class="t2" x="440.0" y="224" text-anchor="middle">242 THz</text>
<path class="axis" d="M560.0 204v5"/><text class="t2" x="560.0" y="224" text-anchor="middle">24.2 PHz</text>
<path class="axis" d="M680.0 204v5"/><text class="t2" x="680.0" y="224" text-anchor="middle">2.42 EHz</text>
<path class="axis" d="M800.0 204v5"/><text class="t2" x="800.0" y="224" text-anchor="middle">242 EHz</text>
<text class="th" x="20" y="243">Temperature E/k</text><path class="axis" d="M20 252H860"/>
<path class="axis" d="M80.0 252v5"/><text class="t2" x="80.0" y="272" text-anchor="middle">11.6 mK</text>
<path class="axis" d="M200.0 252v5"/><text class="t2" x="200.0" y="272" text-anchor="middle">1.16 K</text>
<path class="axis" d="M320.0 252v5"/><text class="t2" x="320.0" y="272" text-anchor="middle">116 K</text>
<path class="axis" d="M440.0 252v5"/><text class="t2" x="440.0" y="272" text-anchor="middle">1.16 × 10⁴ K</text>
<path class="axis" d="M560.0 252v5"/><text class="t2" x="560.0" y="272" text-anchor="middle">1.16 × 10⁶ K</text>
<path class="axis" d="M680.0 252v5"/><text class="t2" x="680.0" y="272" text-anchor="middle">1.16 × 10⁸ K</text>
<path class="axis" d="M800.0 252v5"/><text class="t2" x="800.0" y="272" text-anchor="middle">1.16 × 10¹⁰ K</text>
</svg>
<figcaption>Four rulers for one quantity. Read straight down to convert: a 1 eV photon has a wavelength of 1.24 µm and a frequency of 242 THz, and thermal energy reaches 1 eV at about 11,600 K. That is why room temperature (26 meV) keeps breaking hydrogen bonds (a few tenths of an eV) but not covalent ones (several eV). Band edges, other than the visible range, are conventions.</figcaption>
</figure>

| Quantity | Conversion |
|----------|------------|
| Energy | 1 eV = $1.602\,176\,634 \times 10^{-19}$ J (exact); 1 cal = 4.184 J; 1 kWh = $3.6 \times 10^{6}$ J |
| Length | 1 Å = $10^{-10}$ m = 0.1 nm; 1 fm = $10^{-15}$ m; 1 AU = $1.495\,978\,707 \times 10^{11}$ m (exact); 1 ly ≈ $9.461 \times 10^{15}$ m; 1 pc ≈ $3.086 \times 10^{16}$ m |
| Mass | 1 u ≈ 931.494 MeV/$c^2$; $m_e c^2$ ≈ 0.510 999 MeV; $m_p c^2$ ≈ 938.272 MeV |
| Pressure | 1 atm = 101 325 Pa (exact); 1 bar = $10^{5}$ Pa; 1 torr = 1/760 atm |
| Temperature | $T[\mathrm{K}] = T[^\circ\mathrm{C}] + 273.15$; $T[^\circ\mathrm{F}] = \tfrac{9}{5}T[^\circ\mathrm{C}] + 32$ |
| Photon energy | $E\,[\mathrm{eV}] \approx 1239.84 / \lambda\,[\mathrm{nm}]$ |
| Angle | 1 rad = $180/\pi$ ≈ 57.2958° |

### Classical Mechanics

| Quantity | Equation |
|----------|----------|
| Newton's second law | $\vec{F} = \dfrac{d\vec{p}}{dt} = m\vec{a}$ (constant mass) |
| Newton's third law | $\vec{F}_{12} = -\vec{F}_{21}$ |
| Constant-acceleration kinematics | $v = v_0 + at$, $\;x = x_0 + v_0 t + \tfrac{1}{2}at^2$, $\;v^2 = v_0^2 + 2a(x - x_0)$ |
| Kinetic energy | $K = \tfrac{1}{2}mv^2 = \dfrac{p^2}{2m}$ |
| Potential energy | $U = mgh$ (near surface), $\;U = \tfrac{1}{2}kx^2$ (spring), $\;U = -\dfrac{GMm}{r}$ (gravity) |
| Work–energy theorem | $W = \displaystyle\int \vec{F}\cdot d\vec{r} = \Delta K$ |
| Momentum, angular momentum, torque | $\vec{p} = m\vec{v}$, $\;\vec{L} = \vec{r}\times\vec{p}$, $\;\vec{\tau} = \vec{r}\times\vec{F} = \dfrac{d\vec{L}}{dt}$ |
| Rotational dynamics | $\tau = I\alpha$, $\;K_\text{rot} = \tfrac{1}{2}I\omega^2$, $\;L = I\omega$ |
| Uniform circular motion | $a_c = \dfrac{v^2}{r} = \omega^2 r$ |
| Simple harmonic oscillator | $\omega = \sqrt{k/m}$, $\;T = 2\pi\sqrt{m/k}$; pendulum $T \approx 2\pi\sqrt{L/g}$ |

**Lagrangian and Hamiltonian mechanics**

$$L = T - V, \qquad \frac{d}{dt}\frac{\partial L}{\partial \dot{q}_i} - \frac{\partial L}{\partial q_i} = 0$$

$$H = \sum_i p_i \dot{q}_i - L, \qquad \dot{q}_i = \frac{\partial H}{\partial p_i}, \qquad \dot{p}_i = -\frac{\partial H}{\partial q_i}$$

### Special Relativity

$$\gamma = \frac{1}{\sqrt{1 - v^2/c^2}}, \qquad \Delta t = \gamma\,\Delta\tau, \qquad L = \frac{L_0}{\gamma}$$

$$E^2 = (pc)^2 + (mc^2)^2, \qquad E = \gamma mc^2, \qquad \vec{p} = \gamma m\vec{v}$$

### Quantum Mechanics

$$i\hbar\,\frac{\partial \psi}{\partial t} = \hat{H}\psi, \qquad \hat{H} = -\frac{\hbar^2}{2m}\nabla^2 + V(\vec{r})$$

$$[\hat{x}, \hat{p}] = i\hbar, \qquad \sigma_x\,\sigma_p \geq \frac{\hbar}{2}, \qquad E = h\nu = \hbar\omega, \qquad \lambda = \frac{h}{p}$$

$$|\psi\rangle = \sum_i c_i |i\rangle, \qquad \langle\psi|\psi\rangle = \sum_i |c_i|^2 = 1, \qquad P(\phi) = |\langle\phi|\psi\rangle|^2$$

**Standard solutions**

| System | Energy levels |
|--------|---------------|
| Infinite square well (width $L$) | $E_n = \dfrac{n^2\pi^2\hbar^2}{2mL^2}$, $\;n = 1, 2, \dots$ |
| Harmonic oscillator | $E_n = \hbar\omega\left(n + \tfrac{1}{2}\right)$, $\;n = 0, 1, \dots$ |
| Hydrogen atom (Bohr) | $E_n = -\dfrac{13.6\ \text{eV}}{n^2}$, $\;r_n = n^2 a_0$, $\;a_0 \approx 0.0529$ nm |

### Electromagnetism

**Maxwell's equations** (SI, differential form)

$$\nabla\cdot\vec{E} = \frac{\rho}{\varepsilon_0}, \qquad \nabla\cdot\vec{B} = 0$$

$$\nabla\times\vec{E} = -\frac{\partial \vec{B}}{\partial t}, \qquad \nabla\times\vec{B} = \mu_0\vec{J} + \mu_0\varepsilon_0\frac{\partial \vec{E}}{\partial t}$$

These are Gauss's law, the absence of magnetic monopoles, Faraday's law, and the Ampère–Maxwell law.

**Forces, potentials, and waves**

$$\vec{F} = q(\vec{E} + \vec{v}\times\vec{B}), \qquad \vec{E} = -\nabla\phi - \frac{\partial \vec{A}}{\partial t}, \qquad \vec{B} = \nabla\times\vec{A}$$

$$\nabla^2\vec{E} - \frac{1}{c^2}\frac{\partial^2 \vec{E}}{\partial t^2} = 0, \qquad c = \frac{1}{\sqrt{\mu_0\varepsilon_0}}$$

| Quantity | Equation |
|----------|----------|
| Coulomb's law | $F = \dfrac{1}{4\pi\varepsilon_0}\dfrac{q_1 q_2}{r^2}$ |
| Ohm's law, power | $V = IR$, $\;P = IV = I^2R$ |
| Capacitor, inductor energy | $U_C = \tfrac{1}{2}CV^2$, $\;U_L = \tfrac{1}{2}LI^2$ |
| Energy density of fields | $u = \tfrac{1}{2}\varepsilon_0 E^2 + \dfrac{B^2}{2\mu_0}$ |
| Poynting vector | $\vec{S} = \dfrac{1}{\mu_0}\vec{E}\times\vec{B}$ |

### Thermodynamics and Statistical Mechanics

| Quantity | Equation |
|----------|----------|
| First law | $dU = \delta Q - \delta W$, with $W$ the work done *by* the system |
| Second law | $dS \geq \dfrac{\delta Q}{T}$, with equality for a reversible process |
| Ideal gas | $pV = nRT = Nk_BT$ |
| Boltzmann entropy | $S = k_B \ln \Omega$ |
| Carnot efficiency (the maximum) | $\eta = 1 - \dfrac{T_C}{T_H}$ |
| Black-body radiation | $j = \sigma T^4$, $\;\lambda_\text{max} = b/T$ |
| Equipartition | $\tfrac{1}{2}k_BT$ per quadratic degree of freedom |

$$Z = \sum_i e^{-E_i/k_BT}, \qquad P_i = \frac{e^{-E_i/k_BT}}{Z}, \qquad F = -k_BT\ln Z$$

## Mathematical Reference

### Calculus

**Derivatives**

$$\frac{d}{dx}x^n = nx^{n-1}, \quad \frac{d}{dx}e^x = e^x, \quad \frac{d}{dx}\ln x = \frac{1}{x}, \quad \frac{d}{dx}\sin x = \cos x, \quad \frac{d}{dx}\cos x = -\sin x, \quad \frac{d}{dx}\tan x = \sec^2 x$$

**Rules**

$$\underbrace{(uv)' = u'v + uv'}_{\text{product}}, \quad \underbrace{\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}}_{\text{quotient}}, \quad \underbrace{\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x)}_{\text{chain}}$$

**Integrals**

$$\int x^n\,dx = \frac{x^{n+1}}{n+1} + C \;\; (n \neq -1), \quad \int \frac{dx}{x} = \ln|x| + C, \quad \int e^{ax}\,dx = \frac{e^{ax}}{a} + C$$

$$\int \sin x\,dx = -\cos x + C, \quad \int \cos x\,dx = \sin x + C, \quad \int u\,dv = uv - \int v\,du$$

$$\int_{-\infty}^{\infty} e^{-ax^2}\,dx = \sqrt{\frac{\pi}{a}} \quad (a > 0)$$

**Taylor series**

$$f(x) = \sum_{n=0}^{\infty} \frac{f^{(n)}(a)}{n!}(x-a)^n, \qquad e^{x} = \sum_{n=0}^{\infty}\frac{x^n}{n!}, \qquad e^{i\theta} = \cos\theta + i\sin\theta$$

### Linear Algebra

$$(AB)_{ij} = \sum_k A_{ik}B_{kj}, \qquad (AB)^\mathsf{T} = B^\mathsf{T}A^\mathsf{T}, \qquad (AB)^{-1} = B^{-1}A^{-1}$$

$$\det\begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc, \qquad \begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$$

$$\det\begin{pmatrix} a & b & c \\ d & e & f \\ g & h & i \end{pmatrix} = a(ei - fh) - b(di - fg) + c(dh - eg)$$

$$A\vec{v} = \lambda\vec{v} \;\Leftrightarrow\; \det(A - \lambda I) = 0, \qquad \operatorname{tr}(A) = \sum_i \lambda_i, \qquad \det(A) = \prod_i \lambda_i$$

| Matrix type | Defining property |
|-------------|-------------------|
| Symmetric (real) | $A^\mathsf{T} = A$ (real eigenvalues, orthogonal eigenvectors) |
| Orthogonal | $Q^\mathsf{T}Q = QQ^\mathsf{T} = I$ |
| Hermitian | $A^\dagger = A$ |
| Unitary | $U^\dagger U = UU^\dagger = I$ |
| Positive definite | $\vec{x}^\mathsf{T}A\vec{x} > 0$ for all $\vec{x} \neq 0$ |
| SVD (any $m \times n$) | $A = U\Sigma V^\dagger$ |

### Probability and Statistics

| Quantity | Equation |
|----------|----------|
| Bayes' theorem | $P(A \mid B) = \dfrac{P(B \mid A)\,P(A)}{P(B)}$ |
| Expectation, variance | $E[X] = \sum_x x\,p(x)$, $\;\operatorname{Var}(X) = E[X^2] - E[X]^2$ |
| Normal density | $f(x) = \dfrac{1}{\sigma\sqrt{2\pi}}\,e^{-(x-\mu)^2/2\sigma^2}$ |
| Binomial | $P(k) = \binom{n}{k}p^k(1-p)^{n-k}$, mean $np$, variance $np(1-p)$ |
| Poisson | $P(k) = \dfrac{\lambda^k e^{-\lambda}}{k!}$, mean and variance $\lambda$ |
| Standard error of the mean | $\sigma / \sqrt{n}$ |

## Algorithms & Data Structures

### Big O Complexity Reference

<figure class="fig">
<svg viewBox="0 -22 720 412" role="img" aria-label="Operations against input size on logarithmic axes for constant, logarithmic, linear, n log n, quadratic, cubic and exponential growth, with horizontal lines at one second and one hour for a machine doing a billion simple operations per second">
<path class="grid" d="M66.0 20V330"/><text class="t2" x="66.0" y="350" text-anchor="middle">1</text>
<path class="grid" d="M155.0 20V330"/><text class="t2" x="155.0" y="350" text-anchor="middle">10</text>
<path class="grid" d="M244.0 20V330"/><text class="t2" x="244.0" y="350" text-anchor="middle">100</text>
<path class="grid" d="M333.0 20V330"/><text class="t2" x="333.0" y="350" text-anchor="middle">1000</text>
<path class="grid" d="M422.0 20V330"/><text class="t2" x="422.0" y="350" text-anchor="middle">10⁴</text>
<path class="grid" d="M511.0 20V330"/><text class="t2" x="511.0" y="350" text-anchor="middle">10⁵</text>
<path class="grid" d="M600.0 20V330"/><text class="t2" x="600.0" y="350" text-anchor="middle">10⁶</text>
<path class="grid" d="M66 330.0H600"/><text class="t2" x="58" y="334.0" text-anchor="end">1</text>
<path class="grid" d="M66 252.5H600"/><text class="t2" x="58" y="256.5" text-anchor="end">10³</text>
<path class="grid" d="M66 175.0H600"/><text class="t2" x="58" y="179.0" text-anchor="end">10⁶</text>
<path class="grid" d="M66 97.5H600"/><text class="t2" x="58" y="101.5" text-anchor="end">10⁹</text>
<path class="grid" d="M66 20.0H600"/><text class="t2" x="58" y="24.0" text-anchor="end">10¹²</text>
<path class="axis" d="M66 20V330H600"/><text class="t2" x="333.0" y="374" text-anchor="middle">Input size n</text>
<path class="s1" d="M66.0 330.0L67.8 330.0L69.6 330.0L71.3 330.0L73.1 330.0L74.9 330.0L76.7 330.0L78.5 330.0L80.2 330.0L82.0 330.0L83.8 330.0L85.6 330.0L87.4 330.0L89.1 330.0L90.9 330.0L92.7 330.0L94.5 329.3L96.3 328.6L98.0 328.0L99.8 327.4L101.6 326.8L103.4 326.3L105.2 325.7L106.9 325.2L108.7 324.8L110.5 324.3L112.3 323.9L114.1 323.4L115.8 323.0L117.6 322.6L119.4 322.3L121.2 321.9L123.0 321.5L124.7 321.2L126.5 320.9L128.3 320.5L130.1 320.2L131.9 319.9L133.6 319.6L135.4 319.3L137.2 319.0L139.0 318.8L140.8 318.5L142.5 318.2L144.3 318.0L146.1 317.7L147.9 317.5L149.7 317.2L151.4 317.0L153.2 316.8L155.0 316.5L156.8 316.3L158.6 316.1L160.3 315.9L162.1 315.7L163.9 315.5L165.7 315.3L167.5 315.1L169.2 314.9L171.0 314.7L172.8 314.5L174.6 314.3L176.4 314.1L178.1 313.9L179.9 313.8L181.7 313.6L183.5 313.4L185.3 313.2L187.0 313.1L188.8 312.9L190.6 312.8L192.4 312.6L194.2 312.4L195.9 312.3L197.7 312.1L199.5 312.0L201.3 311.8L203.1 311.7L204.8 311.5L206.6 311.4L208.4 311.3L210.2 311.1L212.0 311.0L213.7 310.8L215.5 310.7L217.3 310.6L219.1 310.4L220.9 310.3L222.6 310.2L224.4 310.1L226.2 309.9L228.0 309.8L229.8 309.7L231.5 309.6L233.3 309.4L235.1 309.3L236.9 309.2L238.7 309.1L240.4 309.0L242.2 308.9L244.0 308.8L245.8 308.6L247.6 308.5L249.3 308.4L251.1 308.3L252.9 308.2L254.7 308.1L256.5 308.0L258.2 307.9L260.0 307.8L261.8 307.7L263.6 307.6L265.4 307.5L267.1 307.4L268.9 307.3L270.7 307.2L272.5 307.1L274.3 307.0L276.0 306.9L277.8 306.8L279.6 306.7L281.4 306.6L283.2 306.5L284.9 306.4L286.7 306.3L288.5 306.3L290.3 306.2L292.1 306.1L293.8 306.0L295.6 305.9L297.4 305.8L299.2 305.7L301.0 305.6L302.7 305.6L304.5 305.5L306.3 305.4L308.1 305.3L309.9 305.2L311.6 305.1L313.4 305.1L315.2 305.0L317.0 304.9L318.8 304.8L320.5 304.7L322.3 304.7L324.1 304.6L325.9 304.5L327.7 304.4L329.4 304.4L331.2 304.3L333.0 304.2L334.8 304.1L336.6 304.1L338.3 304.0L340.1 303.9L341.9 303.8L343.7 303.8L345.5 303.7L347.2 303.6L349.0 303.6L350.8 303.5L352.6 303.4L354.4 303.3L356.1 303.3L357.9 303.2L359.7 303.1L361.5 303.1L363.3 303.0L365.0 302.9L366.8 302.9L368.6 302.8L370.4 302.7L372.2 302.7L373.9 302.6L375.7 302.5L377.5 302.5L379.3 302.4L381.1 302.3L382.8 302.3L384.6 302.2L386.4 302.2L388.2 302.1L390.0 302.0L391.7 302.0L393.5 301.9L395.3 301.9L397.1 301.8L398.9 301.7L400.6 301.7L402.4 301.6L404.2 301.6L406.0 301.5L407.8 301.4L409.5 301.4L411.3 301.3L413.1 301.3L414.9 301.2L416.7 301.1L418.4 301.1L420.2 301.0L422.0 301.0L423.8 300.9L425.6 300.9L427.3 300.8L429.1 300.8L430.9 300.7L432.7 300.6L434.5 300.6L436.2 300.5L438.0 300.5L439.8 300.4L441.6 300.4L443.4 300.3L445.1 300.3L446.9 300.2L448.7 300.2L450.5 300.1L452.3 300.1L454.0 300.0L455.8 300.0L457.6 299.9L459.4 299.9L461.2 299.8L462.9 299.8L464.7 299.7L466.5 299.7L468.3 299.6L470.1 299.6L471.8 299.5L473.6 299.5L475.4 299.4L477.2 299.4L479.0 299.3L480.7 299.3L482.5 299.2L484.3 299.2L486.1 299.1L487.9 299.1L489.6 299.0L491.4 299.0L493.2 298.9L495.0 298.9L496.8 298.8L498.5 298.8L500.3 298.7L502.1 298.7L503.9 298.7L505.7 298.6L507.4 298.6L509.2 298.5L511.0 298.5L512.8 298.4L514.6 298.4L516.3 298.3L518.1 298.3L519.9 298.3L521.7 298.2L523.5 298.2L525.2 298.1L527.0 298.1L528.8 298.0L530.6 298.0L532.4 297.9L534.1 297.9L535.9 297.9L537.7 297.8L539.5 297.8L541.3 297.7L543.0 297.7L544.8 297.7L546.6 297.6L548.4 297.6L550.2 297.5L551.9 297.5L553.7 297.4L555.5 297.4L557.3 297.4L559.1 297.3L560.8 297.3L562.6 297.2L564.4 297.2L566.2 297.2L568.0 297.1L569.7 297.1L571.5 297.0L573.3 297.0L575.1 297.0L576.9 296.9L578.6 296.9L580.4 296.8L582.2 296.8L584.0 296.8L585.8 296.7L587.5 296.7L589.3 296.7L591.1 296.6L592.9 296.6L594.7 296.5L596.4 296.5L598.2 296.5L600.0 296.4"/>
<text class="th" x="608.0" y="301.4">log n</text>
<path class="s3" d="M66.0 330.0L67.8 329.5L69.6 329.0L71.3 328.4L73.1 327.9L74.9 327.4L76.7 326.9L78.5 326.4L80.2 325.9L82.0 325.4L83.8 324.8L85.6 324.3L87.4 323.8L89.1 323.3L90.9 322.8L92.7 322.2L94.5 321.7L96.3 321.2L98.0 320.7L99.8 320.2L101.6 319.7L103.4 319.1L105.2 318.6L106.9 318.1L108.7 317.6L110.5 317.1L112.3 316.6L114.1 316.1L115.8 315.5L117.6 315.0L119.4 314.5L121.2 314.0L123.0 313.5L124.7 312.9L126.5 312.4L128.3 311.9L130.1 311.4L131.9 310.9L133.6 310.4L135.4 309.9L137.2 309.3L139.0 308.8L140.8 308.3L142.5 307.8L144.3 307.3L146.1 306.8L147.9 306.2L149.7 305.7L151.4 305.2L153.2 304.7L155.0 304.2L156.8 303.6L158.6 303.1L160.3 302.6L162.1 302.1L163.9 301.6L165.7 301.1L167.5 300.6L169.2 300.0L171.0 299.5L172.8 299.0L174.6 298.5L176.4 298.0L178.1 297.4L179.9 296.9L181.7 296.4L183.5 295.9L185.3 295.4L187.0 294.9L188.8 294.4L190.6 293.8L192.4 293.3L194.2 292.8L195.9 292.3L197.7 291.8L199.5 291.2L201.3 290.7L203.1 290.2L204.8 289.7L206.6 289.2L208.4 288.7L210.2 288.1L212.0 287.6L213.7 287.1L215.5 286.6L217.3 286.1L219.1 285.6L220.9 285.1L222.6 284.5L224.4 284.0L226.2 283.5L228.0 283.0L229.8 282.5L231.5 281.9L233.3 281.4L235.1 280.9L236.9 280.4L238.7 279.9L240.4 279.4L242.2 278.9L244.0 278.3L245.8 277.8L247.6 277.3L249.3 276.8L251.1 276.3L252.9 275.8L254.7 275.2L256.5 274.7L258.2 274.2L260.0 273.7L261.8 273.2L263.6 272.6L265.4 272.1L267.1 271.6L268.9 271.1L270.7 270.6L272.5 270.1L274.3 269.6L276.0 269.0L277.8 268.5L279.6 268.0L281.4 267.5L283.2 267.0L284.9 266.4L286.7 265.9L288.5 265.4L290.3 264.9L292.1 264.4L293.8 263.9L295.6 263.4L297.4 262.8L299.2 262.3L301.0 261.8L302.7 261.3L304.5 260.8L306.3 260.2L308.1 259.7L309.9 259.2L311.6 258.7L313.4 258.2L315.2 257.7L317.0 257.1L318.8 256.6L320.5 256.1L322.3 255.6L324.1 255.1L325.9 254.6L327.7 254.1L329.4 253.5L331.2 253.0L333.0 252.5L334.8 252.0L336.6 251.5L338.3 250.9L340.1 250.4L341.9 249.9L343.7 249.4L345.5 248.9L347.2 248.4L349.0 247.8L350.8 247.3L352.6 246.8L354.4 246.3L356.1 245.8L357.9 245.3L359.7 244.8L361.5 244.2L363.3 243.7L365.0 243.2L366.8 242.7L368.6 242.2L370.4 241.7L372.2 241.1L373.9 240.6L375.7 240.1L377.5 239.6L379.3 239.1L381.1 238.6L382.8 238.0L384.6 237.5L386.4 237.0L388.2 236.5L390.0 236.0L391.7 235.4L393.5 234.9L395.3 234.4L397.1 233.9L398.9 233.4L400.6 232.9L402.4 232.3L404.2 231.8L406.0 231.3L407.8 230.8L409.5 230.3L411.3 229.8L413.1 229.2L414.9 228.7L416.7 228.2L418.4 227.7L420.2 227.2L422.0 226.7L423.8 226.2L425.6 225.6L427.3 225.1L429.1 224.6L430.9 224.1L432.7 223.6L434.5 223.1L436.2 222.5L438.0 222.0L439.8 221.5L441.6 221.0L443.4 220.5L445.1 219.9L446.9 219.4L448.7 218.9L450.5 218.4L452.3 217.9L454.0 217.4L455.8 216.9L457.6 216.3L459.4 215.8L461.2 215.3L462.9 214.8L464.7 214.3L466.5 213.8L468.3 213.2L470.1 212.7L471.8 212.2L473.6 211.7L475.4 211.2L477.2 210.6L479.0 210.1L480.7 209.6L482.5 209.1L484.3 208.6L486.1 208.1L487.9 207.6L489.6 207.0L491.4 206.5L493.2 206.0L495.0 205.5L496.8 205.0L498.5 204.4L500.3 203.9L502.1 203.4L503.9 202.9L505.7 202.4L507.4 201.9L509.2 201.3L511.0 200.8L512.8 200.3L514.6 199.8L516.3 199.3L518.1 198.8L519.9 198.2L521.7 197.7L523.5 197.2L525.2 196.7L527.0 196.2L528.8 195.7L530.6 195.2L532.4 194.6L534.1 194.1L535.9 193.6L537.7 193.1L539.5 192.6L541.3 192.1L543.0 191.5L544.8 191.0L546.6 190.5L548.4 190.0L550.2 189.5L551.9 188.9L553.7 188.4L555.5 187.9L557.3 187.4L559.1 186.9L560.8 186.4L562.6 185.8L564.4 185.3L566.2 184.8L568.0 184.3L569.7 183.8L571.5 183.3L573.3 182.8L575.1 182.2L576.9 181.7L578.6 181.2L580.4 180.7L582.2 180.2L584.0 179.6L585.8 179.1L587.5 178.6L589.3 178.1L591.1 177.6L592.9 177.1L594.7 176.5L596.4 176.0L598.2 175.5L600.0 175.0"/>
<text class="th" x="608.0" y="185.0">n</text>
<path class="s7" d="M66.0 330.0L67.8 329.5L69.6 329.0L71.3 328.4L73.1 327.9L74.9 327.4L76.7 326.9L78.5 326.4L80.2 325.9L82.0 325.4L83.8 324.8L85.6 324.3L87.4 323.8L89.1 323.3L90.9 322.8L92.7 322.2L94.5 321.0L96.3 319.9L98.0 318.7L99.8 317.6L101.6 316.5L103.4 315.4L105.2 314.4L106.9 313.4L108.7 312.4L110.5 311.4L112.3 310.4L114.1 309.5L115.8 308.6L117.6 307.7L119.4 306.8L121.2 305.9L123.0 305.0L124.7 304.1L126.5 303.3L128.3 302.4L130.1 301.6L131.9 300.8L133.6 300.0L135.4 299.2L137.2 298.4L139.0 297.6L140.8 296.8L142.5 296.0L144.3 295.2L146.1 294.5L147.9 293.7L149.7 292.9L151.4 292.2L153.2 291.4L155.0 290.7L156.8 290.0L158.6 289.2L160.3 288.5L162.1 287.8L163.9 287.0L165.7 286.3L167.5 285.6L169.2 284.9L171.0 284.2L172.8 283.5L174.6 282.8L176.4 282.1L178.1 281.4L179.9 280.7L181.7 280.0L183.5 279.3L185.3 278.6L187.0 277.9L188.8 277.3L190.6 276.6L192.4 275.9L194.2 275.2L195.9 274.6L197.7 273.9L199.5 273.2L201.3 272.6L203.1 271.9L204.8 271.2L206.6 270.6L208.4 269.9L210.2 269.3L212.0 268.6L213.7 268.0L215.5 267.3L217.3 266.7L219.1 266.0L220.9 265.4L222.6 264.7L224.4 264.1L226.2 263.4L228.0 262.8L229.8 262.2L231.5 261.5L233.3 260.9L235.1 260.2L236.9 259.6L238.7 259.0L240.4 258.3L242.2 257.7L244.0 257.1L245.8 256.5L247.6 255.8L249.3 255.2L251.1 254.6L252.9 254.0L254.7 253.3L256.5 252.7L258.2 252.1L260.0 251.5L261.8 250.9L263.6 250.2L265.4 249.6L267.1 249.0L268.9 248.4L270.7 247.8L272.5 247.2L274.3 246.5L276.0 245.9L277.8 245.3L279.6 244.7L281.4 244.1L283.2 243.5L284.9 242.9L286.7 242.3L288.5 241.7L290.3 241.1L292.1 240.5L293.8 239.9L295.6 239.2L297.4 238.6L299.2 238.0L301.0 237.4L302.7 236.8L304.5 236.2L306.3 235.6L308.1 235.0L309.9 234.4L311.6 233.8L313.4 233.2L315.2 232.6L317.0 232.0L318.8 231.5L320.5 230.9L322.3 230.3L324.1 229.7L325.9 229.1L327.7 228.5L329.4 227.9L331.2 227.3L333.0 226.7L334.8 226.1L336.6 225.5L338.3 224.9L340.1 224.3L341.9 223.8L343.7 223.2L345.5 222.6L347.2 222.0L349.0 221.4L350.8 220.8L352.6 220.2L354.4 219.6L356.1 219.1L357.9 218.5L359.7 217.9L361.5 217.3L363.3 216.7L365.0 216.1L366.8 215.6L368.6 215.0L370.4 214.4L372.2 213.8L373.9 213.2L375.7 212.6L377.5 212.1L379.3 211.5L381.1 210.9L382.8 210.3L384.6 209.7L386.4 209.2L388.2 208.6L390.0 208.0L391.7 207.4L393.5 206.8L395.3 206.3L397.1 205.7L398.9 205.1L400.6 204.5L402.4 204.0L404.2 203.4L406.0 202.8L407.8 202.2L409.5 201.7L411.3 201.1L413.1 200.5L414.9 199.9L416.7 199.4L418.4 198.8L420.2 198.2L422.0 197.6L423.8 197.1L425.6 196.5L427.3 195.9L429.1 195.4L430.9 194.8L432.7 194.2L434.5 193.6L436.2 193.1L438.0 192.5L439.8 191.9L441.6 191.4L443.4 190.8L445.1 190.2L446.9 189.7L448.7 189.1L450.5 188.5L452.3 187.9L454.0 187.4L455.8 186.8L457.6 186.2L459.4 185.7L461.2 185.1L462.9 184.5L464.7 184.0L466.5 183.4L468.3 182.8L470.1 182.3L471.8 181.7L473.6 181.1L475.4 180.6L477.2 180.0L479.0 179.4L480.7 178.9L482.5 178.3L484.3 177.8L486.1 177.2L487.9 176.6L489.6 176.1L491.4 175.5L493.2 174.9L495.0 174.4L496.8 173.8L498.5 173.2L500.3 172.7L502.1 172.1L503.9 171.6L505.7 171.0L507.4 170.4L509.2 169.9L511.0 169.3L512.8 168.7L514.6 168.2L516.3 167.6L518.1 167.1L519.9 166.5L521.7 165.9L523.5 165.4L525.2 164.8L527.0 164.3L528.8 163.7L530.6 163.1L532.4 162.6L534.1 162.0L535.9 161.5L537.7 160.9L539.5 160.3L541.3 159.8L543.0 159.2L544.8 158.7L546.6 158.1L548.4 157.6L550.2 157.0L551.9 156.4L553.7 155.9L555.5 155.3L557.3 154.8L559.1 154.2L560.8 153.6L562.6 153.1L564.4 152.5L566.2 152.0L568.0 151.4L569.7 150.9L571.5 150.3L573.3 149.8L575.1 149.2L576.9 148.6L578.6 148.1L580.4 147.5L582.2 147.0L584.0 146.4L585.8 145.9L587.5 145.3L589.3 144.8L591.1 144.2L592.9 143.6L594.7 143.1L596.4 142.5L598.2 142.0L600.0 141.4"/>
<text class="th" x="608.0" y="141.4">n log n</text>
<path class="s4" d="M66.0 330.0L67.8 329.0L69.6 327.9L71.3 326.9L73.1 325.9L74.9 324.8L76.7 323.8L78.5 322.8L80.2 321.7L82.0 320.7L83.8 319.7L85.6 318.6L87.4 317.6L89.1 316.6L90.9 315.5L92.7 314.5L94.5 313.5L96.3 312.4L98.0 311.4L99.8 310.4L101.6 309.3L103.4 308.3L105.2 307.3L106.9 306.2L108.7 305.2L110.5 304.2L112.3 303.1L114.1 302.1L115.8 301.1L117.6 300.0L119.4 299.0L121.2 298.0L123.0 296.9L124.7 295.9L126.5 294.9L128.3 293.8L130.1 292.8L131.9 291.8L133.6 290.7L135.4 289.7L137.2 288.7L139.0 287.6L140.8 286.6L142.5 285.6L144.3 284.5L146.1 283.5L147.9 282.5L149.7 281.4L151.4 280.4L153.2 279.4L155.0 278.3L156.8 277.3L158.6 276.3L160.3 275.2L162.1 274.2L163.9 273.2L165.7 272.1L167.5 271.1L169.2 270.1L171.0 269.0L172.8 268.0L174.6 267.0L176.4 265.9L178.1 264.9L179.9 263.9L181.7 262.8L183.5 261.8L185.3 260.8L187.0 259.7L188.8 258.7L190.6 257.7L192.4 256.6L194.2 255.6L195.9 254.6L197.7 253.5L199.5 252.5L201.3 251.5L203.1 250.4L204.8 249.4L206.6 248.4L208.4 247.3L210.2 246.3L212.0 245.3L213.7 244.2L215.5 243.2L217.3 242.2L219.1 241.1L220.9 240.1L222.6 239.1L224.4 238.0L226.2 237.0L228.0 236.0L229.8 234.9L231.5 233.9L233.3 232.9L235.1 231.8L236.9 230.8L238.7 229.8L240.4 228.7L242.2 227.7L244.0 226.7L245.8 225.6L247.6 224.6L249.3 223.6L251.1 222.5L252.9 221.5L254.7 220.5L256.5 219.4L258.2 218.4L260.0 217.4L261.8 216.3L263.6 215.3L265.4 214.3L267.1 213.2L268.9 212.2L270.7 211.2L272.5 210.1L274.3 209.1L276.0 208.1L277.8 207.0L279.6 206.0L281.4 205.0L283.2 203.9L284.9 202.9L286.7 201.9L288.5 200.8L290.3 199.8L292.1 198.8L293.8 197.7L295.6 196.7L297.4 195.7L299.2 194.6L301.0 193.6L302.7 192.6L304.5 191.5L306.3 190.5L308.1 189.5L309.9 188.4L311.6 187.4L313.4 186.4L315.2 185.3L317.0 184.3L318.8 183.3L320.5 182.2L322.3 181.2L324.1 180.2L325.9 179.1L327.7 178.1L329.4 177.1L331.2 176.0L333.0 175.0L334.8 174.0L336.6 172.9L338.3 171.9L340.1 170.9L341.9 169.8L343.7 168.8L345.5 167.8L347.2 166.7L349.0 165.7L350.8 164.7L352.6 163.6L354.4 162.6L356.1 161.6L357.9 160.5L359.7 159.5L361.5 158.5L363.3 157.4L365.0 156.4L366.8 155.4L368.6 154.3L370.4 153.3L372.2 152.3L373.9 151.2L375.7 150.2L377.5 149.2L379.3 148.1L381.1 147.1L382.8 146.1L384.6 145.0L386.4 144.0L388.2 143.0L390.0 141.9L391.7 140.9L393.5 139.9L395.3 138.8L397.1 137.8L398.9 136.8L400.6 135.7L402.4 134.7L404.2 133.7L406.0 132.6L407.8 131.6L409.5 130.6L411.3 129.5L413.1 128.5L414.9 127.5L416.7 126.4L418.4 125.4L420.2 124.4L422.0 123.3L423.8 122.3L425.6 121.3L427.3 120.2L429.1 119.2L430.9 118.2L432.7 117.1L434.5 116.1L436.2 115.1L438.0 114.0L439.8 113.0L441.6 112.0L443.4 110.9L445.1 109.9L446.9 108.9L448.7 107.8L450.5 106.8L452.3 105.8L454.0 104.7L455.8 103.7L457.6 102.7L459.4 101.6L461.2 100.6L462.9 99.6L464.7 98.5L466.5 97.5L468.3 96.5L470.1 95.4L471.8 94.4L473.6 93.4L475.4 92.3L477.2 91.3L479.0 90.3L480.7 89.2L482.5 88.2L484.3 87.2L486.1 86.1L487.9 85.1L489.6 84.1L491.4 83.0L493.2 82.0L495.0 81.0L496.8 79.9L498.5 78.9L500.3 77.9L502.1 76.8L503.9 75.8L505.7 74.8L507.4 73.7L509.2 72.7L511.0 71.7L512.8 70.6L514.6 69.6L516.3 68.6L518.1 67.5L519.9 66.5L521.7 65.5L523.5 64.4L525.2 63.4L527.0 62.4L528.8 61.3L530.6 60.3L532.4 59.3L534.1 58.2L535.9 57.2L537.7 56.2L539.5 55.1L541.3 54.1L543.0 53.1L544.8 52.0L546.6 51.0L548.4 50.0L550.2 48.9L551.9 47.9L553.7 46.9L555.5 45.8L557.3 44.8L559.1 43.8L560.8 42.7L562.6 41.7L564.4 40.7L566.2 39.6L568.0 38.6L569.7 37.6L571.5 36.5L573.3 35.5L575.1 34.5L576.9 33.4L578.6 32.4L580.4 31.4L582.2 30.3L584.0 29.3L585.8 28.3L587.5 27.2L589.3 26.2L591.1 25.2L592.9 24.1L594.7 23.1L596.4 22.1L598.2 21.0L600.0 20.0"/>
<text class="th" x="608.0" y="34.0">n²</text>
<path class="s2" d="M66.0 330.0L67.8 328.4L69.6 326.9L71.3 325.4L73.1 323.8L74.9 322.2L76.7 320.7L78.5 319.1L80.2 317.6L82.0 316.1L83.8 314.5L85.6 312.9L87.4 311.4L89.1 309.9L90.9 308.3L92.7 306.8L94.5 305.2L96.3 303.6L98.0 302.1L99.8 300.6L101.6 299.0L103.4 297.4L105.2 295.9L106.9 294.4L108.7 292.8L110.5 291.2L112.3 289.7L114.1 288.1L115.8 286.6L117.6 285.1L119.4 283.5L121.2 281.9L123.0 280.4L124.7 278.9L126.5 277.3L128.3 275.8L130.1 274.2L131.9 272.6L133.6 271.1L135.4 269.6L137.2 268.0L139.0 266.4L140.8 264.9L142.5 263.4L144.3 261.8L146.1 260.2L147.9 258.7L149.7 257.1L151.4 255.6L153.2 254.1L155.0 252.5L156.8 250.9L158.6 249.4L160.3 247.8L162.1 246.3L163.9 244.8L165.7 243.2L167.5 241.7L169.2 240.1L171.0 238.6L172.8 237.0L174.6 235.4L176.4 233.9L178.1 232.3L179.9 230.8L181.7 229.2L183.5 227.7L185.3 226.1L187.0 224.6L188.8 223.1L190.6 221.5L192.4 219.9L194.2 218.4L195.9 216.9L197.7 215.3L199.5 213.8L201.3 212.2L203.1 210.6L204.8 209.1L206.6 207.6L208.4 206.0L210.2 204.4L212.0 202.9L213.7 201.3L215.5 199.8L217.3 198.2L219.1 196.7L220.9 195.2L222.6 193.6L224.4 192.1L226.2 190.5L228.0 188.9L229.8 187.4L231.5 185.8L233.3 184.3L235.1 182.8L236.9 181.2L238.7 179.6L240.4 178.1L242.2 176.6L244.0 175.0L245.8 173.4L247.6 171.9L249.3 170.3L251.1 168.8L252.9 167.2L254.7 165.7L256.5 164.1L258.2 162.6L260.0 161.0L261.8 159.5L263.6 157.9L265.4 156.4L267.1 154.9L268.9 153.3L270.7 151.8L272.5 150.2L274.3 148.7L276.0 147.1L277.8 145.6L279.6 144.0L281.4 142.5L283.2 140.9L284.9 139.3L286.7 137.8L288.5 136.2L290.3 134.7L292.1 133.2L293.8 131.6L295.6 130.0L297.4 128.5L299.2 126.9L301.0 125.4L302.7 123.8L304.5 122.3L306.3 120.8L308.1 119.2L309.9 117.6L311.6 116.1L313.4 114.6L315.2 113.0L317.0 111.5L318.8 109.9L320.5 108.4L322.3 106.8L324.1 105.2L325.9 103.7L327.7 102.2L329.4 100.6L331.2 99.1L333.0 97.5L334.8 95.9L336.6 94.4L338.3 92.8L340.1 91.3L341.9 89.8L343.7 88.2L345.5 86.6L347.2 85.1L349.0 83.5L350.8 82.0L352.6 80.4L354.4 78.9L356.1 77.4L357.9 75.8L359.7 74.2L361.5 72.7L363.3 71.2L365.0 69.6L366.8 68.0L368.6 66.5L370.4 64.9L372.2 63.4L373.9 61.8L375.7 60.3L377.5 58.8L379.3 57.2L381.1 55.6L382.8 54.1L384.6 52.6L386.4 51.0L388.2 49.5L390.0 47.9L391.7 46.3L393.5 44.8L395.3 43.2L397.1 41.7L398.9 40.1L400.6 38.6L402.4 37.1L404.2 35.5L406.0 33.9L407.8 32.4L409.5 30.9L411.3 29.3L413.1 27.8L414.9 26.2L416.7 24.6L418.4 23.1L420.2 21.6L422.0 20.0L422.0 20.0"/>
<text class="th" x="430.0" y="40.0">n³</text>
<path class="s8" d="M66.0 322.2L67.8 321.9L69.6 321.5L71.3 321.1L73.1 320.7L74.9 320.2L76.7 319.7L78.5 319.3L80.2 318.8L82.0 318.2L83.8 317.7L85.6 317.1L87.4 316.5L89.1 315.8L90.9 315.2L92.7 314.5L94.5 313.8L96.3 313.0L98.0 312.2L99.8 311.3L101.6 310.5L103.4 309.5L105.2 308.6L106.9 307.6L108.7 306.5L110.5 305.4L112.3 304.2L114.1 303.0L115.8 301.8L117.6 300.4L119.4 299.0L121.2 297.6L123.0 296.1L124.7 294.5L126.5 292.8L128.3 291.0L130.1 289.2L131.9 287.3L133.6 285.3L135.4 283.1L137.2 280.9L139.0 278.6L140.8 276.2L142.5 273.7L144.3 271.0L146.1 268.2L147.9 265.3L149.7 262.3L151.4 259.1L153.2 255.7L155.0 252.2L156.8 248.6L158.6 244.7L160.3 240.7L162.1 236.5L163.9 232.1L165.7 227.5L167.5 222.7L169.2 217.6L171.0 212.3L172.8 206.7L174.6 200.9L176.4 194.9L178.1 188.5L179.9 181.8L181.7 174.8L183.5 167.5L185.3 159.9L187.0 151.8L188.8 143.5L190.6 134.7L192.4 125.5L194.2 115.8L195.9 105.7L197.7 95.2L199.5 84.1L201.3 72.5L203.1 60.4L204.8 47.6L206.6 34.3L208.4 20.4L208.5 20.0"/>
<text class="th" x="216.5" y="40.0">2ⁿ</text>
<path class="edge dash" d="M66 97.5H600"/><text class="t2" x="608" y="101.5">1 second at 10⁹ ops/s</text>
<text class="t2" x="20" y="-6">Operations (log scale)</text></svg>
<figcaption>Operation counts, constant factors ignored, against a budget of one second at a billion simple operations. Quadratic algorithms use it up near n = 30,000, cubic ones at 1,000, and 2ⁿ at 30. The n log n curve stays close to linear throughout.</figcaption>
</figure>

**Sorting**

| Algorithm | Best | Average | Worst | Extra space | Stable |
|-----------|------|---------|-------|-------------|--------|
| Insertion sort | $O(n)$ | $O(n^2)$ | $O(n^2)$ | $O(1)$ | yes |
| Selection sort | $O(n^2)$ | $O(n^2)$ | $O(n^2)$ | $O(1)$ | no |
| Bubble sort | $O(n)$ | $O(n^2)$ | $O(n^2)$ | $O(1)$ | yes |
| Merge sort | $O(n \log n)$ | $O(n \log n)$ | $O(n \log n)$ | $O(n)$ | yes |
| Quicksort | $O(n \log n)$ | $O(n \log n)$ | $O(n^2)$ | $O(\log n)$ | no |
| Heapsort | $O(n \log n)$ | $O(n \log n)$ | $O(n \log n)$ | $O(1)$ | no |
| Timsort (Python, Java objects) | $O(n)$ | $O(n \log n)$ | $O(n \log n)$ | $O(n)$ | yes |
| Counting sort | $O(n + k)$ | $O(n + k)$ | $O(n + k)$ | $O(n + k)$ | yes |
| Radix sort (LSD) | $O(d(n + k))$ | $O(d(n + k))$ | $O(d(n + k))$ | $O(n + k)$ | yes |

Comparison sorts cannot beat $\Omega(n \log n)$ in the worst case; counting and radix sort avoid the bound because they never compare: they need keys from a range of size $k$, or $d$ digits each with $k$ values.

**Data structures** (average case; worst case in parentheses where it differs)

| Structure | Access | Search | Insert | Delete | Notes |
|-----------|--------|--------|--------|--------|-------|
| Dynamic array | $O(1)$ | $O(n)$ | $O(1)$ amortized at end, $O(n)$ elsewhere | $O(n)$ | cache-friendly |
| Linked list | $O(n)$ | $O(n)$ | $O(1)$ at a known node | $O(1)$ at a known node | |
| Hash table | — | $O(1)$ ($O(n)$) | $O(1)$ ($O(n)$) | $O(1)$ ($O(n)$) | worst case on heavy collisions |
| Binary search tree | $O(\log n)$ ($O(n)$) | $O(\log n)$ ($O(n)$) | $O(\log n)$ ($O(n)$) | $O(\log n)$ ($O(n)$) | degenerates when unbalanced |
| Balanced BST (AVL, red–black) | $O(\log n)$ | $O(\log n)$ | $O(\log n)$ | $O(\log n)$ | ordered iteration |
| B-tree / B+ tree | $O(\log n)$ | $O(\log n)$ | $O(\log n)$ | $O(\log n)$ | database indexes |
| Binary heap | $O(1)$ min/max | $O(n)$ | $O(\log n)$ | $O(\log n)$ extract | priority queues |
| Trie | — | $O(m)$ | $O(m)$ | $O(m)$ | $m$ = key length |

**Graph algorithms** ($V$ vertices, $E$ edges)

| Problem | Algorithm | Time |
|---------|-----------|------|
| Traversal | BFS or DFS | $O(V + E)$ |
| Shortest path, unweighted | BFS | $O(V + E)$ |
| Shortest path, non-negative weights | Dijkstra (binary heap) | $O((V + E)\log V)$ |
| Shortest path, negative weights | Bellman–Ford | $O(VE)$ |
| All-pairs shortest paths | Floyd–Warshall | $O(V^3)$ |
| Minimum spanning tree | Kruskal / Prim (heap) | $O(E \log V)$ |
| Topological sort (DAG) | Kahn / DFS | $O(V + E)$ |
| Strongly connected components | Tarjan / Kosaraju | $O(V + E)$ |

Linear search takes $O(n)$; binary search on a sorted array takes $O(\log n)$.

### Common Algorithm Patterns

```python
from collections import deque
from functools import cache

# Two pointers on a sorted array: find a pair summing to target
def pair_with_sum(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo < hi:
        s = arr[lo] + arr[hi]
        if s == target:
            return lo, hi
        if s < target:
            lo += 1
        else:
            hi -= 1
    return None

# Fixed-size sliding window: maximum sum of k consecutive elements
def max_window_sum(arr, k):
    window = best = sum(arr[:k])
    for i in range(k, len(arr)):
        window += arr[i] - arr[i - k]
        best = max(best, window)
    return best

# Binary search (or use bisect.bisect_left from the standard library)
def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

# BFS on an adjacency dict: shortest hop count from start
def bfs(graph, start):
    dist = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in graph[node]:
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                queue.append(nxt)
    return dist

# Iterative DFS (avoids Python's recursion limit on deep graphs)
def dfs(graph, start):
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(n for n in graph[node] if n not in seen)
    return seen

# Dynamic programming: top-down memoization
@cache
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
```

## API Reference Patterns

### RESTful API Conventions

| Method | Path | Meaning | Typical success code | Idempotent |
|--------|------|---------|----------------------|------------|
| `GET` | `/users` | List (paginated) | 200 | yes |
| `GET` | `/users/{id}` | Fetch one | 200 | yes |
| `POST` | `/users` | Create | 201 + `Location` header | no |
| `PUT` | `/users/{id}` | Replace | 200 or 204 | yes |
| `PATCH` | `/users/{id}` | Partial update | 200 or 204 | not guaranteed |
| `DELETE` | `/users/{id}` | Remove | 204 | yes |
| `GET` | `/users/{id}/posts` | Nested collection | 200 | yes |

Query-string conventions: `?limit=20&cursor=<opaque>` (cursor pagination scales better than `?page=`), `?sort=-created_at`, `?status=active`, `?fields=id,name`. For retry-safe `POST`, accept an `Idempotency-Key` header, a widespread convention that is still an IETF draft as of December 2026. A search too large for a URL now has its own method: `QUERY` ([RFC 10008](https://www.rfc-editor.org/info/rfc10008), June 2026) is a safe, idempotent request with a body. Check that your proxies and frameworks support it before relying on it.

### HTTP Status Codes

| Code | Name | Use |
|------|------|-----|
| 200 | OK | Successful read or update with a body |
| 201 | Created | Resource created; return `Location` |
| 202 | Accepted | Queued for asynchronous processing |
| 204 | No Content | Success with no body (typical for `DELETE`) |
| 301 / 308 | Moved Permanently / Permanent Redirect | 308 preserves the method |
| 304 | Not Modified | Conditional `GET` hit (`ETag`/`If-None-Match`) |
| 400 | Bad Request | Malformed syntax |
| 401 | Unauthorized | Missing or invalid credentials |
| 403 | Forbidden | Authenticated but not permitted |
| 404 | Not Found | No such resource |
| 409 | Conflict | State conflict (duplicate, version mismatch) |
| 412 | Precondition Failed | `If-Match` mismatch (optimistic concurrency) |
| 422 | Unprocessable Content | Well-formed but semantically invalid |
| 429 | Too Many Requests | Rate limited; send `Retry-After` |
| 500 | Internal Server Error | Unhandled server fault |
| 502 / 503 / 504 | Bad Gateway / Service Unavailable / Gateway Timeout | Upstream or capacity failure; 503 may send `Retry-After` |

### Common API Response Formats

For errors, prefer the IETF standard **Problem Details** format ([RFC 9457](https://www.rfc-editor.org/rfc/rfc9457), which obsoletes RFC 7807), served as `application/problem+json`:

```json
{
  "type": "https://example.com/problems/validation-error",
  "title": "Your request is not valid.",
  "status": 422,
  "detail": "The email field is not a valid address.",
  "instance": "/users",
  "errors": [
    { "pointer": "#/email", "detail": "must be a valid email address" }
  ]
}
```

A cursor-paginated collection:

```json
{
  "data": [
    { "id": "u_123", "name": "Ada Lovelace" }
  ],
  "next_cursor": "eyJpZCI6InVfMTIzIn0",
  "has_more": true
}
```

Common request headers: `Content-Type: application/json`, `Accept: application/json`, `Authorization: Bearer <token>`, `Idempotency-Key: <uuid>`, and a request/trace ID (`traceparent` for W3C Trace Context). See [REST API design](../api-design/rest.html) for versioning, pagination, and caching in depth.

## Network Protocols

### Common Port Numbers

| Service | Port | Transport | Notes |
|---------|------|-----------|-------|
| FTP | 20–21 | TCP | Legacy; use SFTP (over SSH) |
| SSH / SFTP | 22 | TCP | |
| Telnet | 23 | TCP | Unencrypted; avoid |
| SMTP | 25 / 587 | TCP | 587 for authenticated submission (STARTTLS); 465 implicit TLS |
| DNS | 53 | UDP/TCP | TCP for large responses and zone transfers |
| DHCP | 67–68 | UDP | |
| HTTP | 80 | TCP | |
| NTP | 123 | UDP | |
| LDAP / LDAPS | 389 / 636 | TCP | |
| HTTPS | 443 | TCP; UDP for HTTP/3 (QUIC) | |
| DNS over TLS | 853 | TCP | |
| MySQL | 3306 | TCP | |
| RDP | 3389 | TCP/UDP | |
| PostgreSQL | 5432 | TCP | |
| AMQP (RabbitMQ) | 5672 | TCP | |
| Redis | 6379 | TCP | |
| Kubernetes API server | 6443 | TCP | |
| etcd | 2379–2380 | TCP | client / peer |
| kubelet API | 10250 | TCP | |
| Elasticsearch / OpenSearch | 9200 | TCP | REST API |
| Kafka | 9092 | TCP | |
| Prometheus | 9090 | TCP | |
| MongoDB | 27017 | TCP | |

## Regular Expressions

Syntax below is common to PCRE, Python `re`, JavaScript, Java, and .NET. POSIX ERE (`grep -E`) lacks `\d`, lookarounds, and non-greedy quantifiers; RE2 (Go) lacks lookarounds and backreferences. In Python 3 and .NET, `\d` and `\w` match Unicode digits and letters by default.

| Syntax | Meaning |
|--------|---------|
| `.` | Any character except newline |
| `\d` `\w` `\s` | Digit, word character `[A-Za-z0-9_]`, whitespace (uppercase negates) |
| `[abc]` `[^abc]` `[a-z]` | Set, negated set, range |
| `*` `+` `?` | 0+, 1+, 0 or 1 (greedy) |
| `*?` `+?` `??` | Lazy (non-greedy) versions |
| `{n}` `{n,}` `{n,m}` | Exactly $n$, at least $n$, between $n$ and $m$ |
| `^` `$` | Start / end of string (of line with multiline flag) |
| `\b` `\B` | Word boundary / non-boundary |
| `(...)` `(?:...)` `(?<name>...)` | Capturing, non-capturing, named group (Python spells it `(?P<name>...)`) |
| `\1` | Backreference to group 1 |
| `(?=...)` `(?!...)` | Positive / negative lookahead |
| `(?<=...)` `(?<!...)` | Positive / negative lookbehind |

Alternation is written with a vertical bar: `cat|dog` matches either word; group it, as in `(?:cat|dog)s`, to limit its scope.

**Common patterns**, pragmatic rather than fully standards-compliant:

```text
Email (loose)   ^[^\s@]+@[^\s@]+\.[^\s@]+$
URL             https?://[^\s/$.?#].[^\s]*
IPv4 (strict)   ^((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$
ISO 8601 date   ^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$
Semver          ^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[\w.-]+)?(?:\+[\w.-]+)?$
UUID            ^[0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$
E.164 phone     ^\+[1-9]\d{1,14}$
```

Validate email addresses by sending a confirmation message, not by regex. Nested quantifiers such as `(a+)+` can backtrack exponentially (ReDoS) on backtracking engines; avoid them on untrusted input or use a linear-time engine such as RE2.

## Troubleshooting Flowcharts

### Docker Troubleshooting

A container that exits immediately usually reports why in its exit code (`docker ps -a` or {% raw %}`docker inspect -f '{{.State.ExitCode}}' <container>`{% endraw %}) and its last log lines (`docker logs <container>`).

```mermaid
flowchart TD
    A["Container exits or restarts"] --> B{"Exit code?"}
    B -->|"0"| C["Main process finished normally:<br/>the command is not long-running"]
    B -->|"1 or other app code"| D["Application error:<br/>read docker logs"]
    B -->|"125"| E["docker run itself failed:<br/>bad flag or daemon error"]
    B -->|"126"| F["Command not executable:<br/>check permissions / shebang"]
    B -->|"127"| G["Command not found:<br/>check CMD/ENTRYPOINT and PATH"]
    B -->|"137"| H{"OOMKilled true<br/>in docker inspect?"}
    H -->|"yes"| I["Raise --memory limit<br/>or reduce usage"]
    H -->|"no"| J["SIGKILL from docker kill,<br/>or stop timeout expired"]
    B -->|"139"| K["Segfault: native library<br/>or wrong CPU architecture"]
    B -->|"143"| L["SIGTERM: stopped by<br/>docker stop / orchestrator"]
```

| Symptom | First checks |
|---------|--------------|
| Build fails | `docker build --progress=plain --no-cache .` for full output; check `.dockerignore` and build-context size; confirm the base image tag exists for your platform |
| `exec format error` | Image built for another CPU architecture; rebuild with `docker buildx build --platform` |
| Cannot reach a service | Containers on the same user-defined network resolve each other by service name; `localhost` inside a container is the container itself; check `-p host:container` mapping |
| Permission denied on a volume | UID/GID mismatch between container user and host files; run with `--user $(id -u):$(id -g)` or fix ownership; on SELinux hosts append `:z` to the mount |
| Disk full | `docker system df`, then `docker system prune` (add `-a --volumes` only if you mean it) |

### Git Troubleshooting

```mermaid
flowchart TD
    A["Need to undo something"] --> B{"Is it committed?"}
    B -->|"No, only in working tree"| C["git restore FILE"]
    B -->|"No, but staged"| D["git restore --staged FILE"]
    B -->|"Yes"| E{"Already pushed to a<br/>shared branch?"}
    E -->|"Yes"| F["git revert COMMIT<br/>(never rewrite shared history)"]
    E -->|"No"| G{"Keep the changes?"}
    G -->|"Yes, staged"| H["git reset --soft HEAD~1"]
    G -->|"Yes, unstaged"| I["git reset HEAD~1"]
    G -->|"No"| J["git reset --hard HEAD~1"]
    J -.->|"regret it"| K["git reflog, then<br/>git switch -c rescue HASH"]
```

| Situation | Fix |
|-----------|-----|
| Merge conflict | `git status` lists conflicted files; edit, `git add` each, then `git commit` (or `git rebase --continue`); `git merge --abort` / `git rebase --abort` to back out |
| Committed on the wrong branch | `git switch -c <right-branch>` (keeps the commit), then on the wrong branch `git reset --hard HEAD~1`; or `git cherry-pick` onto the right one |
| Uncommitted work on wrong branch | `git stash`, `git switch <right-branch>`, `git stash pop` (or `git switch` directly if there are no conflicts) |
| Lost commits after reset or rebase | `git reflog` shows every former HEAD; `git switch -c recovered <hash>` |
| Rejected push (non-fast-forward) | `git pull --rebase`, resolve, push; use `--force-with-lease` only on your own branches |
| Secret committed | Rotate the secret first; then purge history with `git filter-repo` and force-push |

## Best Practices Checklists

### Code Review Checklist

| Area | Check |
|------|-------|
| Correctness | Does what the description says; edge cases (empty, null, boundary, concurrency) handled; errors surfaced, not swallowed |
| Design | Change sits at the right layer; no speculative abstraction; public interfaces are minimal and named clearly |
| Tests | New behaviour is covered; tests fail without the change; no flaky timing or network dependence |
| Security | Untrusted input validated; queries parameterized; output encoded; no secrets in code or logs; authorization checked server-side |
| Dependencies | New packages justified, pinned, licence-compatible, and scanned |
| Performance | No accidental $O(n^2)$ loops, N+1 queries, or unbounded memory; hot paths measured if touched |
| Operability | Meaningful logs and metrics; feature flag or safe rollback path for risky changes |
| Docs | README, API docs, and changelog updated where behaviour changed |

### Deployment Checklist

| Phase | Check |
|-------|-------|
| Before | CI green on the exact commit being shipped; artifact built once and promoted, not rebuilt; version tagged; migrations backward-compatible with the running version (expand, then contract) |
| Config | Secrets in a secret manager, not in images or repos; environment differences captured in code |
| Observability | Dashboards and alerts exist for the new behaviour; health and readiness probes reflect real dependencies |
| Rollout | Progressive (canary or blue–green) with automated rollback on error-rate or latency SLO breach |
| Rollback | Previous artifact still deployable; rollback procedure rehearsed; data migrations reversible or forward-fixable |
| After | Smoke tests pass; error budget and latency checked; stakeholders notified; follow-up issues filed |

## See Also

- [Topic Map](../topic-map.html): which topic to read before which
- [Physics](../physics/): full treatments of the equations above
- [Mathematical Foundations](../math/): where the calculus, matrices and distributions come from
- [NIST CODATA constants](https://physics.nist.gov/cuu/Constants/): the source for every measured value here
- [IANA port registry](https://www.iana.org/assignments/service-names-port-numbers/service-names-port-numbers.xhtml) and [MDN HTTP reference](https://developer.mozilla.org/en-US/docs/Web/HTTP)
- [regex101](https://regex101.com/) for testing expressions, and [crontab.guru](https://crontab.guru/) for schedules
