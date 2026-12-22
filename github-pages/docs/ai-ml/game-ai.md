---
layout: docs
title: Game AI Systems
description: "How non-player characters perceive, decide and move: state machines, behavior trees, utility scoring, planners, navmeshes, steering, tactics, and where machine learning fits."
permalink: /docs/ai-ml/game-ai.html
---

Game AI makes characters behave believably in real time. It borrows search, planning and learning from academic AI but has a different goal. A chess engine should win; a guard in a stealth game should lose in a way that feels earned. The player has to be able to read what the guard is thinking, designers have to be able to tune it, and all the guards together may use perhaps 1 to 3 ms of each frame.

## Goals and Constraints

| Academic AI typically optimises | Game AI optimises |
|---------------------------------|-------------------|
| Optimal or winning play | Entertaining, appropriately challenging play |
| Unbounded compute and training time | A fixed per-frame budget, often 1-3 ms for all AI |
| One agent | Dozens to thousands of agents at once |
| Hidden internal reasoning | Readable intent: the player should understand why an NPC acted |
| Generalisation | Designer control, predictability and debuggability |

Two consequences follow. Most shipped game AI is **authored** (state machines, behavior trees, utility curves, planners over hand-written actions) rather than learned, because designers must be able to tune and debug it. AI also deliberately **cheats and handicaps** itself: enemies miss their first shots, announce attacks, forget the player after a while, and share information only through visible channels, because perfectly efficient opponents are not fun.

## Agent Architecture

An agent runs a **sense-think-act** loop. Perception updates what the agent believes; decision making picks a goal or behavior; movement and animation carry it out.

```mermaid
flowchart LR
    World["Game world"] --> Sense["Perception<br/>sight, hearing, damage,<br/>team messages"]
    Sense --> Mem["Knowledge<br/>blackboard, memory,<br/>last known positions"]
    Mem --> Think["Decision making<br/>BT / StateTree / utility /<br/>planner"]
    Think --> Move["Navigation + steering<br/>path, avoidance,<br/>formations"]
    Think --> Act["Actions<br/>attack, use object,<br/>speak"]
    Move --> Anim["Animation<br/>locomotion, IK,<br/>motion matching"]
    Act --> Anim
    Anim --> World
```

The layers run at different rates: perception and decisions perhaps 5 to 10 times a second, pathfinding on demand, steering and animation every frame. Keeping them separate lets each be spread over frames independently.

The **blackboard** is the shared key-value store that connects the layers: perception writes `TargetActor` and `LastKnownPosition`, decision logic reads them, and squad-level systems can share a blackboard across several agents.

## Perception

NPCs should react to what they could plausibly perceive, not to the game's ground truth.

| Sense | Typical implementation | Tuning concerns |
|-------|------------------------|-----------------|
| Sight | View cone (angle + range) test, then one or more raycasts to body points | Peripheral vision with slower detection; lighting and stance modifiers |
| Hearing | Sound events with a loudness radius; optional path distance through the navmesh for occlusion | Footsteps vs gunfire vs thrown distractions |
| Damage / touch | Direct event on hit | Reveal the attacker's approximate direction, not exact position |
| Team knowledge | Shared blackboard or messages | Delay and range limits so information spreads visibly |

Detection is usually gradual rather than binary, which gives the player a readable "suspicion" window (the pattern popularised by stealth games):

```python
from enum import Enum, auto

class Alert(Enum):
    UNAWARE = auto()
    SUSPICIOUS = auto()
    ALERTED = auto()

class Awareness:
    DETECT_RATE = 60.0   # detection points per second at full visibility
    DECAY_RATE = 15.0    # points per second lost when not visible
    SUSPICIOUS_AT, ALERT_AT = 30.0, 100.0

    def __init__(self):
        self.level = 0.0
        self.state = Alert.UNAWARE
        self.last_known_position = None

    def update(self, visibility: float, target_pos, dt: float) -> None:
        """visibility in [0, 1]: view-cone falloff x light x stance x LOS."""
        if visibility > 0.0:
            self.level = min(self.ALERT_AT, self.level + visibility * self.DETECT_RATE * dt)
            self.last_known_position = target_pos
        else:
            self.level = max(0.0, self.level - self.DECAY_RATE * dt)

        if self.level >= self.ALERT_AT:
            self.state = Alert.ALERTED
        elif self.state is Alert.ALERTED and self.level > 0.0:
            pass                                   # stay alerted (searching) until fully decayed
        elif self.level >= self.SUSPICIOUS_AT:
            self.state = Alert.SUSPICIOUS
        else:
            self.state = Alert.UNAWARE
```

Once alerted, the agent reasons about the **last known position** rather than the player's live position, which is what makes breaking line of sight and flanking work.

## Decision Making

### Choosing an Architecture

All of these answer the same question, "what should I do now?", and differ in who does the work. In a state machine the designer writes every transition. In a behavior tree the designer writes a priority order. In a utility system the designer writes scoring curves. In a planner the designer writes what each action needs and changes, and the search finds the sequence.

| Architecture | Core idea | Strengths | Weaknesses | Well-known uses |
|--------------|-----------|-----------|------------|-----------------|
| Finite state machine (FSM) | One active state; explicit transitions | Simple, cheap, easy to debug | Transition count explodes with states | Pac-Man ghosts, countless simple enemies |
| Hierarchical FSM | States contain sub-machines | Shared transitions at parent level | Still transition-centric | Animation state machines |
| Behavior tree (BT) | Tree of tasks re-evaluated by priority | Modular, reusable, designer friendly | Awkward for long-running state and memory | Halo 2 (popularised), Unreal and Unity AI |
| StateTree (Unreal) | Hierarchical state machine with BT-style selection and data binding | Explicit states plus BT-like selection; fast; works with Mass | Unreal-specific | Unreal 5 projects, Mass crowds |
| Utility AI | Score every option; pick the best | Smooth, context-sensitive choices | Harder to predict; curves need tuning | The Sims needs system |
| GOAP | Search for an action sequence that satisfies a goal | Emergent multi-step behavior from reusable actions | Search cost; harder to art-direct | F.E.A.R., Middle-earth: Shadow of Mordor |
| HTN planning | Decompose high-level tasks with designer-written methods | Plans that follow authored strategies; fast | More authoring than GOAP | Killzone 2, Horizon Zero Dawn |

Many games mix them: a behavior tree or StateTree for moment-to-moment control, utility scoring inside selector nodes to rank options, and a planner for multi-step goals.

### Finite State Machines

An FSM has one active state and transitions triggered by events or conditions:

```mermaid
stateDiagram-v2
    [*] --> Patrol
    Patrol --> Investigate: heard noise
    Investigate --> Patrol: nothing found
    Patrol --> Chase: saw player
    Investigate --> Chase: saw player
    Chase --> Attack: in range
    Attack --> Chase: out of range
    Chase --> Search: lost sight
    Search --> Chase: saw player
    Search --> Patrol: timeout
```

FSMs suit small, bounded behaviors (doors, turrets, simple enemies) and remain standard for animation. Their weakness is **state explosion**: with $n$ states, transitions can grow toward $n^2$, and adding an interrupt such as "flee when health is low" means wiring it into every state.

A **hierarchical FSM** nests states. A transition defined on a parent applies to all its children, so "lost the player" on a *Combat* superstate exits Approach, Attack, Aim or Reload at once. The [Game Development](../gamedev/#state-machines) page has a diagram.

### Behavior Trees

A behavior tree is **ticked** from the root, typically several times per second. Each node returns **Success**, **Failure**, or **Running**.

| Category | Nodes | Semantics |
|----------|-------|-----------|
| Composite | Sequence | Run children left to right; fail on the first failure (logical AND) |
| | Selector (Fallback) | Run children left to right; succeed on the first success (logical OR, priority order) |
| | Parallel | Run children concurrently; succeed or fail by a policy (all/any) |
| Decorator | Inverter, Repeat, Cooldown, Timeout, Blackboard condition | Wrap one child and modify its result or when it may run |
| Leaf | Condition, Action | Test the world, or do something (possibly over many ticks) |

{% include lab.html id="behavior-tree" title="Ticking a behavior tree" caption="Numbers show the order in which nodes are ticked. Lower the guard's health below 25% while it is fighting: Flee sits higher in the tree, so it takes over on the next tick without any transition having been written. Then take away its ammo with the player in range, and see the Fight branch fail and the guard fall through to Patrol, a gap a designer would want to fill." %}

Children of a selector are in **priority order**: fleeing is checked before fighting, fighting before patrolling. When the tree is re-evaluated from the root, a higher-priority branch can interrupt a running lower-priority one; Unreal implements this efficiently with **observer aborts** on blackboard decorators, which only re-evaluate when the watched key changes rather than re-ticking the whole tree.

A minimal implementation shows how little machinery is involved:

```python
from enum import Enum

class Status(Enum):
    SUCCESS = 1
    FAILURE = 2
    RUNNING = 3

class Sequence:
    def __init__(self, *children):
        self.children = children

    def tick(self, bb) -> Status:
        for child in self.children:
            status = child.tick(bb)
            if status is not Status.SUCCESS:
                return status          # FAILURE or RUNNING stops the sequence
        return Status.SUCCESS

class Selector:
    def __init__(self, *children):
        self.children = children

    def tick(self, bb) -> Status:
        for child in self.children:
            status = child.tick(bb)
            if status is not Status.FAILURE:
                return status          # SUCCESS or RUNNING stops the selector
        return Status.FAILURE

class Condition:
    def __init__(self, predicate):
        self.predicate = predicate

    def tick(self, bb) -> Status:
        return Status.SUCCESS if self.predicate(bb) else Status.FAILURE

class Action:
    def __init__(self, fn):
        self.fn = fn                   # fn(bb) -> Status

    def tick(self, bb) -> Status:
        return self.fn(bb)

tree = Selector(
    Sequence(Condition(lambda bb: bb["health"] < 0.25), Action(lambda bb: Status.RUNNING)),   # flee
    Sequence(Condition(lambda bb: bb.get("target") is not None), Action(lambda bb: Status.RUNNING)),   # attack
    Action(lambda bb: Status.RUNNING),          # patrol
)
print(tree.tick({"health": 0.1}))                # Status.RUNNING: fleeing
```

This version is *stateless* (re-evaluated from the root each tick), so higher-priority branches always get a chance to interrupt. Production implementations add memory to composites, abort handling so interrupted actions can clean up, and event-driven evaluation.

### StateTree

Unreal Engine's **StateTree** is a general-purpose hierarchical state machine that uses behavior-tree-style *selectors* to choose which child state to enter, plus explicit *transitions* and typed *data binding* between states, tasks and external data. It fits behavior that has clear phases, such as a boss fight or using a workbench, where a pure behavior tree has to fake memory with blackboard flags. It also drives crowds in the Mass framework. Behavior trees remain fully supported.

### Utility AI

Utility AI scores every available action and picks the highest (or samples from the top few for variety). Each action combines several **considerations**, each mapping one input (health, distance, ammo, threat) through a **response curve** to $[0, 1]$.

Common curve shapes, for normalised input $x \in [0, 1]$:

$$
\text{linear: } u = m x + b, \qquad \text{power: } u = x^{k}, \qquad \text{logistic: } u = \frac{1}{1 + e^{-k (x - x_0)}}
$$

Considerations are usually multiplied, so any one scoring zero vetoes the action. Multiplying many values in $[0, 1]$ penalises actions with more considerations, so Dave Mark's Infinite Axis Utility System applies a compensation to each factor $u$ when an action has $n$ considerations:

$$
u' = u + (1 - u)\left(1 - \frac{1}{n}\right) u .
$$

With three considerations that each score 0.8, the plain product is 0.51. Compensation raises each factor to $0.8 + 0.2 \times 0.667 \times 0.8 = 0.907$, and the product becomes 0.75.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="Left: linear, power and logistic response curves. Right: score against number of considerations with and without compensation">
<path class="grid" d="M46 230h290"/>
<text x="38" y="234" class="t2" text-anchor="end">0</text>
<path class="grid" d="M46 135h290"/>
<text x="38" y="139" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M46 40h290"/>
<text x="38" y="44" class="t2" text-anchor="end">1</text>
<path class="axis" d="M46 40V230H336"/>
<text x="191" y="268" class="t2" text-anchor="middle">normalised input (say, damage taken)</text>
<text x="22" y="24" class="t2">utility</text>
<text x="46" y="248" class="t2" text-anchor="middle">0</text>
<text x="191" y="248" class="t2" text-anchor="middle">0.5</text>
<text x="336" y="248" class="t2" text-anchor="middle">1</text>
<path class="s1" d="M46 230L51.8 226.2L57.6 222.4L63.4 218.6L69.2 214.8L75 211L80.8 207.2L86.6 203.4L92.4 199.6L98.2 195.8L104 192L109.8 188.2L115.6 184.4L121.4 180.6L127.2 176.8L133 173L138.8 169.2L144.6 165.4L150.4 161.6L156.2 157.8L162 154L167.8 150.2L173.6 146.4L179.4 142.6L185.2 138.8L191 135L196.8 131.2L202.6 127.4L208.4 123.6L214.2 119.8L220 116L225.8 112.2L231.6 108.4L237.4 104.6L243.2 100.8L249 97L254.8 93.2L260.6 89.4L266.4 85.6L272.2 81.8L278 78L283.8 74.2L289.6 70.4L295.4 66.6L301.2 62.8L307 59L312.8 55.2L318.6 51.4L324.4 47.6L330.2 43.8L336 40"/>
<path class="s2" d="M46 230L51.8 230L57.6 230L63.4 230L69.2 229.9L75 229.8L80.8 229.7L86.6 229.5L92.4 229.2L98.2 228.9L104 228.5L109.8 228L115.6 227.4L121.4 226.7L127.2 225.8L133 224.9L138.8 223.8L144.6 222.5L150.4 221.1L156.2 219.6L162 217.8L167.8 215.9L173.6 213.8L179.4 211.5L185.2 209L191 206.3L196.8 203.3L202.6 200.1L208.4 196.6L214.2 192.9L220 189L225.8 184.7L231.6 180.2L237.4 175.4L243.2 170.3L249 164.8L254.8 159.1L260.6 153L266.4 146.6L272.2 139.8L278 132.7L283.8 125.2L289.6 117.4L295.4 109.1L301.2 100.5L307 91.5L312.8 82L318.6 72.2L324.4 61.9L330.2 51.2L336 40"/>
<path class="s3" d="M46 228.7L51.8 228.4L57.6 228.1L63.4 227.7L69.2 227.2L75 226.6L80.8 225.8L86.6 224.9L92.4 223.9L98.2 222.6L104 221L109.8 219.1L115.6 216.9L121.4 214.2L127.2 211L133 207.4L138.8 203L144.6 198.1L150.4 192.4L156.2 186L162 178.9L167.8 171.1L173.6 162.7L179.4 153.8L185.2 144.5L191 135L196.8 125.5L202.6 116.2L208.4 107.3L214.2 98.9L220 91.1L225.8 84L231.6 77.6L237.4 71.9L243.2 67L249 62.6L254.8 59L260.6 55.8L266.4 53.1L272.2 50.9L278 49L283.8 47.4L289.6 46.1L295.4 45.1L301.2 44.2L307 43.4L312.8 42.8L318.6 42.3L324.4 41.9L330.2 41.6L336 41.3"/>
<text x="100" y="167.3" class="t2" text-anchor="end">linear</text>
<text x="237.4" y="193.9" class="t2">power, k = 3</text>
<text x="220" y="66.6" class="t2" text-anchor="end">logistic</text>
<path class="grid" d="M416 230h280"/>
<text x="408" y="234" class="t2" text-anchor="end">0</text>
<path class="grid" d="M416 135h280"/>
<text x="408" y="139" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M416 40h280"/>
<text x="408" y="44" class="t2" text-anchor="end">1</text>
<path class="axis" d="M416 40V230H696"/>
<text x="556" y="268" class="t2" text-anchor="middle">number of considerations, each scoring 0.8</text>
<text x="392" y="24" class="t2">final score</text>
<text x="449.3" y="248" class="t2" text-anchor="middle">1</text>
<text x="482.7" y="248" class="t2" text-anchor="middle">2</text>
<text x="516" y="248" class="t2" text-anchor="middle">3</text>
<text x="549.3" y="248" class="t2" text-anchor="middle">4</text>
<text x="582.7" y="248" class="t2" text-anchor="middle">5</text>
<text x="616" y="248" class="t2" text-anchor="middle">6</text>
<text x="649.3" y="248" class="t2" text-anchor="middle">7</text>
<text x="682.7" y="248" class="t2" text-anchor="middle">8</text>
<path class="s2" d="M449.3 78L482.7 108.4L516 132.7L549.3 152.2L582.7 167.7L616 180.2L649.3 190.2L682.7 198.1"/>
<path class="s1" d="M449.3 78L482.7 82.9L516 88.4L549.3 93.9L582.7 99.2L616 104.4L649.3 109.4L682.7 114.2"/>
<circle class="f2" cx="449.3" cy="78" r="3.5"/>
<circle class="f2" cx="482.7" cy="108.4" r="3.5"/>
<circle class="f2" cx="516" cy="132.7" r="3.5"/>
<circle class="f2" cx="549.3" cy="152.2" r="3.5"/>
<circle class="f2" cx="582.7" cy="167.7" r="3.5"/>
<circle class="f2" cx="616" cy="180.2" r="3.5"/>
<circle class="f2" cx="649.3" cy="190.2" r="3.5"/>
<circle class="f2" cx="682.7" cy="198.1" r="3.5"/>
<circle class="f1" cx="449.3" cy="78" r="3.5"/>
<circle class="f1" cx="482.7" cy="82.9" r="3.5"/>
<circle class="f1" cx="516" cy="88.4" r="3.5"/>
<circle class="f1" cx="549.3" cy="93.9" r="3.5"/>
<circle class="f1" cx="582.7" cy="99.2" r="3.5"/>
<circle class="f1" cx="616" cy="104.4" r="3.5"/>
<circle class="f1" cx="649.3" cy="109.4" r="3.5"/>
<circle class="f1" cx="682.7" cy="114.2" r="3.5"/>
<text x="582.7" y="93.2" class="t2">compensated</text>
<text x="529.3" y="184.4" class="t2" text-anchor="end">plain product</text>
</svg>
<figcaption>Left: three response curves. The logistic one acts almost like a threshold, but without a hard switch. Right: why products need compensation. Eight considerations that all score 0.8 multiply down to 0.17; the compensated score stays at 0.61.</figcaption>
</figure>

```python
import math

def logistic(x, k=10.0, x0=0.5):
    return 1.0 / (1.0 + math.exp(-k * (x - x0)))

def score(action, agent) -> float:
    factors = [c.curve(c.input(agent, action)) for c in action.considerations]
    n = len(factors)
    total = action.weight
    for u in factors:
        u = u + (1.0 - u) * (1.0 - 1.0 / n) * u   # IAUS compensation
        total *= u
        if total == 0.0:
            break                                  # vetoed
    return total

def choose(actions, agent):
    return max(actions, key=lambda a: score(a, agent))
```

Utility AI produces smooth, context-sensitive behavior (a wounded soldier gradually prefers cover over charging), but it can oscillate between near-equal options. The usual fixes are a **commitment bonus** for the current action and a minimum run time.

### Goal-Oriented Action Planning (GOAP)

GOAP, introduced by Jeff Orkin for *F.E.A.R.* (2005), lets the agent **plan**. The world state is a set of symbolic facts; each action has preconditions, effects and a cost. The planner runs A* over world states, usually **backwards** from the goal, to find the cheapest action sequence.

```mermaid
flowchart LR
    S["Start<br/>has_weapon: no<br/>enemy_dead: no"] -->|"pick_up_weapon (1)"| A["has_weapon: yes"]
    A -->|"attack (3)"| G["Goal<br/>enemy_dead: yes"]
    S -->|"melee (6)"| G
```

```text
Goal:    { enemy_dead: true }
Actions:
  pick_up_weapon  pre: { weapon_nearby: true }  effect: { has_weapon: true }  cost: 1
  attack          pre: { has_weapon: true }     effect: { enemy_dead: true }  cost: 3
  melee           pre: { }                      effect: { enemy_dead: true }  cost: 6
Plan:    pick_up_weapon -> attack  (cost 4, cheaper than melee)
```

Designers add actions rather than transitions; new combinations emerge automatically. The costs are search time (plans are cached and replanned only when the world state changes significantly) and reduced art direction, since designers specify ingredients rather than recipes.

### Hierarchical Task Networks (HTN)

An HTN planner starts from a high-level **compound task** ("attack the player") and repeatedly decomposes it using designer-written **methods** ("if the player is in cover: suppress, then flank; otherwise: advance and fire") until only primitive actions remain. Unlike GOAP it does not search freely over actions, so plans follow authored strategies, run fast, and are easier to art-direct. Guerrilla Games used HTN planning in *Killzone 2* and *Horizon Zero Dawn*.

## Navigation and Pathfinding

### Navigation Meshes

A **navigation mesh** represents walkable space as convex polygons, so an agent can move in a straight line anywhere inside one polygon. Most engines build navmeshes with **Recast** (Mikko Mononen's open-source library, the basis of Unreal's navmesh and many others) or an equivalent pipeline:

```mermaid
flowchart LR
    G["Level geometry"] --> V["Voxelize into<br/>heightfield"]
    V --> W["Mark walkable<br/>spans (slope,<br/>step, clearance)"]
    W --> E["Erode by<br/>agent radius"]
    E --> R["Partition into<br/>regions<br/>(watershed)"]
    R --> C["Trace contours,<br/>simplify"]
    C --> P["Convex polygons<br/>+ adjacency"]
    P --> D["Detour:<br/>queries, path<br/>corridors, crowds"]
```

Erosion by agent radius means different agent sizes need different navmeshes (or rebuilt query filters). Large or changing worlds use **tiled** navmeshes so individual tiles can be rebuilt at runtime when a door closes or a wall is destroyed. **Off-mesh links** connect polygons for jumps, ladders and doors.

### A*

Pathfinding over the polygon graph (or a grid, or hand-placed waypoints) is almost always A*, which expands nodes in order of $f(n) = g(n) + h(n)$: the cost so far plus an estimate of the cost to go. If $h$ never overestimates, the path is optimal. [Graphs & Search](../algorithms/graphs-and-search.html#heuristic-search-a) explains why, with code and an interactive comparison against Dijkstra's algorithm.

Games often break the optimality rule on purpose. Weighting the heuristic, $f = g + w h$ with $w > 1$, expands far fewer nodes and gives a path at most $w$ times longer than the best one, a difference players rarely notice. Costs also carry design intent: a door, a dark corridor or an area an ally just died in can simply be made more expensive.

For grids, choose the heuristic that matches the movement model, with $\Delta x$ and $\Delta y$ the absolute coordinate differences:

| Movement | Heuristic | Formula |
|----------|-----------|---------|
| 4-directional | Manhattan | $\Delta x + \Delta y$ |
| 8-directional, diagonal costs 1 | Chebyshev | $\max(\Delta x, \Delta y)$ |
| 8-directional, diagonal costs $\sqrt{2}$ | Octile | $\max(\Delta x, \Delta y) + (\sqrt{2} - 1)\min(\Delta x, \Delta y)$ |
| Any angle | Euclidean | $\sqrt{\Delta x^2 + \Delta y^2}$ |

### Scaling Pathfinding

| Technique | Idea | When to use |
|-----------|------|-------------|
| Hierarchical pathfinding (HPA*) | Plan over clusters or regions first, refine only the next stretch | Large or streamed worlds |
| Jump Point Search (JPS) | Skip symmetric paths on uniform-cost grids | Grid games with many searches |
| Path caching and sharing | Reuse paths for agents with similar start and goal | Groups moving together |
| Flow fields | One Dijkstra pass from the goal gives every cell a direction | Hundreds of units sharing a destination (RTS, crowds) |
| Asynchronous / time-sliced queries | Spread searches over frames or worker threads | Always, once searches are non-trivial |

### Path Smoothing

A* returns a sequence of polygons, which is a corridor and not a line.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="A corridor of seven convex polygons with a zigzag path through portal midpoints and a taut path touching two or three corners">
<path class="box" d="M22 150L150 130L178 268L26 282Z"/>
<path class="box" d="M150 130L262 92L268 188L178 268Z"/>
<path class="box" d="M262 92L360 36L352 136L268 188Z"/>
<path class="box" d="M360 36L452 40L436 146L352 136Z"/>
<path class="box" d="M452 40L548 96L470 226L436 146Z"/>
<path class="box" d="M548 96L668 180L570 282L470 226Z"/>
<path class="box" d="M668 180L704 214L694 288L570 282Z"/>
<path class="edge dash" d="M150 130L178 268"/>
<path class="edge dash" d="M262 92L268 188"/>
<path class="edge dash" d="M360 36L352 136"/>
<path class="edge dash" d="M452 40L436 146"/>
<path class="edge dash" d="M548 96L470 226"/>
<path class="edge dash" d="M668 180L570 282"/>
<path class="s2" d="M60 238L164 199L265 140L356 86L444 93L509 161L619 231L655 250"/>
<path class="s1" d="M60 238L352 136L436 146L655 250" stroke-width="3.4"/>
<circle class="f1" cx="352" cy="136" r="6"/>
<circle class="f1" cx="436" cy="146" r="6"/>
<circle class="fa" cx="60" cy="238" r="7"/><circle class="fa" cx="655" cy="250" r="7"/>
<text x="60" y="262" class="th" text-anchor="middle">start</text>
<text x="653" y="274" class="th" text-anchor="middle">goal</text>
<text x="362" y="236" class="t2" text-anchor="middle">wall</text>
<text x="368" y="62" class="t2">midpoints</text>
<text x="368" y="172" class="t2">taut path</text>
</svg>
<figcaption>The corridor A* returns over a navmesh: seven convex polygons joined by portals (dashed). Walking from portal midpoint to portal midpoint wanders. The funnel algorithm pulls the string tight, turning only at the marked corners, and is 7% shorter here.</figcaption>
</figure>

The **funnel algorithm** (string pulling) finds the shortest path through that corridor by tracking a left and right boundary and emitting a corner whenever the two cross. Splines (Catmull-Rom, Bezier) then round corners for natural motion, and steering handles the final smoothing at runtime.

## Steering and Movement

### Reynolds Steering Behaviors

Craig Reynolds' steering behaviors (1999) compute a steering force from the difference between a **desired velocity** and the current velocity:

```python
def seek(agent, target):
    desired = normalize(target - agent.position) * agent.max_speed
    return truncate(desired - agent.velocity, agent.max_force)

def flee(agent, threat):
    desired = normalize(agent.position - threat) * agent.max_speed
    return truncate(desired - agent.velocity, agent.max_force)

def arrive(agent, target, slowing_radius):
    offset = target - agent.position
    distance = length(offset)
    if distance < 1e-3:
        return -agent.velocity                       # brake
    speed = agent.max_speed * min(1.0, distance / slowing_radius)
    desired = offset / distance * speed
    return truncate(desired - agent.velocity, agent.max_force)
```

Seek and arrive differ by one term, and it decides whether the agent can ever stop:

<figure class="fig">
<svg viewBox="0 0 720 288" role="img" aria-label="Position against time for seek, which oscillates around the target, and arrive, which settles on it">
<path class="grid" d="M50 240H690"/>
<text x="42" y="244" class="t2" text-anchor="end">0</text>
<path class="grid" d="M50 160H690"/>
<text x="42" y="164" class="t2" text-anchor="end">5</text>
<path class="edge dash" d="M50 80H690"/>
<text x="42" y="84" class="t2" text-anchor="end">10</text>
<path class="axis" d="M50 30V240H690"/>
<text x="10" y="20" class="t2">position (m)</text>
<text x="50" y="258" class="t2" text-anchor="middle">0</text>
<text x="210" y="258" class="t2" text-anchor="middle">2</text>
<text x="370" y="258" class="t2" text-anchor="middle">4</text>
<text x="530" y="258" class="t2" text-anchor="middle">6</text>
<text x="690" y="258" class="t2" text-anchor="middle">8</text>
<path class="s2" d="M50 240L55.3 239.7L60.7 238.8L66 237.3L71.3 235.3L76.7 232.7L82 229.5L87.3 225.9L92.7 221.8L98 217.4L103.3 212.8L108.7 208.1L114 203.2L119.3 198.2L124.7 193.1L130 187.9L135.3 182.7L140.7 177.5L146 172.3L151.3 167L156.7 161.7L162 156.4L167.3 151.1L172.7 145.8L178 140.5L183.3 135.2L188.7 129.8L194 124.5L199.3 119.2L204.7 113.9L210 108.5L215.3 103.2L220.7 97.9L226 92.5L231.3 87.2L236.7 81.9L242 76.7L247.3 72L252.7 67.9L258 64.4L263.3 61.4L268.7 59.1L274 57.3L279.3 56L284.7 55.3L290 55.2L295.3 55.7L300.7 56.7L306 58.3L311.3 60.5L316.7 63.2L322 66.5L327.3 70.3L332.7 74.5L338 78.9L343.3 83.3L348.7 87.1L354 90.4L359.3 93.1L364.7 95.3L370 96.8L375.3 97.8L380.7 98.2L386 98.1L391.3 97.4L396.7 96.1L402 94.3L407.3 91.8L412.7 88.9L418 85.3L423.3 81.4L428.7 77.3L434 73.7L439.3 70.8L444.7 68.3L450 66.5L455.3 65.2L460.7 64.5L466 64.4L471.3 64.8L476.7 65.8L482 67.3L487.3 69.5L492.7 72.2L498 75.4L503.3 79.2L508.7 83L514 86.3L519.3 89L524.7 91.2L530 92.7L535.3 93.8L540.7 94.2L546 94.1L551.3 93.4L556.7 92.1L562 90.2L567.3 87.8L572.7 84.9L578 81.3L583.3 77.6L588.7 74.4L594 71.8L599.3 69.7L604.7 68.2L610 67.3L615.3 66.9L620.7 67.1L626 67.9L631.3 69.2L636.7 71.2L642 73.6L647.3 76.7L652.7 80.3L658 83.7L663.3 86.6L668.7 89L674 90.7L679.3 91.9L684.7 92.5L690 92.6"/>
<path class="s1" d="M50 240L55.3 239.7L60.7 238.8L66 237.3L71.3 235.3L76.7 232.7L82 229.5L87.3 225.9L92.7 221.8L98 217.4L103.3 212.8L108.7 208.1L114 203.2L119.3 198.2L124.7 193.1L130 187.9L135.3 182.7L140.7 177.5L146 172.3L151.3 167L156.7 161.7L162 156.4L167.3 151.1L172.7 145.8L178 140.5L183.3 135.2L188.7 129.8L194 124.5L199.3 119.3L204.7 114.3L210 109.5L215.3 105.2L220.7 101.2L226 97.5L231.3 94.3L236.7 91.5L242 89L247.3 86.9L252.7 85.1L258 83.6L263.3 82.4L268.7 81.4L274 80.6L279.3 79.9L284.7 79.5L290 79.1L295.3 78.9L300.7 78.7L306 78.6L311.3 78.6L316.7 78.6L322 78.7L327.3 78.7L332.7 78.8L338 78.9L343.3 79L348.7 79.1L354 79.2L359.3 79.3L364.7 79.4L370 79.5L375.3 79.6L380.7 79.7L386 79.7L391.3 79.8L396.7 79.8L402 79.9L407.3 79.9L412.7 79.9L418 80L423.3 80L428.7 80L434 80L439.3 80L444.7 80L450 80L455.3 80L460.7 80L466 80L471.3 80L476.7 80L482 80L487.3 80L492.7 80L498 80L503.3 80L508.7 80L514 80L519.3 80L524.7 80L530 80L535.3 80L540.7 80L546 80L551.3 80L556.7 80L562 80L567.3 80L572.7 80L578 80L583.3 80L588.7 80L594 80L599.3 80L604.7 80L610 80L615.3 80L620.7 80L626 80L631.3 80L636.7 80L642 80L647.3 80L652.7 80L658 80L663.3 80L668.7 80L674 80L679.3 80L684.7 80L690 80"/>
<text x="270" y="46.4" class="t2">seek overshoots and keeps oscillating</text>
<text x="306" y="110.4" class="t2">arrive slows inside 3 m and stops</text>
<text x="370" y="278" class="t2" text-anchor="middle">time (s)</text>
<text x="686" y="72" class="t2" text-anchor="end">target</text>
</svg>
<figcaption>Integrated paths of two agents with the same 5 m/s top speed and 8 m/s² force limit. Seek always wants full speed, so it can never stop. Arrive scales the wanted speed with distance.</figcaption>
</figure>

**Flocking** (Reynolds' 1987 boids) combines three neighbourhood behaviors: **separation** (steer away from close neighbours), **alignment** (match average heading) and **cohesion** (steer toward the average position). No agent knows about the flock; the flock is what the rules look like from outside.

{% include lab.html id="steering" title="Boids" caption="The highlighted agent shows its neighbourhood and its three steering forces. Set alignment to 0 and the flock becomes a swarm of midges. Set separation to 0 and it collapses into clumps. Raise the neighbour radius and the small groups merge into larger ones; shrink it and they break up. Hold the pointer in the field to scare or lead them." %}

Weighted sums of behaviors work for simple cases; priority blending (apply avoidance first, then fill remaining force budget with other goals) avoids behaviors cancelling each other out.

### Obstacle and Crowd Avoidance

| Method | Idea | Notes |
|--------|------|-------|
| Context steering | Each behavior writes interest and danger values into slots around the agent; pick the best unmasked direction | Avoids the cancellation problem of summed forces; popular in action games |
| Velocity obstacles (VO) | The set of velocities that would collide with an obstacle within a time horizon forms a cone; choose a velocity outside all cones | Oscillates when two agents both dodge |
| RVO / ORCA | Each agent takes half the responsibility for avoiding the other; ORCA solves a small linear program per agent | Smooth, collision-free crowds; open-source RVO2 library; Godot's avoidance and Unreal's optional RVO avoidance build on it |
| Detour crowd | Recast/Detour's local steering plus path corridors | Default in many Recast-based engines |
| Flow fields / continuum crowds | Treat the crowd as a density field | Very large crowds with shared goals |

## Tactical and Strategic Reasoning

### Influence Maps

An influence map summarises "who controls where" on a coarse grid. Each cell accumulates influence from nearby units, decaying with distance:

$$
I(c) = \sum_{e \in \text{units}} \frac{s_e}{1 + \lambda\, d(c, e)},
$$

with $s_e$ positive for friendly and negative for enemy units, $\lambda$ a decay rate and $d$ a distance (path distance is more accurate than straight-line). 

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Grid shaded by friendly and enemy influence with a contour between them, a straight route through the enemy and a longer route around">
<path class="f1" d="M0 0h30v30h-30zM120 0h30v30h-30zM150 0h30v30h-30zM150 30h30v30h-30zM180 30h30v30h-30zM180 60h30v30h-30zM210 90h30v30h-30zM210 120h30v30h-30zM210 150h30v30h-30zM210 180h30v30h-30zM180 210h30v30h-30zM0 240h30v30h-30zM150 240h30v30h-30zM180 240h30v30h-30zM0 270h30v30h-30zM30 270h30v30h-30zM60 270h30v30h-30zM90 270h30v30h-30zM120 270h30v30h-30zM150 270h30v30h-30z" fill-opacity="0.22"/>
<path class="f1" d="M30 0h30v30h-30zM60 0h30v30h-30zM90 0h30v30h-30zM0 30h30v30h-30zM30 30h30v30h-30zM90 30h30v30h-30zM120 30h30v30h-30zM0 60h30v30h-30zM120 60h30v30h-30zM150 60h30v30h-30zM0 90h30v30h-30zM180 90h30v30h-30zM0 120h30v30h-30zM180 120h30v30h-30zM0 150h30v30h-30zM30 150h30v30h-30zM180 150h30v30h-30zM0 180h30v30h-30zM30 180h30v30h-30zM150 180h30v30h-30zM180 180h30v30h-30zM0 210h30v30h-30zM30 210h30v30h-30zM60 210h30v30h-30zM120 210h30v30h-30zM150 210h30v30h-30zM30 240h30v30h-30zM60 240h30v30h-30zM90 240h30v30h-30zM120 240h30v30h-30z" fill-opacity="0.33"/>
<path class="f1" d="M180 0h30v30h-30zM210 0h30v30h-30zM210 30h30v30h-30zM210 60h30v30h-30zM240 60h30v30h-30zM240 90h30v30h-30zM240 120h30v30h-30zM240 150h30v30h-30zM240 180h30v30h-30zM210 210h30v30h-30zM240 210h30v30h-30zM210 240h30v30h-30zM240 240h30v30h-30zM180 270h30v30h-30zM210 270h30v30h-30zM240 270h30v30h-30z" fill-opacity="0.11"/>
<path class="f2" d="M240 0h30v30h-30zM270 0h30v30h-30zM240 30h30v30h-30zM270 30h30v30h-30zM270 60h30v30h-30zM270 90h30v30h-30zM270 120h30v30h-30zM270 150h30v30h-30zM270 180h30v30h-30zM270 210h30v30h-30zM300 210h30v30h-30zM270 240h30v30h-30zM300 240h30v30h-30zM270 270h30v30h-30zM300 270h30v30h-30zM330 270h30v30h-30z" fill-opacity="0.11"/>
<path class="f2" d="M300 0h30v30h-30zM600 0h30v30h-30zM630 0h30v30h-30zM660 0h30v30h-30zM690 0h30v30h-30zM300 30h30v30h-30zM630 30h30v30h-30zM660 30h30v30h-30zM690 30h30v30h-30zM300 60h30v30h-30zM630 60h30v30h-30zM660 60h30v30h-30zM690 60h30v30h-30zM300 90h30v30h-30zM630 90h30v30h-30zM660 90h30v30h-30zM690 90h30v30h-30zM300 120h30v30h-30zM630 120h30v30h-30zM660 120h30v30h-30zM690 120h30v30h-30zM300 150h30v30h-30zM600 150h30v30h-30zM630 150h30v30h-30zM660 150h30v30h-30zM690 150h30v30h-30zM300 180h30v30h-30zM330 180h30v30h-30zM600 180h30v30h-30zM630 180h30v30h-30zM660 180h30v30h-30zM690 180h30v30h-30zM330 210h30v30h-30zM360 210h30v30h-30zM570 210h30v30h-30zM600 210h30v30h-30zM630 210h30v30h-30zM660 210h30v30h-30zM690 210h30v30h-30zM330 240h30v30h-30zM360 240h30v30h-30zM390 240h30v30h-30zM420 240h30v30h-30zM480 240h30v30h-30zM510 240h30v30h-30zM540 240h30v30h-30zM570 240h30v30h-30zM600 240h30v30h-30zM630 240h30v30h-30zM660 240h30v30h-30zM690 240h30v30h-30zM360 270h30v30h-30zM390 270h30v30h-30zM420 270h30v30h-30zM450 270h30v30h-30zM480 270h30v30h-30zM510 270h30v30h-30zM540 270h30v30h-30zM570 270h30v30h-30zM600 270h30v30h-30zM630 270h30v30h-30zM660 270h30v30h-30zM690 270h30v30h-30z" fill-opacity="0.22"/>
<path class="f2" d="M330 0h30v30h-30zM540 0h30v30h-30zM570 0h30v30h-30zM330 30h30v30h-30zM540 30h30v30h-30zM570 30h30v30h-30zM600 30h30v30h-30zM330 60h30v30h-30zM570 60h30v30h-30zM600 60h30v30h-30zM330 90h30v30h-30zM570 90h30v30h-30zM600 90h30v30h-30zM330 120h30v30h-30zM540 120h30v30h-30zM570 120h30v30h-30zM600 120h30v30h-30zM330 150h30v30h-30zM360 150h30v30h-30zM540 150h30v30h-30zM570 150h30v30h-30zM360 180h30v30h-30zM390 180h30v30h-30zM510 180h30v30h-30zM540 180h30v30h-30zM570 180h30v30h-30zM390 210h30v30h-30zM420 210h30v30h-30zM450 210h30v30h-30zM480 210h30v30h-30zM510 210h30v30h-30zM540 210h30v30h-30zM450 240h30v30h-30z" fill-opacity="0.33"/>
<path class="f2" d="M360 0h30v30h-30zM480 0h30v30h-30zM510 0h30v30h-30zM510 30h30v30h-30zM510 60h30v30h-30zM540 60h30v30h-30zM360 90h30v30h-30zM510 90h30v30h-30zM540 90h30v30h-30zM360 120h30v30h-30zM510 120h30v30h-30zM390 150h30v30h-30zM480 150h30v30h-30zM510 150h30v30h-30zM420 180h30v30h-30zM450 180h30v30h-30zM480 180h30v30h-30z" fill-opacity="0.44"/>
<path class="f2" d="M390 0h30v30h-30zM420 0h30v30h-30zM450 0h30v30h-30zM360 30h30v30h-30zM390 30h30v30h-30zM420 30h30v30h-30zM450 30h30v30h-30zM480 30h30v30h-30zM360 60h30v30h-30zM390 60h30v30h-30zM420 60h30v30h-30zM450 60h30v30h-30zM480 60h30v30h-30zM390 90h30v30h-30zM420 90h30v30h-30zM450 90h30v30h-30zM480 90h30v30h-30zM390 120h30v30h-30zM420 120h30v30h-30zM450 120h30v30h-30zM480 120h30v30h-30zM420 150h30v30h-30zM450 150h30v30h-30z" fill-opacity="0.55"/>
<path class="f1" d="M60 30h30v30h-30zM30 60h30v30h-30zM90 60h30v30h-30zM30 90h30v30h-30zM60 90h30v30h-30zM90 90h30v30h-30zM120 90h30v30h-30zM150 90h30v30h-30zM30 120h30v30h-30zM60 120h30v30h-30zM90 120h30v30h-30zM120 120h30v30h-30zM60 150h30v30h-30zM120 150h30v30h-30zM150 150h30v30h-30zM60 180h30v30h-30zM120 180h30v30h-30zM90 210h30v30h-30z" fill-opacity="0.44"/>
<path class="f1" d="M60 60h30v30h-30zM150 120h30v30h-30zM90 150h30v30h-30zM90 180h30v30h-30z" fill-opacity="0.55"/>
<path class="edge dash" d="M236.4 0L238.8 7.5L240.6 15L242.4 22.5L244.2 30L246 37.5L248.4 45L250.2 52.5L252 60L253.8 67.5L255.6 75L256.8 82.5L258.6 90L260.4 97.5L261.6 105L262.8 112.5L264 120L265.2 127.5L266.4 135L267.6 142.5L268.2 150L268.8 157.5L269.4 165L270 172.5L270.6 180L271.2 187.5L271.8 195L272.4 202.5L272.4 210L273 217.5L273 225L273.6 232.5L273.6 240L273.6 247.5L273.6 255L273.6 262.5L273.6 270L273.6 277.5L273.6 285L273.6 292.5L273.6 300"/>
<path class="edge" d="M165 135L195 135L225 135L255 135L285 135L315 135L345 135L375 135L405 135L435 135L465 135L495 135L525 135L555 135L585 135L615 135L645 135"/>
<path class="s3" d="M165 135L195 165L225 195L255 225L285 255L315 285L345 285L375 285L405 285L435 285L465 285L495 285L525 285L555 255L585 225L615 195L645 165L645 135" stroke-width="3.4"/>
<circle class="f1" cx="75" cy="75" r="9"/>
<circle class="f1" cx="105" cy="195" r="9"/>
<circle class="f1" cx="165" cy="135" r="9"/>
<rect class="f2" x="427" y="127" width="16" height="16"/>
<rect class="f2" x="457" y="67" width="16" height="16"/>
<rect class="f2" x="397" y="37" width="16" height="16"/>
<rect class="hot" x="633" y="123" width="24" height="24" rx="12"/>
<text x="645" y="114" class="th" text-anchor="middle">objective</text>
<text x="40" y="30" class="th">friendly</text>
<text x="478" y="30" class="th">enemy</text>
<text x="422" y="276" class="th" text-anchor="middle">route with threat cost</text>
<text x="312" y="126" class="t2" text-anchor="middle">shortest route</text>
</svg>
<figcaption>An influence map on a 24 × 10 grid (circles friendly, squares enemy). The dashed line is where the two sides balance: the front. Adding threat to the movement cost turns the shortest route into a flank that is 30% longer, with no flanking behavior written anywhere.</figcaption>
</figure>

Recomputed a few times per second, the map answers tactical questions by simple lookups: safe cells (low enemy influence), front lines (near zero with high total magnitude), and flanking routes (paths through low-influence cells). Separate layers (threat, visibility, resources) can be combined per query.

### Position Evaluation and Cover

Rather than hard-coding where an agent should stand, most modern games **generate candidate points and score them**. Unreal's **Environment Query System (EQS)** formalises this: a generator produces points (a grid around the agent, cover markers, navmesh samples), tests filter and score them (distance, line of sight to the threat, path length, dot product with the threat direction), and the best point is returned.

```python
def score_cover(point, agent, threats, weights):
    s = 0.0
    s += weights.protection * sum(not line_of_sight(point, t) for t in threats)
    s -= weights.distance * path_distance(agent.position, point)
    s += weights.firing * sum(can_peek_and_shoot(point, t) for t in threats)
    s -= weights.exposure * exposed_path_length(agent.position, point, threats)
    return s
```

### Squads and Coordination

| Concern | Common approaches |
|---------|-------------------|
| Formations | Slot-based formations anchored to a virtual leader; slots re-assigned as agents fall behind |
| Roles | Assign roles (suppressor, flanker, rusher) from a squad-level decision, then run individual behavior per role |
| Communication | Shared squad blackboard; *announce* intentions ("flanking left") so players can read the plan |
| Token systems | Limit how many enemies may attack the player at once; agents request an attack token |

Attack tokens are a clear example of fun over optimality: a crowd of enemies that all attack simultaneously is realistic and miserable, so games queue them.

## Machine Learning and Language Models

Learned behavior is rarer in shipped games than in research because it is expensive to train, hard to predict and hard for a designer to adjust. Where it ships, it usually has a bounded role.

### Reinforcement and Imitation Learning

| Use | Status | Examples |
|-----|--------|----------|
| Superhuman opponents in research | Demonstrated | AlphaStar (StarCraft II), OpenAI Five (Dota 2) |
| Shipped learned opponents | Rare, in bounded domains | Sony AI's **GT Sophy** (Nature, 2022), added to *Gran Turismo 7* as a racing opponent |
| Automated playtesting and QA | Common in large studios | RL or scripted bots exploring levels for stuck spots and exploits |
| Physics-based character control | Growing | Learned locomotion and recovery policies |
| Imitation from player data | Niche | Driving and racing opponents; "ghost" behaviors |

**Unity ML-Agents** is the most widely used open toolkit; version 4.0 (August 2025) needs Unity 6. It trains agents with PPO, SAC and imitation learning (behavioral cloning, GAIL) against Unity scenes and runs the resulting networks in the game through Unity's Sentis inference package. RL in general is covered in [Reinforcement Learning](../technology/ai/reinforcement-learning.html).

### LLM-Driven Characters

Several games have used language models for dialogue and high-level decisions. The best documented is *PUBG* Ally, an AI teammate built by KRAFTON with NVIDIA's ACE tools, which ran as a public beta in June 2026. It splits the work in two. A behavior tree handles movement, aiming and combat at the game's tick rate and never waits for the model. A 2-billion-parameter language model running on the player's own GPU listens, plans and talks. The whole system fits on cards with 8 GB of memory next to the game itself ([KRAFTON's account](https://developer.nvidia.com/blog/how-krafton-built-pubg-ally-a-co-playable-character-powered-by-nvidia-ace/)).

The same **hybrid** pattern recurs elsewhere: the language model interprets speech or text and chooses an intent from a constrained set, and conventional systems (behavior trees, navigation, animation) execute it.

```mermaid
flowchart LR
    P["Player speech<br/>or text"] --> ASR["Speech recognition"]
    ASR --> LLM["Small language model<br/>+ character prompt<br/>+ game-state summary"]
    LLM -->|"structured intent<br/>(e.g. loot, follow, attack)"| V["Validator<br/>allowed actions only"]
    V --> BT["Behavior tree /<br/>StateTree"]
    BT --> Nav["Navigation,<br/>animation"]
    LLM -->|"dialogue line"| TTS["Text-to-speech"]
```

The main constraints are latency (a reply must start within about a second), per-player compute or API cost, VRAM contention with rendering on local deployments, and keeping the character on-script and within content rules. Validating model output against an allow-list of actions, and never letting it modify game state directly, is the key safeguard.

## Engine Support

| Engine | Decision making | Navigation | Other AI features |
|--------|-----------------|------------|-------------------|
| Unreal Engine 5 | Behavior Trees with blackboards and observer aborts; **StateTree** (increasingly preferred for new work) | Recast-based navmesh, dynamic tiles, Detour crowds, nav links | AI Perception component, EQS, Smart Objects, **Mass** entity framework for large crowds |
| Unity 6 | **Unity Behavior** package (behavior graphs); many asset-store BT/utility tools | **AI Navigation** package (NavMeshSurface, links, modifiers) | ML-Agents for training, Sentis for running ONNX models |
| Godot 4 | No built-in BT; plugins such as LimboAI and Beehave | NavigationServer2D/3D with navmesh baking, avoidance (RVO) | None built in |
| Custom engines | Usually in-house BT/HTN/utility frameworks | Recast/Detour is the common open-source choice | Varies |

## Performance

AI competes with rendering, physics and gameplay for the frame. Typical budgets are a few milliseconds for all AI, so the cost per agent has to fall as the number of agents rises. At 2 ms per frame, 200 agents that all think every frame get 10 microseconds each; the same agents thinking at 6 Hz in a 60 Hz game get 100.

### AI Level of Detail

| Agent situation | Treatment |
|-----------------|-----------|
| On screen, near the player | Full perception, decision updates at 10+ Hz, full steering and animation |
| On screen, distant | Decision updates at 1-5 Hz, simplified perception, cheaper avoidance |
| Off screen, nearby | Coarse simulation; teleport-free but low-frequency movement |
| Far away | Statistical or schedule-based simulation ("the guard is at the gate from 8 to 5") |

### Time Slicing

Spread expensive work across frames with a per-frame budget. Using a real clock and a round-robin queue keeps any one frame from overrunning:

```python
import time
from collections import deque

class AIScheduler:
    def __init__(self, agents, budget_ms=2.0):
        self.queue = deque(agents)
        self.budget = budget_ms / 1000.0

    def update(self):
        start = time.perf_counter()
        for _ in range(len(self.queue)):          # visit each agent at most once per frame
            if time.perf_counter() - start >= self.budget:
                break
            agent = self.queue.popleft()
            agent.think()
            self.queue.append(agent)
```

Pathfinding requests are usually queued the same way, and long searches are paused and resumed across frames.

### Data Layout and Threading

- **Spatial partitioning** (uniform grids, spatial hashing, quadtrees/octrees, BVHs) makes neighbour and perception queries cheap. Uniform grids or hashing are usually best for similar-sized moving agents.
- **Batch and parallelise.** Perception raycasts, steering and avoidance are independent per agent and suit job systems. Data-oriented frameworks (Unreal's Mass, Unity's DOTS/ECS) process thousands of agents by storing their data in contiguous arrays.
- **Event-driven evaluation.** Re-evaluate decisions when relevant blackboard values change rather than every frame.

## See also

- [Graphs & Search](../algorithms/graphs-and-search.html): A* and Dijkstra in detail
- [Reinforcement Learning](../technology/ai/reinforcement-learning.html): the theory behind learned agents
- [Unreal Engine](../technology/unreal.html): the framework that hosts behavior trees, StateTree and Mass
- [Procedural Generation](../gamedev/procedural-generation.html): building the worlds agents navigate
- [Multiplayer Networking](../gamedev/multiplayer-networking.html): why AI runs on the server
