---
layout: docs
title: "Game Dev: Multiplayer Networking"
description: "How online games hide latency and packet loss: authoritative servers, prediction, reconciliation, interpolation, lag compensation, rollback and bandwidth."
permalink: /docs/gamedev/multiplayer-networking.html
---

Netcode keeps several machines in agreement about a fast-changing world while the network between them delays every message by tens of milliseconds, drops some and reorders others. Light in fiber covers about 200 km per millisecond, so a round trip between London and New York (5,570 km) cannot take less than about 56 ms, while a player notices far shorter delays between a key press and its effect. No protocol removes that delay. Good netcode hides it, by showing each player something slightly wrong and repairing it before they notice.

The lab shows one player on three machines. The other pieces of this page are the reasons the three pictures can differ without anyone minding.

{% include lab.html id="netcode" title="One player on three machines" caption="Hold the pointer on the strips to walk, or watch the automatic run. Turn off prediction to feel the round trip. Turn off reconciliation to see why adopting the server's state is not enough: every snapshot throws away what you predicted since, so the player waits for the server at each start and slides on at each stop. Then raise loss with interpolation off and on. Knock the player back to see a correction the client could not predict. Dashed circles mark the server's position." %}

Four ideas do most of the work:

- **One authority.** The server's simulation is the truth. Clients send inputs, not results.
- **Predict locally.** Your own actions are shown at once and corrected later if the server disagrees.
- **Show others in the past.** Remote players are drawn from data that has already arrived, slightly late but smooth.
- **Rewind for fairness.** The server judges a shot against the world the shooter saw.

## Network Topologies

The first decision is where the authoritative simulation runs.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Eight players connected through a server, in a full mesh, and through a relay">
<path class="edge" d="M120 125L120 47M120 125L175.2 69.8M120 125L198 125M120 125L175.2 180.2M120 125L120 203M120 125L64.8 180.2M120 125L42 125M120 125L64.8 69.8"/>
<circle class="w1" cx="120" cy="47" r="11"/>
<circle class="w1" cx="175.2" cy="69.8" r="11"/>
<circle class="w1" cx="198" cy="125" r="11"/>
<circle class="w1" cx="175.2" cy="180.2" r="11"/>
<circle class="w1" cx="120" cy="203" r="11"/>
<circle class="w1" cx="64.8" cy="180.2" r="11"/>
<circle class="w1" cx="42" cy="125" r="11"/>
<circle class="w1" cx="64.8" cy="69.8" r="11"/>
<rect class="w2" x="86" y="105" width="68" height="40" rx="6"/>
<text x="120" y="130" class="th" text-anchor="middle">Server</text>
<text x="120" y="24" class="th" text-anchor="middle">Client-server</text>
<text x="120" y="238" class="t2" text-anchor="middle">8 links; one sends state to all</text>
<path class="edge" d="M360 47L415.2 69.8M360 47L438 125M360 47L415.2 180.2M360 47L360 203M360 47L304.8 180.2M360 47L282 125M360 47L304.8 69.8M415.2 69.8L438 125M415.2 69.8L415.2 180.2M415.2 69.8L360 203M415.2 69.8L304.8 180.2M415.2 69.8L282 125M415.2 69.8L304.8 69.8M438 125L415.2 180.2M438 125L360 203M438 125L304.8 180.2M438 125L282 125M438 125L304.8 69.8M415.2 180.2L360 203M415.2 180.2L304.8 180.2M415.2 180.2L282 125M415.2 180.2L304.8 69.8M360 203L304.8 180.2M360 203L282 125M360 203L304.8 69.8M304.8 180.2L282 125M304.8 180.2L304.8 69.8M282 125L304.8 69.8"/>
<circle class="w1" cx="360" cy="47" r="11"/>
<circle class="w1" cx="415.2" cy="69.8" r="11"/>
<circle class="w1" cx="438" cy="125" r="11"/>
<circle class="w1" cx="415.2" cy="180.2" r="11"/>
<circle class="w1" cx="360" cy="203" r="11"/>
<circle class="w1" cx="304.8" cy="180.2" r="11"/>
<circle class="w1" cx="282" cy="125" r="11"/>
<circle class="w1" cx="304.8" cy="69.8" r="11"/>
<text x="360" y="24" class="th" text-anchor="middle">Peer-to-peer mesh</text>
<text x="360" y="238" class="t2" text-anchor="middle">28 links; every peer uploads to 7</text>
<path class="edge dash" d="M600 125L600 47M600 125L655.2 69.8M600 125L678 125M600 125L655.2 180.2M600 125L600 203M600 125L544.8 180.2M600 125L522 125M600 125L544.8 69.8"/>
<circle class="w1" cx="600" cy="47" r="11"/>
<circle class="w1" cx="655.2" cy="69.8" r="11"/>
<circle class="w1" cx="678" cy="125" r="11"/>
<circle class="w1" cx="655.2" cy="180.2" r="11"/>
<circle class="w1" cx="600" cy="203" r="11"/>
<circle class="w1" cx="544.8" cy="180.2" r="11"/>
<circle class="w1" cx="522" cy="125" r="11"/>
<circle class="w1" cx="544.8" cy="69.8" r="11"/>
<rect class="box" x="570" y="108" width="60" height="34" rx="6"/>
<text x="600" y="130" text-anchor="middle">Relay</text>
<text x="600" y="24" class="th" text-anchor="middle">Relay</text>
<text x="600" y="238" class="t2" text-anchor="middle">8 links; relay only forwards</text>
</svg>
<figcaption>Eight players under three topologies. Tinted nodes run the simulation. Only the server version has a single trusted copy; a relay has the wiring of a server but none of the authority.</figcaption>
</figure>

### Client-Server

Every client talks only to a central **server** that owns the canonical simulation. Clients send inputs up; the server sends state down.

- **Dedicated server.** A headless process in a datacenter with no local player. Standard for competitive and large-scale games (*Counter-Strike 2*, *Valorant*, *Fortnite*).
- **Listen server.** One player's machine also hosts. It costs nothing to operate, but the host has zero latency, can tamper with the simulation, and takes the session down if they leave unless the game supports **host migration**.

A single authority makes cheating hard, keeps state consistent, and scales to large player counts. The costs are at least one round trip before any action becomes "real," which prediction hides, and the expense of running servers.

### Peer-to-Peer

Peers connect directly with no central authority. Two sub-models exist:

- **Deterministic lockstep.** Peers exchange only *inputs*, and each runs the same deterministic simulation. This is the traditional RTS model (*StarCraft*, *Age of Empires*), where streaming the state of thousands of units would be too expensive. It needs bit-exact determinism across machines, and in its basic form every peer waits for the slowest peer's input.
- **Replicated-state P2P.** Peers send state directly. Simpler, but trust is spread across every peer and bandwidth grows with peer count.

A full mesh of $N$ peers has

$$
L = \frac{N(N-1)}{2}
$$

links, and each peer uploads to $N-1$ others. For eight peers that is 28 links, and each home connection has to upload everything seven times. P2P also has to traverse NAT (via STUN/ICE-style hole punching, with a relay fallback) and exposes players' IP addresses to each other.

### Relays and Hybrids

Many shipping games mix models. Backend services handle accounts, matchmaking, persistence, and anti-cheat, while gameplay traffic goes over P2P or through **relay servers**. A relay forwards packets without simulating anything, which solves NAT traversal, hides player IP addresses (a DDoS defense), and can route over a private backbone; Valve's Steam Datagram Relay is a prominent example. Fighting games typically run P2P rollback over relays. Unity's Netcode for GameObjects adds a **distributed authority** topology, in which clients each own authority over some objects and a cloud service relays and arbitrates state; it suits cooperative games where server cost matters more than cheat resistance.

### Choosing a Topology

| Criterion | Dedicated server | Listen server | Deterministic lockstep | Replicated P2P |
|-----------|------------------|---------------|------------------------|----------------|
| Cheat resistance | High | Medium (host trusted) | Medium (inputs validated by all; map hacks easy) | Low |
| Latency to act | 1 RTT, hidden by prediction | 0 for host, 1 RTT for others | Input delay, or rollback | Half an RTT per peer |
| Bandwidth | Server fans out state | Host fans out | Tiny (inputs only) | Grows with peers squared |
| Player count | Hundreds or more | Tens | Tens | A handful |
| Operating cost | High | None | Low (relay only) | Low (relay only) |
| Typical genres | FPS, battle royale, MMO | Co-op, casual | RTS, fighting games | Small co-op |

## The Authoritative Server

In an **authoritative** model the server's simulation is correct by definition and each client's view is an optimistic guess the server may overrule. The client never tells the server where it is. It sends intent ("tick 4012: W held, jump pressed"), and the server runs the movement code to decide where the player ends up.

That separation is the foundation of anti-cheat. A client claiming "I am at (9999, 9999) with 999 health" is ignored because the server computes those values itself. What remains are **information cheats** (wallhacks and radar using state the server sent) and **input cheats** (aimbots and triggerbots that send plausible but superhuman input), which need other defenses (see [Cheating and Trust](#cheating-and-trust)).

The server runs a **fixed-timestep** loop:

```python
# Server main loop at a fixed tick rate (e.g. 64 Hz -> 15.625 ms per tick)
while running:
    tick += 1
    for client in clients:
        inputs = client.input_buffer.pop_for_tick(tick)   # buffered, possibly late
        simulate_player(client.player, inputs, TICK_DT)   # server is the physics authority
    run_game_logic(tick)                                   # combat, scoring, pickups
    history.record(tick, world.snapshot())                 # for lag compensation
    for client in clients:
        send_snapshot(client, relevant_state(client), ack=client.last_input_seq)
    sleep_until_next_tick()
```

### Tick Rate

A higher tick rate shrinks the time quantum between client and server, at a roughly linear cost in CPU and bandwidth. A tick is 7.8 ms at 128 Hz and 50 ms at 20 Hz. Commonly reported rates; Riot and Valve have confirmed theirs, the others come mostly from community measurement:

| Game | Server tick rate |
|------|------------------|
| *Valorant* | 128 Hz |
| *Counter-Strike 2* | 64 Hz, with sub-tick timestamps on inputs |
| *Overwatch 2* | About 63 Hz |
| *Fortnite* | 30 Hz |
| *Apex Legends*, *Call of Duty: Warzone* | About 20 Hz |
| Many MMOs | 10 to 20 Hz |

*Counter-Strike 2*'s **sub-tick** system stamps each input with the precise moment it happened between ticks, and the server evaluates shots and movement at that moment rather than at the tick boundary. This decouples input precision from tick rate, though the server still simulates and broadcasts at 64 Hz.

Server-side validation also covers input sanity (no impossible speed or turn rate), rate limits, and running the same collision code as the client, so the server never accepts a position inside a wall.

## Client-Side Prediction and Reconciliation

If a client waited a round trip on every key press, a 100 ms ping would mean 100 ms of input lag. **Client-side prediction** runs the same movement code locally and shows the result immediately, then corrects it when the server's answer arrives. This model was popularized by *QuakeWorld* and the Quake 3 and Source engines, and is standard in modern shooters.

### The Loop

1. Each frame, the client samples input, tags it with a **sequence number**, and sends it to the server. Clients usually resend the last few inputs in every packet so a single lost packet does not lose input.
2. The client immediately applies the input to its local predicted state and renders the result.
3. The client keeps each unacknowledged input, and the state it predicted, in a ring buffer.
4. The server processes inputs in order and returns authoritative state stamped with the **last input sequence number it applied**.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>C: Apply input #41 locally (predict)
    C->>S: Input #41
    C->>C: Apply input #42 locally (predict)
    C->>S: Input #42
    S->>S: Simulate #41
    S-->>C: State after #41 (ack = 41)
    C->>C: Compare with predicted state at #41
    Note over C: On mismatch: reset to server state,<br/>then replay #42 and any later inputs
    C->>C: Apply input #43 locally (predict)
```

### Reconciliation

The server's answer is always about the past. At 200 ms round trip and 5 m/s, the position in a snapshot is 1 m behind where the player already is on screen, even when the prediction was perfect. Comparing it with the present would report an error of 1 m every time, so the client compares like with like: the server's state after input $n$ against its own prediction after input $n$.

When a snapshot acknowledges input $n$, the client compares the state it predicted at $n$ with the authoritative state:

- If they match within a tolerance, the prediction was right. Drop buffered inputs up to $n$.
- If they differ (a lost input, an unpredicted collision, knockback from another player, a server-side slow effect), the client **resets to the authoritative state** and **replays** every input after $n$ to bring the prediction back to the present.

```python
def on_server_state(snapshot):
    if snapshot.ack_seq <= last_ack:                 # late or duplicate packet
        return
    predicted = prediction_history[snapshot.ack_seq]
    pending.drop_through(snapshot.ack_seq)           # the server has applied these

    if distance(predicted, snapshot.player_state) > EPSILON:
        before = local_player.state.position
        state = snapshot.player_state.copy()         # adopt the truth, which is one round trip old
        for inp in pending:                          # replay everything the server has not seen yet
            state = simulate_player(state, inp, TICK_DT)
            prediction_history[inp.seq] = state
        local_player.state = state
        # Physics uses the new state at once; the drawn model eases over to it.
        local_player.visual_offset += before - state.position
```

The invariant is that **client and server run identical movement code on the same fixed timestep**. If they diverge (a different gravity constant, a different collision epsilon), reconciliation corrects the player constantly and they "rubber-band." Corrections are applied to the simulation state immediately but smoothed on the rendered model over a few frames so a small error does not look like a teleport. Prediction usually covers only what the local player controls (movement, weapon fire, cooldowns); other players cannot be predicted reliably and are interpolated instead.

## Rollback Netcode

**Rollback** extends prediction to the whole game state and is the standard for modern fighting games, popularized by Tony Cannon's GGPO library (open-sourced under the MIT license in 2019). Each peer:

1. Predicts the remote player's input for the current frame, usually "same as last frame."
2. Simulates immediately with that guess and saves a snapshot of the game state.
3. When the real input for an earlier frame arrives and differs from the guess, **restores** the snapshot from that frame and **re-simulates** every frame up to the present within a single rendered frame.

<figure class="fig">
<svg viewBox="0 0 720 240" role="img" aria-label="Frames 102 to 105 were simulated on guesses; the real input for 103 differed, so 103 to 106 are simulated again">
<defs><marker id="rb-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="223" y="20" class="th" text-anchor="middle">100</text>
<text x="297" y="20" class="th" text-anchor="middle">101</text>
<text x="371" y="20" class="th" text-anchor="middle">102</text>
<text x="445" y="20" class="th" text-anchor="middle">103</text>
<text x="519" y="20" class="th" text-anchor="middle">104</text>
<text x="593" y="20" class="th" text-anchor="middle">105</text>
<text x="667" y="20" class="th" text-anchor="middle">106</text>
<text x="8" y="20" class="t2">Frame</text>
<text x="8" y="52" class="th">First pass</text>
<text x="8" y="68" class="t2">as shown to you</text>
<text x="8" y="116" class="th">Real input</text>
<text x="8" y="132" class="t2">in at frame 106</text>
<text x="8" y="180" class="th">Second pass</text>
<text x="8" y="196" class="t2">before drawing 106</text>
<rect class="w3" x="190" y="34" width="66" height="42" rx="5"/>
<text x="223" y="60" class="t2" text-anchor="middle">known</text>
<rect class="w3" x="264" y="34" width="66" height="42" rx="5"/>
<text x="297" y="60" class="t2" text-anchor="middle">known</text>
<rect class="w4 dash" x="338" y="34" width="66" height="42" rx="5"/>
<text x="371" y="60" class="t2" text-anchor="middle">guess</text>
<rect class="w4 dash" x="412" y="34" width="66" height="42" rx="5"/>
<text x="445" y="60" class="t2" text-anchor="middle">guess</text>
<rect class="w4 dash" x="486" y="34" width="66" height="42" rx="5"/>
<text x="519" y="60" class="t2" text-anchor="middle">guess</text>
<rect class="w4 dash" x="560" y="34" width="66" height="42" rx="5"/>
<text x="593" y="60" class="t2" text-anchor="middle">guess</text>
<rect class="w3" x="338" y="98" width="66" height="42" rx="5"/>
<text x="371" y="124" class="t2" text-anchor="middle">same</text>
<rect class="w2" x="412" y="98" width="66" height="42" rx="5"/>
<text x="445" y="124" class="t2" text-anchor="middle">changed</text>
<rect class="box" x="338" y="162" width="66" height="42" rx="5"/>
<text x="371" y="188" class="t2" text-anchor="middle">restore</text>
<rect class="w1" x="412" y="162" width="66" height="42" rx="5"/>
<text x="445" y="188" class="t2" text-anchor="middle">step</text>
<rect class="w1" x="486" y="162" width="66" height="42" rx="5"/>
<text x="519" y="188" class="t2" text-anchor="middle">step</text>
<rect class="w1" x="560" y="162" width="66" height="42" rx="5"/>
<text x="593" y="188" class="t2" text-anchor="middle">step</text>
<rect class="w1" x="634" y="162" width="66" height="42" rx="5"/>
<text x="667" y="188" class="t2" text-anchor="middle">step</text>
<text x="338" y="228" class="t2">one restore and four steps, all inside a single 16.7 ms frame</text>
</svg>
<figcaption>A rollback with inputs arriving four frames late. The guess for 102 was right and costs nothing. The guess for 103 was wrong, so the state after 102 is restored and the game steps forward again with the corrected input. Players see at most a small jump in the opponent’s animation.</figcaption>
</figure>

Rollback needs a **deterministic** simulation and cheap state save and restore, because a misprediction can force several frames to be re-simulated inside one 16.7 ms frame. Most implementations combine a small, fixed **input delay** (one to three frames) with rollback: the delay absorbs part of the latency so rollbacks are shorter and visual corrections rarer. The alternative, pure **delay-based** netcode, waits for remote input before simulating each frame; it never shows corrections, but it feels sluggish and degrades badly with jitter, which is why recent fighting games ship rollback.

## Lag Compensation

Prediction fixes the local player's feel but creates a fairness problem between players. On your screen, an enemy stands in a doorway; you fire. By the time your command reaches the server, the server's copy of the enemy has moved on, so without correction a well-aimed shot misses.

**Lag compensation** (server-side rewind) fixes this. The server keeps a short history of every hittable entity's position and hitboxes. When a fire command arrives it works out which moment the shooter was looking at, moves the other players' hitboxes back to that moment, performs the hit test, and restores the present.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="Timeline of a shot: snapshot travels 40 ms, waits 31 ms for interpolation, shot travels 40 ms, server rewinds 111 ms">
<defs><marker id="lc-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="8" y="42" class="th">Target</text>
<text x="8" y="148" class="th">Server</text>
<text x="8" y="248" class="th">Shooter</text>
<rect class="w2 dash" x="172.5" y="14" width="75" height="48" rx="6"/>
<rect class="w2" x="255.9" y="14" width="75" height="48" rx="6"/>
<text x="164" y="34" class="t2" text-anchor="end">position</text>
<text x="164" y="50" class="t2" text-anchor="end">at 0 ms</text>
<text x="339.4" y="34" class="t2">position at 111 ms: 0.56 m further on,</text>
<text x="339.4" y="50" class="t2">more than its own 0.5 m width</text>
<path class="edge" d="M210 72H293.4" marker-end="url(#lc-a)"/>
<path class="axis" d="M120 143H681.2"/>
<path class="axis" d="M120 243H681.2"/>
<path class="s2" d="M120 143L295 238" marker-end="url(#lc-a)"/>
<path class="s1" d="M447.8 243L620.8 149" marker-end="url(#lc-a)"/>
<path class="s3" d="M304 243H447.8" stroke-width="6"/>
<text x="234" y="185" class="t2">snapshot</text>
<text x="234" y="201" class="t2">40 ms</text>
<text x="375.9" y="232" class="t2" text-anchor="middle">interpolation 31 ms</text>
<text x="552.6" y="201" class="t2">shot 40 ms</text>
<circle class="f1" cx="120" cy="143" r="5"/>
<text x="120" y="133" text-anchor="start">target recorded</text>
<circle class="f1" cx="447.8" cy="243" r="5"/>
<text x="447.8" y="267" text-anchor="middle">sees target at its 0 ms position, fires</text>
<circle class="f1" cx="631.8" cy="143" r="5"/>
<text x="631.8" y="133" text-anchor="middle">shot arrives at 111 ms</text>
<path class="s4" d="M623.8 108H120" stroke-dasharray="6 4" marker-end="url(#lc-a)"/>
<text x="377.6" y="100" class="th" text-anchor="middle">rewind 80 + 31 = 111 ms</text>
</svg>
<figcaption>One shot at 80 ms round trip, with two 64 Hz snapshots of interpolation and a target running at 5 m/s. The hit test must use the target position from a full round trip plus the interpolation delay ago. Without the rewind, a perfectly aimed shot misses.</figcaption>
</figure>

The amount to rewind has three parts. The target's position took one downlink trip to reach the shooter, waited in the interpolation buffer, and the shot then took one uplink trip back:

$$
t_{\text{rewind}} \approx t_{\text{down}} + t_{\text{interp}} + t_{\text{up}} = \text{RTT} + t_{\text{interp}}
$$

In practice the client stamps each command with the server time it was rendering, and the server checks that the claim is plausible for that connection. The rewind is capped (Source allows one second by default, most newer games far less) so that a player with a very slow connection cannot shoot into the distant past.

The trade-off cannot be avoided. The shooter gets a fair shot, and the target sometimes dies "behind cover" because they were not behind cover on the shooter's screen. When the shooter's and target's views disagree by a round trip, only one can be treated as correct, and most competitive shooters **favor the shooter**, since missing a shot you clearly landed feels worse than occasionally dying late.

### Peeker's Advantage

A player who swings around a corner sees a stationary defender at once, because the peeker's own movement is predicted. The defender sees the peeker only after that movement has reached the server and come back out. Count the time until both shots reach the server, with one-way delays $p$ for the peeker and $h$ for the holder:

- The peeker reacts and fires: $r_p + p$.
- The holder waits for the peeker to appear, reacts, and fires: $p + h + r_h + h$.

The peeker's own delay $p$ is on both sides and cancels. With equal reaction times the peeker wins by $2h$, the *holder's* round trip, plus whatever the server and client buffer on the way. Riot's published analysis for *Valorant* counts about two server ticks and three client frames of buffering:

<figure class="fig">
<svg viewBox="0 0 724 182" role="img" aria-label="Stacked bars of peeker’s advantage: 141, 101 and 71 milliseconds">
<text x="209" y="22" class="t2">holder round trip</text>
<text x="395" y="22" class="t2">3 client frames</text>
<text x="550" y="22" class="t2">2 server ticks</text>
<text x="200" y="56" class="t2" text-anchor="end">60 ms ping, 60 fps, 64 Hz</text>
<rect class="w1" x="205" y="34" width="186" height="34"/>
<text x="298" y="56" class="t2" text-anchor="middle">60</text>
<rect class="w2" x="391" y="34" width="155" height="34"/>
<text x="468.5" y="56" class="t2" text-anchor="middle">50</text>
<rect class="w3" x="546" y="34" width="96.9" height="34"/>
<text x="594.4" y="56" class="t2" text-anchor="middle">31</text>
<text x="650.9" y="56" class="th">141 ms</text>
<text x="200" y="104" class="t2" text-anchor="end">35 ms ping, 60 fps, 128 Hz</text>
<rect class="w1" x="205" y="82" width="108.5" height="34"/>
<text x="259.3" y="104" class="t2" text-anchor="middle">35</text>
<rect class="w2" x="313.5" y="82" width="155" height="34"/>
<text x="391" y="104" class="t2" text-anchor="middle">50</text>
<rect class="w3" x="468.5" y="82" width="48.4" height="34"/>
<text x="492.7" y="104" class="t2" text-anchor="middle">16</text>
<text x="524.9" y="104" class="th">101 ms</text>
<text x="200" y="152" class="t2" text-anchor="end">35 ms ping, 144 fps, 128 Hz</text>
<rect class="w1" x="205" y="130" width="108.5" height="34"/>
<text x="259.3" y="152" class="t2" text-anchor="middle">35</text>
<rect class="w2" x="313.5" y="130" width="64.6" height="34"/>
<text x="345.8" y="152" class="t2" text-anchor="middle">21</text>
<rect class="w3" x="378.1" y="130" width="48.4" height="34"/>
<text x="402.3" y="152" class="t2" text-anchor="middle">16</text>
<text x="434.5" y="152" class="th">71 ms</text>
</svg>
<figcaption>Head start of the player who swings around the corner, using the buffering model Riot published for <em>Valorant</em>. Faster servers and lower ping help, but at 60 fps the client’s own three buffered frames are the largest share.</figcaption>
</figure>

Human reaction time is around 250 to 300 ms, so 141 ms is a large advantage and 71 ms still decides close fights. It can be reduced but not removed, and level design carries the rest: doorways that show a shoulder before a gun, and weapons that are inaccurate on the move.

## Interpolation and Extrapolation

Remote entities arrive as discrete snapshots at the server's send rate, far below a 144 Hz display's frame rate. Rendering each snapshot as it arrives looks like stutter and teleporting under packet loss. Two techniques smooth it.

### Entity Interpolation

The client deliberately renders remote entities slightly **in the past**, typically two snapshot intervals behind, so it almost always has a snapshot on each side of the render time. For render time $t$ between snapshots at $t_0$ and $t_1$:

$$
P(t) = P_0 + (P_1 - P_0)\,\frac{t - t_0}{t_1 - t_0}
$$

```python
def remote_position(buffer, now):
    render_time = now - INTERP_DELAY                 # e.g. 2 snapshot intervals
    s0, s1 = buffer.bracket(render_time)             # snapshots either side
    alpha = (render_time - s0.time) / (s1.time - s0.time)
    return lerp(s0.pos, s1.pos, alpha)               # slerp for rotations
```

Linear interpolation shows kinks at snapshot points; if snapshots carry velocity, **cubic Hermite** interpolation between position and velocity pairs gives smooth curves. The interpolation delay (100 ms by default in older Source games at 20 updates per second; much less at high send rates) is a latency-for-smoothness trade: a larger buffer rides out more jitter and loss but shows remote players further behind the present. That is the interpolation term in the rewind above.

### Extrapolation (Dead Reckoning)

If the next snapshot is late or lost, there is nothing to interpolate toward, so the client **extrapolates** from the last known velocity and acceleration:

$$
P(t) = P_0 + v_0\,(t - t_0) + \frac{1}{2}\,a_0\,(t - t_0)^2
$$

Dead reckoning keeps motion fluid through short gaps but is wrong whenever the entity changes direction, so it is limited to a short window (typically 100 to 250 ms) and corrected by blending toward fresh data rather than snapping. Games dominated by inertia, such as vehicle or flight games, can extrapolate much more reliably than twitchy character shooters.

## Replication Data Models

There are three main ways to move game state across the network, and most games use all three.

### Snapshots and Delta Compression

A **snapshot** is the relevant world state at one tick: positions, rotations, health, animation state. Full snapshots are simple but expensive, so servers **delta-compress** each snapshot against the last one the client **acknowledged**:

```text
Client acked tick 100:  {p1: full, p2: full, p3: full}
Snapshot 103 vs 100:    {p2: pos}                     # p1, p3 unchanged
Snapshot 104 vs 100:    {p1: health, p2: pos, p3: pos} # 103 not yet acked
```

Because each delta is relative to state the client is known to have, a lost packet only makes the next delta larger; it never corrupts state. This is the Quake 3 and Source model, and it pairs naturally with interpolation.

### Property Replication

Engine frameworks let you mark variables as **replicated**. The server tracks which have changed and sends updates to clients for which the object is relevant. It is per-property delta compression with good ergonomics, and it is the dominant model in commercial engines:

```cpp
// Unreal Engine: replicated property with a change callback
UPROPERTY(ReplicatedUsing = OnRep_Health)
float Health;

void AMyCharacter::GetLifetimeReplicatedProps(TArray<FLifetimeProperty>& OutLifetimeProps) const
{
    Super::GetLifetimeReplicatedProps(OutLifetimeProps);
    DOREPLIFETIME(AMyCharacter, Health);
}
```

Replicated properties are eventually consistent: a client sees the latest value, not necessarily every intermediate value.

### Remote Procedure Calls

An **RPC** is a one-shot event: "play this impact effect," "round over," "request to open this door." Replicated state describes *what is*; RPCs describe *what happened*. Directions are client-to-server (a request, always validated), server-to-client (a notification), and multicast (server to all relevant clients).

| Model | Describes | Behavior on packet loss | Best for |
|-------|-----------|-------------------------|----------|
| Snapshot / delta | Continuous world state | Self-healing via acked baseline | Positions, physics, many entities |
| Property replication | Per-object values | Engine resends latest value | Health, ammo, score, door state |
| RPC / event | Discrete events | Must be sent reliably if important | Round events, ability triggers, cosmetic effects |

Important RPCs travel on a **reliable, ordered** channel, since a lost "you died" is unacceptable. Snapshots travel **unreliably**, since a lost position update is superseded by the next one a few milliseconds later. This per-message choice is why games build their own protocols on UDP.

## Bandwidth and Transport

### Transport

Real-time games use **UDP** almost universally. TCP delivers everything in order, so one lost packet causes **head-of-line blocking**: all later data waits for the retransmission, which is wrong for a stream where only the newest position matters. Game protocols add their own sequencing, acknowledgement, selective reliability, fragmentation, and encryption on top of UDP; examples include ENet, Valve's GameNetworkingSockets, and the transport layers inside Unreal and Unity.

Browser games cannot open raw UDP sockets. They use **WebRTC data channels** (unreliable, unordered modes; mainly P2P) or **WebTransport** over HTTP/3, whose QUIC datagrams give UDP-like unreliable delivery to a server. WebSockets run over TCP and inherit head-of-line blocking. See [Network & I/O Optimization](../optimization/network-io-optimization.html) for a deeper protocol comparison.

### Budgeting Bandwidth

Bandwidth per client scales with send rate, the number of relevant entities, and bytes per entity:

$$
\text{bandwidth} \approx f_{\text{send}} \times N_{\text{entities}} \times B_{\text{entity}}
$$

At 60 snapshots a second, 20 visible entities, and 12 bytes each, that is 14.4 KB/s (115 kbit/s) per client before headers. For a 100-player server it is 11.5 Mbit/s of upload, continuously, for every match on the machine. The main tools:

<figure class="fig">
<svg viewBox="0 0 720 232" role="img" aria-label="Bits needed for one transform: 224 as floats, 82 quantized, 1 if unchanged">
<text x="8" y="24" class="th">32-bit floats: 224 bits</text>
<rect class="w1" x="8" y="34" width="99.2" height="34"/>
<text x="57.6" y="56" class="t2" text-anchor="middle">x 32</text>
<rect class="w1" x="107.2" y="34" width="99.2" height="34"/>
<text x="156.8" y="56" class="t2" text-anchor="middle">y 32</text>
<rect class="w1" x="206.4" y="34" width="99.2" height="34"/>
<text x="256" y="56" class="t2" text-anchor="middle">z 32</text>
<rect class="w2" x="305.6" y="34" width="99.2" height="34"/>
<text x="355.2" y="56" class="t2" text-anchor="middle">qx 32</text>
<rect class="w2" x="404.8" y="34" width="99.2" height="34"/>
<text x="454.4" y="56" class="t2" text-anchor="middle">qy 32</text>
<rect class="w2" x="504" y="34" width="99.2" height="34"/>
<text x="553.6" y="56" class="t2" text-anchor="middle">qz 32</text>
<rect class="w2" x="603.2" y="34" width="99.2" height="34"/>
<text x="652.8" y="56" class="t2" text-anchor="middle">qw 32</text>
<text x="8" y="100" class="th">Quantized: 82 bits</text>
<rect class="w1" x="8" y="110" width="55.8" height="34"/>
<text x="35.9" y="132" class="t2" text-anchor="middle">x 18</text>
<rect class="w1" x="63.8" y="110" width="55.8" height="34"/>
<text x="91.7" y="132" class="t2" text-anchor="middle">y 18</text>
<rect class="w1" x="119.6" y="110" width="43.4" height="34"/>
<text x="141.3" y="132" class="t2" text-anchor="middle">z 14</text>
<rect class="w3" x="163" y="110" width="6.2" height="34"/>
<text x="166.1" y="132" class="t2" text-anchor="middle">2</text>
<rect class="w2" x="169.2" y="110" width="31" height="34"/>
<text x="184.7" y="132" class="t2" text-anchor="middle">10</text>
<rect class="w2" x="200.2" y="110" width="31" height="34"/>
<text x="215.7" y="132" class="t2" text-anchor="middle">10</text>
<rect class="w2" x="231.2" y="110" width="31" height="34"/>
<text x="246.7" y="132" class="t2" text-anchor="middle">10</text>
<text x="274.2" y="125" class="t2">position to 1 cm on a 2 km map, 160 m of height;</text>
<text x="274.2" y="141" class="t2">2 bits naming the dropped quaternion component, then the other three</text>
<text x="8" y="176" class="th">Unchanged since the acknowledged snapshot: 1 bit</text>
<rect class="w4" x="8" y="186" width="3.1" height="34"/>
</svg>
<figcaption>One entity’s position and rotation, to scale. Quantization removes 63% of the bits with errors nobody can see; delta compression removes nearly all of the rest for entities that did not move.</figcaption>
</figure>

- **Quantization.** A position on a 2 km map at 1 cm precision has 200,000 possible values per axis, which fit in 18 bits instead of a 32-bit float. Rotations are sent as "smallest three" quaternions: drop the largest component, which can be reconstructed, and quantize the other three to 9 or 10 bits each.
- **Relevancy (area of interest).** Only send entities a client can plausibly perceive, by distance, line of sight, or spatial grid.
- **Prioritization.** Under a per-packet byte budget, send the most important entities first (nearby, recently changed, shooting at you) and let others accumulate priority until they are sent.
- **Variable send rates.** Distant or idle entities update less often.

Relevancy filtering is also an anti-cheat measure: state the server never sends cannot be displayed by a wallhack.

### Trade-Offs

Prediction with reconciliation tolerates small numerical differences between machines and suits shooters. Lockstep and rollback use very little bandwidth but need bit-exact determinism, which rules out many physics engines and careless floating-point code, and suit RTS and fighting games. A common split of authority gives the server everything that affects other players (damage, score, pickups) and leaves purely cosmetic state to each client.

## Engine Frameworks and Services

| Framework | Model | Notes |
|-----------|-------|-------|
| Unreal Engine replication | Server-authoritative property replication plus RPCs; relevancy and priority per actor | Character movement has built-in prediction; the opt-in **Iris** system targets larger worlds and player counts; see [Unreal Engine](../technology/unreal.html#networking-and-multiplayer) for its status |
| Unity Netcode for GameObjects | Server-authoritative, host, or distributed authority | Aimed at casual and co-op games; prediction is left to the developer |
| Unity Netcode for Entities | ECS-based, server-authoritative | Built-in client prediction, interpolation, and lag compensation for competitive games |
| Godot high-level multiplayer | `MultiplayerSpawner` and `MultiplayerSynchronizer` nodes, RPCs | Transports include ENet, WebSocket, and WebRTC |
| Photon Fusion / Photon Quantum | Fusion: state transfer with prediction; Quantum: deterministic rollback | Commercial, hosted relay infrastructure |
| GGPO and derivatives | Deterministic P2P rollback | Common in fighting games and emulators |

For dedicated-server fleets, **Agones** (an open-source, Kubernetes-based game-server orchestrator), Amazon GameLift, and similar services allocate and autoscale server instances; see [Kubernetes](../technology/kubernetes/) for the underlying orchestration model.

## Cheating and Trust

Server authority removes the largest class of cheats, but not all of them:

| Cheat | Defense |
|-------|---------|
| Speed, teleport, and god-mode hacks | Server authority: simulate, never trust client state |
| Wallhacks and radar | Relevancy and visibility culling on the server (do not send hidden enemies) |
| Aimbots and triggerbots | Behavioral and statistical detection; client anti-cheat |
| Lag switching | Cap lag-compensation windows; penalize or drop inputs that arrive very late |
| Packet tampering and replay | Encryption, sequence numbers, session keys |
| DDoS against hosts | Dedicated servers or relays that hide player IP addresses |

Client-side anti-cheat (Easy Anti-Cheat, BattlEye, Riot Vanguard and others) inspects the local machine for known cheat software; several run kernel-mode drivers, which is effective against sophisticated cheats but controversial for security and privacy reasons. It complements server authority rather than replacing it.

## Matchmaking

Before any gameplay runs, players have to be grouped into sessions and assigned to servers. A matchmaker balances three competing goals:

- **Skill balance.** A rating system estimates each player's skill and pairs players with similar ratings (see below).
- **Connection quality.** Choose the datacenter that minimizes the worst ping in the lobby. This conflicts with skill balance: a perfectly skill-matched lobby spread across three continents plays worse than a looser one in one region.
- **Queue time.** Tighter skill and ping windows mean fewer eligible opponents and longer waits, so matchmakers widen the windows as a ticket waits.

### Rating Systems

**Elo** tracks a single number per player. **Glicko-2** adds a rating deviation (uncertainty) and volatility, so new or returning players move quickly and established ones slowly. Microsoft's **TrueSkill** and **TrueSkill 2** model team games with a Bayesian skill distribution per player, and **OpenSkill** provides open-source implementations of similar models. Elo's expected score for player A against player B is

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

and after a game A's rating changes by $K(S_A - E_A)$, where $S_A$ is the actual result (1, 0.5, or 0) and $K$ sets the step size. An upset therefore moves ratings more than an expected result.

### Pipeline

```mermaid
flowchart TD
    P["Player or party presses Find Match"] --> T["Create ticket<br/>(rating, region pings, party, mode)"]
    T --> M["Matchmaker pools tickets"]
    M --> Q{"Balanced match within<br/>current skill and ping windows?"}
    Q -- "No" --> W["Wait; widen windows over time"]
    W --> M
    Q -- "Yes" --> A["Allocate a game server<br/>(fleet orchestrator)"]
    A --> C["Players connect;<br/>netcode loop takes over"]
```

At scale, matchmaking also handles **parties** (a coordinated group of five should face comparable coordination), **backfill** (filling slots left by leavers), **role queues**, and **server allocation** tied to queue depth. Open-source components such as Open Match (matchmaking logic) and Agones (server allocation) implement this pipeline on Kubernetes.

## Further Reading

- Gabriel Gambetta, [*Fast-Paced Multiplayer*](https://www.gabrielgambetta.com/client-server-game-architecture.html): prediction, reconciliation, interpolation and lag compensation with live demos.
- Glenn Fiedler, [*Gaffer On Games*](https://gafferongames.com/): reliability over UDP, snapshot compression and deterministic lockstep.
- Yahn Bernier (Valve, 2001), *Latency Compensating Methods in Client/Server In-game Protocol Design and Optimization*: the original account of the rewind.
- Riot Games, [*Peeking into VALORANT's Netcode*](https://technology.riotgames.com/node/111): the source of the peeker's advantage model above.
- Timothy Ford, *Overwatch Gameplay Architecture and Netcode* (GDC 2017): prediction and rewind built on an entity component system.

## See also

- [Game Development](./): the fixed-timestep loop that all of this depends on
- [Unreal Engine](../technology/unreal.html#networking-and-multiplayer): replication, roles and movement prediction in one engine
- [Network & I/O Optimization](../optimization/network-io-optimization.html): UDP, QUIC and TCP compared
- [Testing & QA](testing-qa.html): determinism, soak and load tests for servers
- [Distributed Systems](../distributed-systems/): the same consistency problems without the 16 ms deadline
