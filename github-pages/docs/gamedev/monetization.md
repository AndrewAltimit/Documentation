---
layout: docs
title: "Game Dev: Monetization & Business Models"
description: "Business models for games, the metrics and probability behind them, and the laws and store rules they run into. Legal and fee details as of December 2026."
permalink: /docs/gamedev/monetization.html
---

A game's business model is a design constraint as real as its frame budget. It decides what content gets built, how progression is paced, how the team is staffed after launch, and what the first five minutes and the five-hundredth hour feel like. This page covers the main models, the arithmetic used to run them, and the regulation and store rules that now shape both. Fees and legal status are as of December 2026 and change often, so check primary sources before relying on a number.

## Revenue Models

The four canonical models are rarely used alone. A premium game sells cosmetic DLC; a free-to-play game adds a subscription tier; a mobile puzzle game mixes rewarded ads with a starter pack. What matters is which model is *primary*, because that one shapes the design.

| Model | Player pays | Typical fit | Revenue shape | Main risk |
|-------|-------------|-------------|---------------|-----------|
| Premium (buy-to-play) | Once, up front | Narrative, single-player, finite content | Launch spike, long discount-driven tail | Finite window to recoup cost; no recurring income |
| Free-to-play (F2P) | Optionally, repeatedly | Multiplayer, mobile, live service | Recurring, concentrated in a few spenders | User-acquisition cost; retention-dependent |
| Subscription | Monthly or annual fee | MMOs, catalog services | Predictable recurring revenue | Churn; must justify every renewal |
| Ad-supported | Nothing (attention) | Hyper-casual and casual mobile | Per-impression, scale-dependent | Tiny value per user; ad fatigue |

The model also dictates the cost structure. A premium game must recoup development and marketing from a finite launch window. A live-service game spreads ongoing operations (servers, live-ops, a content team) against a recurring revenue stream, so it has to be funded and staffed as an ongoing service, not a project that ships and ends.

### Premium

The player pays a fixed price and owns the game. Revenue is front-loaded: most of it arrives in the launch window, followed by a long tail driven by reviews, word of mouth, and seasonal sales. Wishlists (on Steam) and pre-orders are the main leading indicators, and launch-discount and regional-pricing strategy shape the spike.

Premium suits authored, finite experiences because nothing in the design has to serve a storefront. It is commonly extended with **expansions and DLC** and later a **complete edition** bundling the base game and add-ons for late adopters. The test for paid add-ons is whether they feel like *more game* rather than *the game withheld*.

A growing hybrid is **premium plus live service**: a paid game that also runs a cosmetic shop or season content. *Helldivers 2*, for example, is a paid game whose premium-currency "Warbonds" never expire, removing the time pressure typical of battle passes.

### Free-to-Play

The game is free to download; revenue comes from the minority of players who make in-app purchases (IAP). F2P dominates mobile and much of the PC and console live-service market. Its defining feature is the **spend distribution**: most players never pay, many payers spend small amounts, and a small fraction of heavy spenders (industry slang: "whales") account for a large share of revenue.

F2P is only viable when players are worth more than they cost to acquire, and that depends mostly on retention. See [Core Metrics](#core-metrics).

### Subscription

The player pays a recurring fee for ongoing access. Three variants are common:

- **Single-game subscription.** The classic MMO model: a monthly fee funds a persistent world, servers, and a content cadence (*World of Warcraft*, *Final Fantasy XIV*).
- **Catalog subscription.** One fee grants access to a rotating library, as in Xbox Game Pass, PlayStation Plus, Apple Arcade, and Netflix Games. For developers these are usually licensing deals: the platform pays for inclusion, trading per-copy revenue for guaranteed income and reach.
- **In-game membership.** A recurring premium tier inside an F2P game (a monthly pass with daily currency, or Fortnite Crew bundling the battle pass with a monthly skin).

A subscription base behaves like a leaky bucket. If a fraction $c$ of subscribers churn each month and $n$ new subscribers join, the base evolves as

$$
S_{t+1} = (1 - c)\,S_t + n
$$

and converges to the steady state $S^\ast = n / c$. At 10,000 new subscribers a month, 10% monthly churn settles at 100,000 and 5% settles at 200,000: halving churn doubles the long-run base at the same acquisition rate, which is why subscription games put so much into content cadence: every renewal has to be earned.

### Ad-Supported

The game is free and sells the player's attention. This is the backbone of hyper-casual and much of casual mobile, where development cost is low and reach is large. Formats, from least to most intrusive:

- **Rewarded video.** The player opts in to watch an ad for an in-game reward (a revive, currency, a hint). Because it is consensual and gives value, it is the most player-friendly format.
- **Banner.** A small persistent strip; low revenue, low intrusion.
- **Interstitial.** A full-screen ad at a natural break, such as between levels. Effective but disruptive if frequency is not capped.
- **Playable and offerwall units.** Interactive ads, often used for cross-promotion.

Ad revenue is measured by eCPM (effective revenue per thousand impressions):

$$
\text{Ad revenue} = \frac{\text{Impressions}}{1000} \times \text{eCPM}
$$

At an eCPM of \$10, a player who watches three ads a day earns the developer 3 cents. eCPMs vary widely by country, platform, format, and fill rate, so ads work only at scale. Most successful mobile games now use **hybrid monetization**: rewarded ads for the large non-paying audience plus IAP for spenders, tuned so each does not cannibalize the other (an "ad removal" purchase is often a player's first IAP).

## Core Metrics

Live-service games are run from a small set of metrics. Most can be read off the player funnel:

```mermaid
flowchart LR
    UA["User acquisition<br/>(CAC per install)"] --> I[Install]
    I --> R1["Day-1 retention"]
    R1 --> R7["Day-7 retention"]
    R7 --> R30["Day-30 retention"]
    I --> C["Payer conversion"]
    C --> P["ARPPU<br/>(spend per payer)"]
    R30 --> LTV["Lifetime value (LTV)"]
    P --> LTV
    LTV -->|"must exceed"| UA
```

| Metric | Definition | Why it matters |
|--------|-----------|----------------|
| DAU / MAU | Daily / monthly active users | Audience size; DAU/MAU ratio measures "stickiness" |
| D1 / D7 / D30 retention | Share of an install cohort still playing on day 1, 7, 30 | A churned player can never spend; the master metric |
| Conversion | Share of players who ever pay | Health of the store and offer design |
| ARPDAU | Revenue per daily active user | Daily monetization intensity |
| ARPPU | Revenue per *paying* user | What a payer is worth |
| LTV | Expected total revenue per acquired player | Caps what you can spend to acquire one |
| CAC | Marketing cost to acquire one player | The other side of the viability test |
| Churn | Share of subscribers or players lost per period | Subscription and live-service decay rate |

ARPU averages over everyone; ARPPU averages over payers only and is typically many times larger:

$$
\text{ARPU} = \frac{\text{Revenue}}{\text{Active users}}, \qquad \text{ARPPU} = \frac{\text{Revenue}}{\text{Paying users}}
$$

A common back-of-envelope LTV multiplies daily revenue per user by the expected number of days a new player is active, which is the area under the cohort's retention curve $r(d)$ (the fraction still active on day $d$):

$$
\text{LTV} \approx \text{ARPDAU} \times \sum_{d=0}^{D} r(d)
$$

<figure class="fig">
<svg viewBox="0 0 690 292" role="img" aria-label="A retention curve falling from 100 percent at install to 40, 18 and 10 percent at days 1, 7 and 30, with the area under it shaded, and a second curve with better long-term retention">
  <path class="grid" d="M60 244H660"/>
  <text x="53" y="248" class="t2" text-anchor="end">0%</text>
  <path class="grid" d="M60 191.5H660"/>
  <text x="53" y="195.5" class="t2" text-anchor="end">25%</text>
  <path class="grid" d="M60 139H660"/>
  <text x="53" y="143" class="t2" text-anchor="end">50%</text>
  <path class="grid" d="M60 86.5H660"/>
  <text x="53" y="90.5" class="t2" text-anchor="end">75%</text>
  <path class="grid" d="M60 34H660"/>
  <text x="53" y="38" class="t2" text-anchor="end">100%</text>
  <path class="axis" d="M60 244v5"/>
  <text x="60" y="263" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M70 244v5"/>
  <text x="70" y="263" class="t2" text-anchor="middle">1</text>
  <path class="axis" d="M130 244v5"/>
  <text x="130" y="263" class="t2" text-anchor="middle">7</text>
  <path class="axis" d="M200 244v5"/>
  <text x="200" y="263" class="t2" text-anchor="middle">14</text>
  <path class="axis" d="M360 244v5"/>
  <text x="360" y="263" class="t2" text-anchor="middle">30</text>
  <path class="axis" d="M510 244v5"/>
  <text x="510" y="263" class="t2" text-anchor="middle">45</text>
  <path class="axis" d="M660 244v5"/>
  <text x="660" y="263" class="t2" text-anchor="middle">60</text>
  <path class="axis" d="M60 34V244H660"/>
  <text x="360" y="282" class="t2" text-anchor="middle">days since install</text>
  <text x="30" y="24" class="t2">share of the cohort still active</text>
  <path class="w1" stroke="none" d="M60 34L70 160L80 180.7L90 190.3L100 196.3L110 200.4L120 203.5L130 206L140 208L150 209.7L160 211.1L170 212.4L180 213.5L190 214.5L200 215.3L210 216.1L220 216.9L230 217.5L240 218.1L250 218.7L260 219.2L270 219.7L280 220.2L290 220.6L300 221L310 221.4L320 221.7L330 222.1L340 222.4L350 222.7L360 223L370 223.3L380 223.5L390 223.8L400 224L410 224.3L420 224.5L430 224.7L440 224.9L450 225.1L460 225.3L470 225.5L480 225.7L490 225.9L500 226L510 226.2L520 226.4L530 226.5L540 226.7L550 226.8L560 226.9L570 227.1L580 227.2L590 227.3L600 227.5L610 227.6L620 227.7L630 227.8L640 227.9L650 228.1L660 228.2L660 244H60z"/>
  <path class="s2 dash" d="M60 34L70 160L80 176.2L90 184.2L100 189.2L110 192.9L120 195.7L130 197.9L140 199.8L150 201.4L160 202.7L170 203.9L180 205L190 205.9L200 206.8L210 207.6L220 208.3L230 209L240 209.6L250 210.1L260 210.7L270 211.2L280 211.6L290 212.1L300 212.5L310 212.9L320 213.3L330 213.6L340 214L350 214.3L360 214.6L370 214.9L380 215.2L390 215.5L400 215.7L410 216L420 216.2L430 216.4L440 216.7L450 216.9L460 217.1L470 217.3L480 217.5L490 217.7L500 217.9L510 218.1L520 218.2L530 218.4L540 218.6L550 218.7L560 218.9L570 219L580 219.2L590 219.3L600 219.5L610 219.6L620 219.8L630 219.9L640 220L650 220.1L660 220.3"/>
  <path class="s1" d="M60 34L70 160L80 180.7L90 190.3L100 196.3L110 200.4L120 203.5L130 206L140 208L150 209.7L160 211.1L170 212.4L180 213.5L190 214.5L200 215.3L210 216.1L220 216.9L230 217.5L240 218.1L250 218.7L260 219.2L270 219.7L280 220.2L290 220.6L300 221L310 221.4L320 221.7L330 222.1L340 222.4L350 222.7L360 223L370 223.3L380 223.5L390 223.8L400 224L410 224.3L420 224.5L430 224.7L440 224.9L450 225.1L460 225.3L470 225.5L480 225.7L490 225.9L500 226L510 226.2L520 226.4L530 226.5L540 226.7L550 226.8L560 226.9L570 227.1L580 227.2L590 227.3L600 227.5L610 227.6L620 227.7L630 227.8L640 227.9L650 228.1L660 228.2"/>
  <circle class="f1" cx="70" cy="160" r="4.5"/>
  <text x="82" y="162" text-anchor="start">D1 40%</text>
  <circle class="f1" cx="130" cy="206" r="4.5"/>
  <text x="128" y="228" text-anchor="middle">D7 18%</text>
  <circle class="f1" cx="360" cy="223" r="4.5"/>
  <text x="358" y="205.6" text-anchor="middle">D30 10%</text>
  <text x="440" y="205.2" class="t2">same D1, D30 raised to 14%</text>
  <text x="260" y="236.7" class="t2">area = days played per install</text>
</svg>
<figcaption>An illustrative cohort: a power law through D1 = 40% and D30 = 10%. The shaded area is the average number of days an install is active, which is what LTV multiplies. Lifting only the tail (dashed) adds more area every week the game stays alive.</figcaption>
</figure>

For this cohort the sum is 10.3 days over the first 90 and 15.2 over 180. At an ARPDAU of \$0.12 that is an LTV of \$1.23 at day 90 and \$1.82 at day 180. Raising only D30, from 10% to 14%, lifts the 180-day figure to \$2.60, a gain of 42% with no change to the store.

The business grows profitably only when

$$
\text{LTV} > \text{CAC}
$$

with enough margin to cover platform fees, operations, and the cash-flow delay before a cohort pays back its acquisition cost. A ratio around 3:1 is a frequently quoted rule of thumb, and teams also track **payback period** (days until cumulative cohort revenue exceeds CAC), since money spent on acquisition today returns only over weeks or months.

## In-App Purchases and Virtual Economies

Designing IAP is designing a **virtual economy**: a closed system in which currency and items enter through sources and leave through sinks, with real money entering at controlled points.

### Categories of IAP

| Type | Description | Consumed? | Examples |
|------|-------------|-----------|----------|
| Consumable | Used up; can be re-bought | Yes | Currency, energy refills, boosts |
| Non-consumable | Permanent unlock bought once | No | Ad removal, a character, a campaign |
| Cosmetic | Changes appearance, not power | No | Skins, emotes, weapon finishes |
| Convenience | Saves time or effort | Sometimes | Extra inventory, auto-collect, XP boosts |
| Power ("pay-to-win") | Direct competitive advantage | Varies | Stat boosts, stronger gear |

The most consequential fork is **cosmetic versus power**. Cosmetic monetization lets players spend on identity and expression without unbalancing play, and it underpins most of the respected F2P competitive games (*Fortnite*, *League of Legends*, *Valorant*). Selling power earns short-term revenue but erodes the fairness competitive communities depend on. Convenience items sit in between: an XP boost is harmless in a cooperative game and corrosive if the grind it skips was made deliberately tedious to sell it.

### Dual-Currency Systems

Most economies use at least two currencies:

- **Soft currency** (coins, gold) is earned through play, is plentiful, and serves as a pacing lever for routine progression.
- **Hard or premium currency** (gems, crystals, V-Bucks) is bought with real money and granted sparingly in play.

The split lets designers tune free and paid progression separately. It also hides the real-money price of items, since players buy currency in bundles and spend currency on items, and bundle sizes that never match item prices leave a leftover balance that nudges the next purchase. Regulators now treat that opacity as a consumer-protection issue: the 2025 US FTC settlement with *Genshin Impact*'s publisher requires it to disclose exchange rates for its multi-tiered currencies, and the EU's proposed Digital Fairness Act would require the real-money value to be shown (see [Regulation](#regulation-by-jurisdiction)).

### Sources and Sinks

A virtual economy is a flow problem. Sources create currency and items; sinks remove them.

```mermaid
flowchart LR
    subgraph Sources
        Q[Quest and match rewards]
        L[Daily login and events]
        D[Enemy drops and loot]
        IAP[Real-money purchases]
    end
    W(("Player<br/>balances"))
    subgraph Sinks
        U[Upgrades and crafting]
        R[Repairs and consumables]
        S[Shop purchases]
        T[Trading fees and taxes]
    end
    Q --> W
    L --> W
    D --> W
    IAP --> W
    W --> U
    W --> R
    W --> S
    W --> T
```

If sources outpace sinks, currency inflates, prices lose meaning, and IAP loses value. If sinks outpace sources, players hit a **grind wall** that pushes them either to pay or to quit. Economies with player trading (MMOs, *EVE Online*, Steam Community Market items) add the problems of a real market: speculation, bots, and real-money trading. Live-ops teams track the total money supply, average balances by player segment, and price indices over time, and adjust drop rates, prices, and sink costs in response.

### Loot Boxes and Gacha

A **loot box** or **gacha** (after Japanese capsule-toy machines) sells a randomized outcome from a published probability table. It is the most scrutinized mechanic in the industry, because it couples variable-ratio reward psychology with collection.

Two numbers matter for a single rare item with per-pull probability $p$. The chance of getting it at least once in $N$ pulls is

$$
P(\text{at least one in } N) = 1 - (1 - p)^N
$$

and with no guarantee the expected number of pulls is $1/p$. A **pity system** guarantees the item by a fixed pull count $N$ (hard pity), which caps the worst case and lowers the expected cost to

$$
E[\text{pulls}] = \sum_{k=0}^{N-1} (1 - p)^k = \frac{1 - (1 - p)^N}{p}
$$

For example, with $p = 0.006$ and hard pity at pull 90, the average is 69.7 pulls instead of 167, and $0.994^{89} \approx 59\%$ of players arrive at the pity pull without a natural hit. The advertised rate says little about what players pay; the pity threshold says nearly everything. **Soft pity** raises the rate over the last pulls before the guarantee. If it climbs by 6 percentage points per pull from pull 74, a pattern players have inferred for *Genshin Impact* rather than one the publisher documents, the average falls to 62.3 pulls, an effective rate of 1.6%.

{% include lab.html id="gacha-pity" title="What a drop rate costs" caption="Halve the advertised rate and the average only moves from 70 to 79 pulls, because most players were already paying up to the guarantee. Move the pity threshold instead and the cost follows it. Then switch on soft pity: almost nobody reaches the hard limit any more. Values are exact, not simulated." %}

Standard player protections are published odds (required by several platforms and jurisdictions), pity guarantees, duplicate protection (converting repeats into currency or guaranteeing new items), and spend limits. Paid randomized items are also now a ratings and legal issue in many markets.

## Battle Passes

A **battle pass** is a seasonal, tiered reward track. Players earn pass XP by playing and unlock rewards tier by tier. A **free track** gives everyone sparse, basic rewards; a **premium track**, bought once per season, adds dense and usually exclusive cosmetics. Seasons commonly run 6 to 12 weeks.

| | Free track | Premium track |
|---|---|---|
| Price | Free | One-time per-season purchase |
| Reward density | Sparse | Most tiers |
| Typical rewards | Soft currency, basic cosmetics | Exclusive cosmetics, some premium currency |
| Progress | Shared: the same XP advances both tracks | Shared |

Battle passes largely replaced loot boxes in Western shooters because they correct several problems:

- **Known price, known contents.** No randomness and no gambling dynamics.
- **Rewards follow play.** Progress comes from engagement, which the game wants anyway, rather than from repeated spending.
- **Predictable revenue.** Seasons turn revenue into regular pulses and give lapsed players a reason to return.

They have their own pressure points. Expiring tiers create **fear of missing out**, and a pass tuned to require several hours a week to finish, with paid tier-skips on sale, turns the time budget into a monetization lever. A quick check: a 100-tier season at 10,000 XP per tier, earned at 20,000 XP an hour, needs 50 hours, or five hours a week for ten weeks. Better-regarded designs fit completion within a casual time budget, refund enough premium currency to buy the next season's pass, or remove expiry altogether (*Halo Infinite*'s passes and *Helldivers 2*'s Warbonds do not expire).

## Ethics and Dark Patterns

A **dark pattern** is a design choice that steers players into spending or acting against their own interest. Beyond the ethics, dark patterns are now enforcement targets. In 2022 Epic Games agreed to pay USD 520 million to settle FTC complaints, including USD 245 million in refunds over interface designs the FTC said tricked players into unwanted purchases. The guiding principle is informed consent: the player should know what they are buying, what it costs in real money, and what the odds are.

| Dark pattern | Mechanism | Healthier alternative |
|--------------|-----------|------------------------|
| Currency obfuscation | Real-money cost hidden behind layers of currency | Show real-money equivalents; sell exact amounts |
| Mismatched bundles | Currency packs never match item prices | Pack sizes that map to prices |
| Fake urgency | Fabricated scarcity or countdowns | Honest availability windows |
| Pay-to-skip frustration | Deliberately tedious grind sold with a paid bypass | Pace progression to be fun unpaid; sell extras, not relief |
| Accidental purchases | One-tap buys, confirm buttons where cancel was | Explicit confirmation; easy refunds |
| Confirmshaming, hard cancel | Guilt-trip wording; buried cancel flow | Symmetric one-step opt-out; clear renewal terms |
| Targeting minors | Gambling-like mechanics aimed at children | Age gates, parental consent, cosmetic-only |
| Escalating offers | Personalized offers that exploit compulsive spenders | Spend caps, cooldowns, self-exclusion tools |

Revenue concentration means some of the heaviest spenders are spending compulsively, and some are minors using a parent's payment method. Responsible designs include **spend limits**, **purchase confirmations**, **parental controls**, visible **spending history**, and easy **refund paths**.

A useful test for any mechanic: *does the player get more fun, or relief from pain the game created?* Selling more content, expression, or convenience that does not gate core fun aligns revenue with player value. Selling an exit from designed frustration does not, and it is increasingly what regulators look for.

### Regulation by Jurisdiction

Loot-box and virtual-currency law is fragmented and still changing. Selected positions:

| Jurisdiction | Position (December 2026) |
|--------------|----------------------|
| Belgium | Gaming Commission (2018) treats paid loot boxes as illegal gambling; several publishers removed them for Belgian players |
| Netherlands | 2022 Council of State ruling overturned a fine against EA, finding FIFA packs were not illegal gambling |
| United Kingdom | Not gambling under the 2005 Act (2022 decision); industry principles since 2023. In December 2026 the government, citing research that these did not fully protect children, agreed a four-point industry plan with progress reports 6 and 12 months after its January 2027 publication, and said it would consider legislation if they fall short |
| South Korea | Mandatory probability disclosure for paid random items, enforced from March 2024 |
| Australia | From September 2024, paid loot boxes carry a minimum M rating; simulated gambling is R18+ |
| United States | No loot-box statute, but FTC enforcement: Epic (2022, dark patterns and COPPA) and Genshin Impact's publisher (2025, USD 20 million; no loot-box sales to under-16s without parental consent; disclosed odds and currency exchange rates) |
| Brazil | Law 15.211/2025 (Digital ECA), in force since March 2026, prohibits paid loot boxes in games aimed at or likely to be used by minors |
| European Union | Digital Fairness Act *proposed* November 2026, not yet law: no loot-box sales to minors, disclosed contents and odds for adults, real-money value of virtual currency shown |
| Europe (PEGI) | For games submitted from June 2026: paid random items default to PEGI 16, time- or quantity-limited offers to at least PEGI 12, penalties for not returning to at least PEGI 12, NFT mechanics to PEGI 18 |
| China | Odds disclosure for randomized items required since 2017 |

Design to the strictest market you ship in. Retrofitting a live economy because a ruling outlawed its core mechanic is far more expensive than avoiding the mechanic up front.

## Stores and Platforms

Every model runs inside a storefront that takes a share, sets policy, and controls the payment rails. Always model unit economics on **net** revenue, after the platform fee, VAT or sales tax, refunds, and payment processing. A bundle that looks profitable at gross can lose money at net.

<figure class="fig">
<svg viewBox="0 0 630 176" role="img" aria-label="A 9.99 euro purchase reduced by 1.60 euros of VAT and a 2.52 euro store fee to 5.88 euros">
  <text x="138" y="33" class="th" text-anchor="end">Player pays</text>
  <rect class="box" x="150" y="12" width="459.5" height="30" rx="2"/>
  <text x="599.5" y="32" class="tm" text-anchor="end">€9.99</text>
  <path class="grid" d="M609.5 42v12"/>
  <text x="138" y="75" text-anchor="end">VAT, 19%</text>
  <rect class="w2" x="536.2" y="54" width="73.4" height="30" rx="2"/>
  <text x="528.2" y="74" class="tm" text-anchor="end">−€1.60</text>
  <path class="grid" d="M536.2 84v12"/>
  <text x="138" y="117" text-anchor="end">Store fee, 30%</text>
  <rect class="w4" x="420.3" y="96" width="115.9" height="30" rx="2"/>
  <text x="412.3" y="116" class="tm" text-anchor="end">−€2.52</text>
  <path class="grid" d="M420.3 126v12"/>
  <text x="138" y="159" class="th" text-anchor="end">Developer receives</text>
  <rect class="w3" x="150" y="138" width="270.3" height="30" rx="2"/>
  <text x="410.3" y="158" class="tm" text-anchor="end">€5.88</text>
</svg>
<figcaption>A €9.99 bundle sold in Germany through a store with a 30% share. VAT comes out first and the fee is taken on what is left, so the developer sees 59% of the sticker price before refunds, engine royalties and advertising.</figcaption>
</figure>

### Revenue Share

| Store | Standard share | Reduced tiers |
|-------|----------------|---------------|
| Steam | 30% | 25% after USD 10 million lifetime revenue per title, 20% after USD 50 million |
| Epic Games Store | 12% | 0% on each title's first USD 1 million of revenue per calendar year (since June 2025); Unreal Engine royalty waived on Epic Store sales |
| Apple App Store | 30% (EU 26% since October 2026; mainland China 25% since March 2026) | 15% in the Small Business Program (under USD 1 million a year; 12% in mainland China) and for subscriptions after the first year |
| Google Play, new structure (US, UK and EEA from 30 June 2026; other markets following) | 20% on new installs, 25% on existing installs, plus 5% if Google Play Billing is used | 10% on the first USD 1 million a year and on subscriptions; 5 points off the standard rate in the Games Level Up program |
| Google Play, older structure (markets not yet moved) | 30% | 15% on the first USD 1 million a year and on subscriptions |
| Consoles (PlayStation, Xbox, Nintendo) | Typically 30% | Negotiated; not publicly standardized |

### Payment Rails and Anti-Steering Rules

Mobile platforms historically required digital goods to be sold through their own billing systems and banned links to cheaper web purchases. That rule has been broken in major markets:

- **European Union.** The Digital Markets Act, whose obligations have applied to Apple and Google since March 2024, requires them to allow alternative marketplaces and payment options, under platform-specific fee schemes. Apple's revised EU terms of October 2026 charge a flat 5% on digital sales in apps distributed outside the App Store.
- **United States, iOS.** In April 2025 the court in *Epic v. Apple* held Apple in contempt of its anti-steering injunction and barred commission on purchases made through external links. In December 2025 the Ninth Circuit upheld the contempt finding but ruled that a total ban on commission went too far, leaving the district court to set a rate. The Supreme Court has agreed to review the contempt standard, not the commission rate, with argument scheduled for 11 January 2027. Do not build a business plan on a 0% link-out fee.
- **United States, Android.** Epic and Google settled and asked the court to modify the 2024 *Epic v. Google* injunction, then withdrew that request in July 2026, so the original injunction is what is being enforced. Google Play began carrying rival app stores in the US on 22 July 2026.

As a result, **web shops** (direct-to-consumer stores that sell premium currency outside the app) have become a standard part of mobile monetization. They carry their own costs: payment processing, fraud, tax handling, and a less convenient checkout. Rules differ by country, so track them per jurisdiction. Store policies on odds disclosure and on subscriptions (free-trial handling, renewal disclosure, easy cancellation) are strictly enforced and a common reason for submission rejection.

### Age Ratings and Children's Privacy

Monetization affects age ratings directly. ESRB labels games with "In-Game Purchases" and, where applicable, "(Includes Random Items)"; PEGI and Australia's classification scheme now raise the minimum age for some mechanics (see the [regulation table](#regulation-by-jurisdiction)). Children's-privacy law such as COPPA in the US and the UK's Age Appropriate Design Code restricts data collection and behavioral advertising for young players, which limits ad-supported models in children's games.

### Store-Page Conversion

The store page is the top of the funnel. Store optimization (title, keywords, capsule art, screenshots, trailer, and the first few seconds of each) drives install and wishlist conversion, which lowers effective CAC and feeds the LTV-versus-CAC test.

## See also

- [Testing & QA](testing-qa.html): telemetry pipelines and playtest metrics that feed monetization analytics
- [Multiplayer Networking](multiplayer-networking.html): the server architecture live-service games run on
- [UI/UX & Menus](ui-design.html): the interface side of honest purchase flows
