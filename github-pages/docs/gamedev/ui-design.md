---
layout: docs
title: "Game Dev: UI/UX & Menu Architecture"
description: "How game interfaces are built: widget models, screen stacks, HUDs, scaling and safe areas, controller focus, localization and accessibility."
permalink: /docs/gamedev/ui-design.html
---

A game's **user interface** shows simulation state (health, ammunition, objectives), accepts intent (navigate, confirm, pause) and frames the experience in menus. It differs from application UI in four ways. It is drawn inside the frame budget alongside the game. It must work with mouse, gamepad and touch, often in the same session. It must scale from a handheld to a television across the room. And its players are looking at something else.

## Immediate Mode vs Retained Mode

The first architectural question for any UI system is **who owns widget state**.

```mermaid
flowchart LR
    subgraph IM["Immediate mode"]
        direction TB
        A1["Game state"] --> A2["UI code runs every frame"]
        A2 --> A3["Each call draws a widget<br/>and returns its interaction"]
        A3 --> A4["Only small interaction state<br/>(hot / active IDs) persists"]
    end
    subgraph RM["Retained mode"]
        direction TB
        B1["Build widget tree once"] --> B2["Tree persists in memory"]
        B2 --> B3["Events and bindings<br/>mutate nodes"]
        B3 --> B4["Re-layout and repaint<br/>only dirty subtrees"]
    end
```

### Retained mode

In **retained mode** the UI is a persistent tree of widget objects. Buttons, panels, and labels are created once; the framework keeps them in memory, lays them out, and redraws only what has changed. Code interacts with the UI by mutating that tree: setting text, toggling visibility, binding a property, attaching a callback.

- **Examples:** Unity UI Toolkit and uGUI, Unreal UMG (built on Slate), Godot `Control` nodes, the browser DOM, and middleware such as Noesis GUI and Coherent Gameface.
- **Strengths:** efficient for mostly static screens; supports data binding, animation, and visual editors; persistent nodes give accessibility APIs something to describe.
- **Costs:** state exists in two places, the game model and the widget tree, and must be kept in sync; trees, layout caches, and subscriptions cost memory and structural complexity.

```csharp
// Retained mode (Unity uGUI): widgets persist; code mutates them on change.
public class HealthBar : MonoBehaviour
{
    [SerializeField] Image fill;         // authored once in the editor
    [SerializeField] TMP_Text label;

    public void OnHealthChanged(int current, int max)   // called on change, not per frame
    {
        fill.fillAmount = (float)current / max;
        label.text = $"{current}/{max}";
    }
}
```

### Immediate mode

In **immediate mode** there is no persistent widget tree. Each frame the code calls the UI into existence: `if (Button("Start")) StartGame();` both draws the button and reports whether it was clicked this frame. The library keeps only minimal state between frames, such as which widget is hovered or active, keyed by an ID derived from labels or call position.

- **Examples:** Dear ImGui, Nuklear, egui, Unity's legacy IMGUI (`OnGUI`), and most debug overlays and editor tools.
- **Strengths:** UI code lives beside the data it shows, with no synchronization layer; conditional UI is trivial; ideal for debug menus, tools, and rapidly changing data.
- **Costs:** layout is rebuilt every frame even when nothing changed; rich layout, styling, and animation are awkward; screen-reader integration is difficult because there are no stable nodes to expose.

```cpp
// Immediate mode (Dear ImGui): each call draws a widget and returns its state.
void DrawDebugPanel(GameState& gs)
{
    ImGui::Begin("Debug");
    if (ImGui::Button("Respawn player")) gs.RespawnPlayer();
    ImGui::Checkbox("God mode", &gs.cheats.godMode);
    ImGui::SliderFloat("Time scale", &gs.timeScale, 0.0f, 4.0f);
    ImGui::Text("Entities: %d", gs.EntityCount());
    ImGui::End();   // no widget objects survive this function
}
```

### Choosing between them

| Concern | Immediate mode | Retained mode |
|---------|----------------|---------------|
| State ownership | Game owns all state | Widget tree owns UI state |
| Per-frame cost | Rebuilds every frame | Updates only dirty regions |
| Best suited to | Debug tools, editors, prototypes | Shipping player-facing UI |
| Animation and transitions | Manual | Built in |
| Designer tooling | Minimal | Visual editors, style sheets |
| Accessibility | Difficult (no stable nodes) | Natural (each node maps to an accessible element) |

The usual production arrangement uses **both**: a retained-mode framework for everything the player sees, and an immediate-mode overlay (typically Dear ImGui) for developer menus, live tuning, and in-game inspectors that are compiled out of shipping builds.

### Engine frameworks

| Engine | Player-facing UI | Notes |
|--------|------------------|-------|
| **Unity 6** | **UI Toolkit** (UXML layout, USS styling, runtime data binding); uGUI (Canvas-based, still supported) | As of the Unity 6.7 manual both render in screen and world space. UI Toolkit has data binding, global styles, flexible layout, SVG and filters (the last two built in since 6.3); uGUI still has the lead in explicit navigation order, lit world-space UI and 3D objects inside the hierarchy. IMGUI is not recommended for new work. |
| **Unreal Engine 5** | **UMG** widgets (on Slate); the **CommonUI** plugin; the **UMG ViewModel** (MVVM) plugin | CommonUI supplies activatable widget stacks, layered input routing, gamepad navigation, and platform-specific button icons: effectively a production implementation of the screen stack described below. |
| **Godot 4** | `Control` node tree with containers and themes | Godot 4.5 added experimental screen-reader support through AccessKit, a `FoldableContainer` node, and recursive overrides of mouse and focus behavior. |
| **Custom engines** | Dear ImGui (tools); RmlUi, Noesis GUI, Coherent Gameface, or in-house retained frameworks | HTML/CSS-based middleware lets UI artists use web tooling. |

## Menu & Screen State Management

A game rarely shows one screen at a time. It shows the HUD, then a pause menu over it, then an options menu over that, then a "discard changes?" dialog over the options menu. Tracking this with independent flags (`isPaused`, `isOptionsOpen`) produces tangled input routing and focus bugs. The robust model is a **screen stack**.

```mermaid
stateDiagram-v2
    [*] --> MainMenu
    MainMenu --> Gameplay: Start
    Gameplay --> Pause: Menu button
    Pause --> Gameplay: Resume
    Pause --> Options: Options
    Options --> Confirm: Back with unsaved changes
    Confirm --> Options: Cancel
    Confirm --> Pause: Discard
    Options --> Pause: Back
    Pause --> MainMenu: Quit to title
    Gameplay --> Inventory: Inventory button
    Inventory --> Gameplay: Close
```

### The screen stack

Each screen can update, draw, and handle input; the stack decides layering and routing:

<figure class="fig">
<svg viewBox="0 0 690 264" role="img" aria-label="A screen stack with a confirm dialog on top of an options menu, pause menu and gameplay, showing which screens draw, update and receive input">
  <defs><marker id="ui2" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <text x="250" y="18" class="th">Screen</text>
  <text x="440" y="18" class="th" text-anchor="middle">Draws?</text>
  <text x="530" y="18" class="th" text-anchor="middle">Updates?</text>
  <text x="630" y="18" class="th" text-anchor="middle">Gets input?</text>
  <path class="hot" d="M40 64L78 30H218L180 64z"/>
  <text x="250" y="45">ConfirmDialog</text>
  <text x="250" y="62" class="t2">modal, translucent</text>
  <text x="440" y="52" class="th" text-anchor="middle">yes</text>
  <text x="530" y="52" class="th" text-anchor="middle">yes</text>
  <text x="630" y="52" class="th" text-anchor="middle">yes, first</text>
  <path class="box" d="M40 118L78 84H218L180 118z"/>
  <text x="250" y="99">OptionsMenu</text>
  <text x="250" y="116" class="t2">opaque: blocks drawing below</text>
  <text x="440" y="106" class="th" text-anchor="middle">yes</text>
  <text x="530" y="106" class="t2" text-anchor="middle">no</text>
  <text x="630" y="106" class="t2" text-anchor="middle">no</text>
  <path class="box" d="M40 172L78 138H218L180 172z"/>
  <text x="250" y="153">PauseMenu</text>
  <text x="250" y="170" class="t2">translucent</text>
  <text x="440" y="160" class="t2" text-anchor="middle">no</text>
  <text x="530" y="160" class="t2" text-anchor="middle">no</text>
  <text x="630" y="160" class="t2" text-anchor="middle">no</text>
  <path class="box" d="M40 226L78 192H218L180 226z"/>
  <text x="250" y="207">Gameplay + HUD</text>
  <text x="250" y="224" class="t2">suspended, state kept</text>
  <text x="440" y="214" class="t2" text-anchor="middle">no</text>
  <text x="530" y="214" class="t2" text-anchor="middle">no</text>
  <text x="630" y="214" class="t2" text-anchor="middle">no</text>
  <path class="edge" d="M22 228V40" marker-end="url(#ui2)"/>
  <text x="40" y="254" class="t2">Push adds at the top; Pop returns to exactly the state below.</text>
</svg>
<figcaption>What the code below computes for this stack. Drawing starts at the highest opaque screen, updating stops at the first blocker, and input stops at the first screen that consumes it.</figcaption>
</figure>

- **The top screen receives input first.** A modal dialog consumes input so screens beneath cannot react.
- **Screens declare whether lower screens keep drawing and updating.** A pause menu is translucent (the frozen game remains visible) but stops gameplay updates; a full-screen menu blocks drawing below it to save GPU time.
- **Push, Pop, and Replace** are the core operations. `Push(Options)` opens a submenu, `Pop()` returns to exactly the previous context, and `Replace(Gameplay)` swaps without growing the stack.

```cpp
struct Screen {
    virtual ~Screen() = default;
    virtual void Update(float dt) {}
    virtual void Draw() {}
    virtual bool HandleInput(const InputEvent& e) { return false; } // true = consumed
    virtual bool BlocksUpdateBelow() const { return true; }         // e.g. pause freezes gameplay
    virtual bool BlocksDrawBelow()   const { return false; }        // overlay vs full screen
    virtual void OnEnter() {}   virtual void OnExit() {}
    virtual void OnSuspend() {} virtual void OnResume() {}
};

class ScreenStack {
    std::vector<std::unique_ptr<Screen>> stack_;
public:
    void Push(std::unique_ptr<Screen> s) {
        if (!stack_.empty()) stack_.back()->OnSuspend();
        s->OnEnter();
        stack_.push_back(std::move(s));
    }
    void Pop() {
        if (stack_.empty()) return;
        stack_.back()->OnExit();
        stack_.pop_back();
        if (!stack_.empty()) stack_.back()->OnResume();
    }
    void Update(float dt) {               // top down; stop at the first blocker
        for (int i = (int)stack_.size() - 1; i >= 0; --i) {
            stack_[i]->Update(dt);
            if (stack_[i]->BlocksUpdateBelow()) break;
        }
    }
    void HandleInput(const InputEvent& e) {
        for (int i = (int)stack_.size() - 1; i >= 0; --i)
            if (stack_[i]->HandleInput(e)) break;   // consumed: stop propagation
    }
    void Draw() {                         // find lowest visible screen, paint bottom-up
        int start = 0;
        for (int i = (int)stack_.size() - 1; i >= 0; --i)
            if (stack_[i]->BlocksDrawBelow()) { start = i; break; }
        for (int i = start; i < (int)stack_.size(); ++i)
            stack_[i]->Draw();
    }
};
```

In a real implementation, `Push` and `Pop` requested during `Update` or `HandleInput` should be **deferred** until the end of the frame, since modifying the vector while iterating over it invalidates the loop.

### Lifecycle and transitions

- **`OnEnter` / `OnExit`**: load assets, subscribe to events, start music; release them on exit.
- **`OnSuspend` / `OnResume`**: fired when another screen is pushed above or popped off. Suspension differs from exit: the pause menu suspends gameplay without destroying it.
- **Transition states**: while a screen animates in or out it ignores input, preventing a double confirm from reaching a menu that is still sliding into view.
- **Focus restoration**: on resume, return focus to the element that was focused when the screen was suspended.

Many games use several stacks or **layers** (for example Game, GameMenu, Menu and Modal) so that a system notification or controller-disconnect prompt can appear above everything without disturbing the menu stack beneath. Unreal's CommonUI and Lyra sample project are organized this way.

## HUD Design

The **heads-up display** is the persistent, non-modal overlay that reports live state without interrupting play: health, ammunition, minimap, objectives, reticle, damage indicators. Its goal is information at a glance, absorbed through peripheral vision while attention stays on the action.

### Diegetic and non-diegetic UI

A framework from Fagerholt and Lorentzon's 2009 thesis *Beyond the HUD* asks two separate questions about each element: is it part of the fiction, and does it sit in the 3D world?

<figure class="fig">
<svg viewBox="0 0 690 290" role="img" aria-label="Two by two classification of game interface elements by whether they belong to the fiction and whether they sit in the 3D world: non-diegetic, meta, spatial and diegetic, with an example of each">
  <defs><marker id="ui1" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <text x="230" y="22" class="th" text-anchor="middle">Not part of the fiction</text>
  <text x="530" y="22" class="th" text-anchor="middle">Part of the fiction</text>
  <text x="16" y="92" class="th">On the</text>
  <text x="16" y="109" class="th">screen</text>
  <text x="16" y="126" class="th">plane</text>
  <text x="16" y="222" class="th">In the</text>
  <text x="16" y="239" class="th">3D</text>
  <text x="16" y="256" class="th">world</text>
  <rect class="box" x="90" y="34" width="280" height="118" rx="4"/>
  <path class="grid" d="M90 116H370"/>
  <text x="100" y="54" class="th">Non-diegetic</text>
  <text x="100" y="142" class="t2">health bar and ammo in the corners</text>
  <rect class="box" x="102" y="64" width="70" height="9"/>
  <rect class="f2" x="102" y="64" width="46" height="9"/>
  <text x="358" y="75" class="tm" text-anchor="end">24 / 90</text>
  <rect class="box" x="390" y="34" width="280" height="118" rx="4"/>
  <path class="grid" d="M390 116H670"/>
  <text x="400" y="54" class="th">Meta</text>
  <text x="400" y="142" class="t2">frost or blood on the lens</text>
  <path class="w1" stroke="none" d="M670 34V152H630Q660 100 600 60Q560 44 540 34z"/>
  <rect class="box" x="90" y="164" width="280" height="118" rx="4"/>
  <path class="grid" d="M90 246H370"/>
  <text x="100" y="184" class="th">Spatial</text>
  <text x="100" y="272" class="t2">waypoint or enemy outline</text>
  <circle class="head" cx="230" cy="216" r="7"/>
  <path class="edge" d="M218 246V234Q230 222 242 234V246"/>
  <path class="f2" d="M222 190h16l-8 11z"/>
  <text x="248" y="199" class="t2">42 m</text>
  <rect class="box" x="390" y="164" width="280" height="118" rx="4"/>
  <path class="grid" d="M390 246H670"/>
  <text x="400" y="184" class="th">Diegetic</text>
  <text x="400" y="272" class="t2">counter modelled on the weapon</text>
  <path class="box" d="M500 238l18-34h96v14h-66l-12 20z"/>
  <rect class="w3" x="560" y="192" width="34" height="14" rx="2"/>
  <text x="577" y="204" class="tm" text-anchor="middle">24</text>
</svg>
<figcaption>Two independent questions give four kinds of interface. Spatial markers sit in the world but the character cannot see them; meta effects belong to the character but are painted on the screen.</figcaption>
</figure>

*Dead Space* is the standard diegetic example, with health shown as a light along the character's spine. Diegetic and spatial elements keep attention in the world; non-diegetic ones are the clearest and fastest to read. Most games mix them. In VR, non-diegetic screen-space UI is uncomfortable and usually replaced by diegetic and spatial elements (see [VR/AR Development](../vr-ar/)).

### Information hierarchy

Every element competes for limited attention and screen space:

- **Always visible:** health, ammunition and reticle, in stable, learned positions.
- **Contextual:** interaction prompts, combo counters, pickup notifications, shown when relevant and then faded.
- **On demand:** full map, inventory, quest log, which belong on the menu stack rather than the HUD.

A good HUD is **legible when ignored**: if the player must stop and read it, it has failed. Prefer changes in position, size, color and shape, which are noticed without being looked at, over text. Offer HUD customization (element opacity, scale, and toggles); it serves both preference and accessibility.

### Binding the HUD to game state

The HUD should **observe** game state and never drive it, updating when values change rather than polling every frame. The model-view-viewmodel (MVVM) pattern, supported directly by Unity UI Toolkit runtime binding and Unreal's UMG ViewModel plugin, formalizes this:

```mermaid
flowchart LR
    M["Model<br/>(simulation: Health component)"] -- "change event" --> VM["ViewModel<br/>(formatted, UI-ready values:<br/>HealthPercent, IsLow)"]
    VM -- "bindings" --> V["View<br/>(widgets: bar, label, warning pulse)"]
    V -- "commands<br/>(button pressed)" --> VM
    VM -- "requests" --> M
```

A minimal observer version in Unity:

```csharp
// Simulation raises events and knows nothing about UI.
public class Health
{
    public event Action<int, int> Changed;       // (current, max)
    int current, max;

    public void Damage(int amount)
    {
        current = Math.Max(0, current - amount);
        Changed?.Invoke(current, max);
    }
}

// HUD subscribes; no per-frame polling of the model.
public class HealthWidget : MonoBehaviour
{
    [SerializeField] Image fill;
    Health health;

    public void Bind(Health h) { Unbind(); health = h; health.Changed += Refresh; }
    void Unbind() { if (health != null) health.Changed -= Refresh; }
    void OnDestroy() => Unbind();                // avoid dangling subscriptions

    void Refresh(int cur, int max) => fill.fillAmount = (float)cur / max;
}
```

Decoupling lets the same simulation drive different HUD layouts per platform, allows the HUD to be tested in isolation with fake models, and keeps UI code out of gameplay code paths.

## Responsive Scaling & Safe Areas

Shipping UI must look correct on 16:9 monitors, 21:9 and 32:9 ultrawides, 16:10 handhelds, notched and rounded phones, and televisions viewed at a distance. There are two separate problems: **scaling** to resolution and density, and **adapting** to aspect ratio.

### Anchors and reference resolution

**Anchor-based layout** attaches each element to a point or edge of its parent rather than absolute pixel coordinates: a health bar anchored bottom-left stays in that corner at any resolution, and stretch anchors let panels grow with their container.

Engines scale layouts from a **reference resolution** (for example 1920×1080). Two common modes:

- **Scale with screen size:** a single factor keeps each element the same fraction of the screen everywhere. Layout is preserved, but text can become too small on small or distant screens.
- **Constant physical size:** elements keep a fixed physical size (points, dp, or inches), with edges anchored. Text stays readable and touch targets stay tappable; the amount of free space varies.

For screen-size scaling, blending the width and height ratios logarithmically keeps extreme aspect ratios from starving either axis. For reference resolution $(W_r, H_r)$, screen $(W_s, H_s)$, and match weight $t \in [0, 1]$:

$$
s = \exp\left( (1 - t)\,\ln\frac{W_s}{W_r} + t\,\ln\frac{H_s}{H_r} \right) = \left(\frac{W_s}{W_r}\right)^{1-t} \left(\frac{H_s}{H_r}\right)^{t}
$$

$t = 0$ scales by width only, $t = 1$ by height only, and $t = 0.5$ takes the geometric mean. This is the computation behind Unity's Canvas Scaler "Match Width Or Height" mode (implemented with base-2 logarithms, which gives the same result). For landscape games, a match weight near 1 (height) keeps vertical layouts stable as screens get wider.

<figure class="fig">
<svg viewBox="0 0 690 290" role="img" aria-label="The same health panel and minimap laid out at three resolutions, scaled by screen width in the top row and by height in the bottom row">
  <text x="14" y="82" class="th">t = 0</text>
  <text x="14" y="98" class="t2">width</text>
  <text x="14" y="216" class="th">t = 1</text>
  <text x="14" y="232" class="t2">height</text>
  <text x="90" y="20" class="th">1920 × 1080</text>
  <rect class="box" x="90" y="34" width="150" height="84.4"/>
  <rect class="w1" x="92.3" y="104.3" width="40.6" height="11.7"/>
  <rect class="w2" x="214.2" y="36.3" width="23.4" height="23.4"/>
  <text x="90" y="135.4" class="tm">s = 1.00</text>
  <rect class="box" x="90" y="168" width="150" height="84.4"/>
  <rect class="w1" x="92.3" y="238.3" width="40.6" height="11.7"/>
  <rect class="w2" x="214.2" y="170.3" width="23.4" height="23.4"/>
  <text x="90" y="269.4" class="tm">s = 1.00</text>
  <text x="265" y="20" class="th">3440 × 1440</text>
  <rect class="box" x="265" y="34" width="210" height="87.9"/>
  <rect class="w1" x="268.3" y="102.2" width="56.9" height="16.4"/>
  <rect class="w2" x="438.9" y="37.3" width="32.8" height="32.8"/>
  <text x="265" y="138.9" class="tm">s = 1.79</text>
  <rect class="box" x="265" y="168" width="210" height="87.9"/>
  <rect class="w1" x="267.4" y="241.3" width="42.3" height="12.2"/>
  <rect class="w2" x="448.1" y="170.4" width="24.4" height="24.4"/>
  <text x="265" y="272.9" class="tm">s = 1.33</text>
  <text x="500" y="20" class="th">1280 × 800</text>
  <rect class="box" x="500" y="34" width="140" height="87.5"/>
  <rect class="w1" x="502.2" y="108.4" width="37.9" height="10.9"/>
  <rect class="w2" x="615.9" y="36.2" width="21.9" height="21.9"/>
  <text x="500" y="138.5" class="tm">s = 0.67</text>
  <rect class="box" x="500" y="168" width="140" height="87.5"/>
  <rect class="w1" x="502.4" y="240.9" width="42.1" height="12.2"/>
  <rect class="w2" x="613.3" y="170.4" width="24.3" height="24.3"/>
  <text x="500" y="272.5" class="tm">s = 0.74</text>
</svg>
<figcaption>One 1920 × 1080 layout, a 520 × 150 panel and a 300 × 300 minimap, on three screens drawn at different zoom. On the ultrawide, matching width inflates everything to 1.79 times the design size and eats the vertical space; matching height gives 1.33 and leaves the extra width free.</figcaption>
</figure>

For constant physical size, the pixel size follows the display density. Using Android's density-independent pixel (1 dp = 1/160 inch) as the unit:

$$
\text{px} = \text{dp} \times \frac{\text{dpi}}{160}
$$

Television UIs add a third factor: viewing distance. A 10-foot interface needs substantially larger minimum text than a desktop interface at the same resolution; many console guidelines specify minimum text heights at 1080p, and the [Xbox Accessibility Guidelines](https://learn.microsoft.com/en-us/gaming/accessibility/guidelines) recommend a player-adjustable text size.

### Aspect ratio

When the screen is wider or taller than the design, the game view can:

- **Expand**: show more of the world. Preferred for gameplay cameras, so ultrawide players see more rather than a stretched image (competitive games often cap horizontal field of view to limit the advantage).
- **Letterbox or pillarbox**: add bars to preserve a fixed aspect. Common for cutscenes and fixed-camera games.
- **Stretch**: distorts shapes and is almost never acceptable.

UI overlays should anchor to the **visible** edges of the screen, not the design rectangle, so a minimap stays in the true corner on an ultrawide display. Many PC games also offer a "HUD aspect" option that confines the HUD to a centered 16:9 region on ultrawide monitors, which keeps critical information closer to the center of vision.

### Safe areas

Two physical realities hide the edges of the screen:

<figure class="fig">
<svg viewBox="0 0 714 242" role="img" aria-label="A television with action-safe and title-safe rectangles, and a phone in landscape with its safe area inset from the notch and home indicator, both drawn to scale">
  <text x="20" y="20" class="th">Television, 1920 × 1080</text>
  <rect class="box" x="20" y="32" width="320" height="180" rx="3"/>
  <rect class="edge dash" x="31.2" y="38.3" width="297.6" height="167.4"/>
  <rect class="hot" x="36" y="41" width="288" height="162"/>
  <text x="180" y="112" text-anchor="middle">title-safe: 90% × 90%</text>
  <text x="180" y="130" class="t2" text-anchor="middle">1728 × 972 px</text>
  <text x="20" y="232" class="t2">Dashed: action-safe, 93% × 93% (1786 × 1004 px)</text>
  <text x="374" y="20" class="th">Phone in landscape, 844 × 390 pt</text>
  <rect class="box" x="374" y="32" width="320" height="147.9" rx="16"/>
  <rect class="hot" x="391.8" y="32" width="284.4" height="139.9"/>
  <rect class="head" x="374" y="76.9" width="11" height="58" rx="5"/>
  <rect class="head" x="484" y="173.9" width="100" height="3" rx="1.5"/>
  <text x="534" y="96" text-anchor="middle">safe area: 750 × 369 pt</text>
  <text x="534" y="114" class="t2" text-anchor="middle">insets 47 left and right, 21 bottom</text>
  <text x="374" y="204" class="t2">Solid bars: camera notch and home indicator</text>
</svg>
<figcaption>Drawn to scale. Anything the player must read or press goes in the tinted area; only backgrounds run to the physical edge. The phone figures are those of a notched iPhone with a 390 × 844 pt screen.</figcaption>
</figure>

- **Television overscan.** Televisions historically cropped several percent of the picture at each edge. The traditional broadcast convention reserves an *action-safe* area (about 93% of width and height) for important visuals and a *title-safe* area (about 90%) for text. Modern TVs often show the full image, so consoles let players calibrate the visible area in system settings and expose that calibration (or a recommended margin) to games; platform requirements check that critical UI respects it.
- **Notches, cutouts, rounded corners, and system gestures.** Phones and some handhelds report an unobstructed rectangle: `Screen.safeArea` in Unity, `safeAreaInsets` on iOS `UIView`, `WindowInsets` / `DisplayCutout` on Android. Android 15 made edge-to-edge drawing the default for apps targeting it, so games that previously relied on the system reserving space must now apply insets themselves.

The rule: **place interactive and critical elements inside the safe area; let only backgrounds bleed to the physical edge.**

```csharp
// Unity: fit a RectTransform to the device safe area, updating only on change.
[RequireComponent(typeof(RectTransform))]
public class SafeAreaFitter : MonoBehaviour
{
    RectTransform rt;
    Rect lastSafe;
    Vector2Int lastSize;

    void Awake() { rt = GetComponent<RectTransform>(); Apply(); }

    void Update()   // rotation, resolution, or window changes
    {
        if (Screen.safeArea != lastSafe || lastSize != new Vector2Int(Screen.width, Screen.height))
            Apply();
    }

    void Apply()
    {
        lastSafe = Screen.safeArea;
        lastSize = new Vector2Int(Screen.width, Screen.height);
        Vector2 min = lastSafe.position, max = lastSafe.position + lastSafe.size;
        rt.anchorMin = new Vector2(min.x / Screen.width, min.y / Screen.height);
        rt.anchorMax = new Vector2(max.x / Screen.width, max.y / Screen.height);
    }
}
```

## Input & Focus Navigation

A mouse can point anywhere; a gamepad or keyboard cannot. Console and television UI, and accessible UI on every platform, needs a **focus model**: exactly one element is focused at any time, directional input moves focus between elements, and a confirm action activates the focused element. Designing for focus first and adding pointer support second produces a UI that works on every device.

### The focus graph

Each focusable element has neighbors in each direction. A small options screen might form this graph:

```mermaid
flowchart TB
    T1["Tab: Video"] <-->|"left / right"| T2["Tab: Audio"]
    T2 <-->|"left / right"| T3["Tab: Controls"]
    T2 -->|down| S1["Master volume"]
    S1 -->|up| T2
    S1 <-->|"up / down"| S2["Music volume"]
    S2 <-->|"up / down"| S3["Subtitles: On"]
    S3 <-->|"up / down"| B["Apply"]
    B -->|"down (wrap)"| S1
```

Neighbors are defined in two ways:

- **Explicit links** give designers exact control for irregular layouts but must be maintained when layouts change. Examples: uGUI `Navigation` set to *Explicit*, Godot `focus_neighbor_*` properties, Unreal widget navigation rules.
- **Geometric auto-navigation** chooses the nearest focusable element in the pressed direction. A common heuristic scores candidates by distance along the axis of travel plus a penalty for off-axis distance. Moving right from an element at the origin to a candidate at offset $(\Delta x, \Delta y)$ with $\Delta x > 0$:

$$
\text{cost} = \Delta x + k \, |\Delta y|, \qquad k > 1
$$

The penalty weight $k$ makes a well-aligned element win over one that is closer but far off-axis.

<figure class="fig">
<svg viewBox="0 0 690 284" role="img" aria-label="A focused button and three candidates to its right, each labelled with its horizontal and vertical offset and the resulting navigation cost">
  <defs><marker id="ui3" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <rect class="hot" x="30" y="125" width="120" height="50" rx="5"/>
  <text x="90" y="155" text-anchor="middle">focused</text>
  <rect class="w2" x="240" y="38" width="100" height="44" rx="5"/>
  <text x="290" y="65" class="th" text-anchor="middle">A</text>
  <text x="350" y="60" class="t2">Δx = 200, Δy = 90</text>
  <text x="350" y="77" class="tm">cost 200 + 2·90 = 380</text>
  <rect class="w1" x="380" y="118" width="100" height="44" rx="5"/>
  <text x="430" y="145" class="th" text-anchor="middle">B</text>
  <text x="490" y="140" class="t2">Δx = 340, Δy = 10</text>
  <text x="490" y="157" class="tm">cost 340 + 2·10 = 360</text>
  <rect class="box" x="250" y="223" width="100" height="44" rx="5"/>
  <text x="300" y="250" class="th" text-anchor="middle">C</text>
  <text x="360" y="245" class="t2">Δx = 210, Δy = 95</text>
  <text x="360" y="262" class="tm">cost 210 + 2·95 = 400</text>
  <path class="edge" d="M152 146L376 141" marker-end="url(#ui3)"/>
  <path class="edge dash" d="M152 140L238 72"/>
  <path class="edge dash" d="M152 162L248 226"/>
</svg>
<figcaption>Pressing right with k = 2. A is nearest in a straight line, but B is on the same row and costs less, which matches what the player meant.</figcaption>
</figure>

Production implementations also measure between element edges rather than centers, so large and small elements are compared fairly.

```csharp
// Geometric navigation: best focusable element to the right of 'from'.
Selectable FindRight(Selectable from, IEnumerable<Selectable> candidates)
{
    const float k = 2f;                         // off-axis penalty
    Vector2 origin = Center(from);
    Selectable best = null;
    float bestCost = float.MaxValue;

    foreach (var s in candidates)
    {
        if (s == from || !s.IsInteractable()) continue;
        Vector2 d = Center(s) - origin;
        if (d.x <= 0f) continue;                // must lie to the right
        float cost = d.x + k * Mathf.Abs(d.y);
        if (cost < bestCost) { bestCost = cost; best = s; }
    }
    return best;
}
```

### Rules for mixed input

Players switch devices mid-session, so the UI should switch presentation to match the most recent input: show a pointer and hover states after mouse movement; hide the pointer and show the focus highlight after stick or D-pad input; show button glyphs for the active controller type.

- **Always have a valid focus.** When a screen opens, focus a sensible default (the primary action, or the previously selected item).
- **Make the focus highlight unmistakable**, not a tint that disappears on some backgrounds.
- **Wrap or clamp consistently.** Vertical lists commonly wrap; grids usually clamp.
- **Trap focus inside modals.** Focus must not escape a dialog to widgets behind it.
- **Follow platform confirm/cancel conventions.** Nintendo platforms place confirm on the right face button, Xbox and PC on the bottom; PlayStation has used Cross as confirm worldwide since the PS5, whereas earlier Japanese releases used Circle. Read these from the input binding layer, never hard-code them.
- **Support scrolling lists** by keeping the focused item in view and virtualizing long lists.

### Input abstraction

UI code should consume semantic **actions** (`Navigate`, `Submit`, `Cancel`, `TabLeft`, `TabRight`) rather than raw buttons. A binding layer (Unity Input System, Unreal Enhanced Input with CommonUI input actions, Godot `InputMap`) maps keyboard, gamepad, and touch onto these actions. This keeps menu code identical across platforms and makes full remapping possible.

## Localization

UI layouts must survive translation. Designing for it from the start is far cheaper than retrofitting:

- **Text expansion.** Translations from English commonly run 20–35% longer (German, French, Russian), and short labels can double. Use auto-sizing containers, allow wrapping, and test with **pseudo-localization** (for example `[!!! Ŝéţţîñĝš !!!]`) to find truncation and hard-coded strings early.
- **Scripts and fonts.** CJK scripts need large glyph sets or dynamic font atlases; Arabic and Hebrew are right-to-left and require bidirectional layout and mirrored UI; Thai and Devanagari require complex shaping. Configure font fallback chains per language.
- **No string concatenation.** Word order differs between languages; use format strings with named arguments and plural rules (ICU MessageFormat or the engine's localization system).
- **Culture-aware formatting** for numbers, dates, and currency.
- **Images with baked-in text** must be localized or avoided.

## UI Performance

UI shares the frame budget with everything else, and a complex menu or a HUD with many dynamic elements can cost several milliseconds.

- **Layout and rebuild cost.** In Unity uGUI, changing any element marks its Canvas dirty and rebuilds that Canvas's batches; split frequently changing elements (timers, health bars) onto separate canvases from static ones. UI Toolkit similarly benefits from avoiding per-frame style and layout changes.
- **Overdraw.** Full-screen translucent panels stacked on top of each other multiply fill cost, which matters most on mobile and at 4K. Screens that fully cover what is beneath should set `BlocksDrawBelow`.
- **Text.** Signed-distance-field text (TextMeshPro, UI Toolkit, Slate) stays sharp across scales; update text only when the value changes instead of reformatting strings every frame.
- **Hidden is not free.** Invisible widgets may still tick, lay out, or receive events; deactivate or remove them instead.
- **World-space UI** (nameplates, damage numbers) needs pooling and culling like any other entity.

See [GPU Optimization](../optimization/gpu-optimization.html) for draw-call and overdraw analysis.

## Accessibility

Accessibility broadens the audience and is increasingly a platform and legal requirement. In the United States, the CVAA has applied to communication features in games (text and voice chat and their UI) since January 2019. The European Accessibility Act, applicable from 28 June 2025, covers e-commerce and electronic communications services, which can bring in-game stores and chat into scope. Established references include the [Game Accessibility Guidelines](https://gameaccessibilityguidelines.com/), Microsoft's [Xbox Accessibility Guidelines](https://learn.microsoft.com/en-us/gaming/accessibility/guidelines), and the [WCAG 2.2](https://www.w3.org/TR/WCAG22/) criteria for contrast and target size.

The most effective accessibility work is architectural, built into the systems above, rather than a settings screen added at the end.

| Area | Feature | Implementation hook |
|------|---------|---------------------|
| **Vision** | Scalable text and UI | Player text-size multiplier applied by the scaling system; layouts must reflow, not clip |
| | Not relying on color alone | Pair color with shape, icon, pattern, or text; roughly 8% of men and 0.5% of women of Northern European ancestry have color-vision deficiency. Offer palettes or filters for protanopia, deuteranopia, and tritanopia. |
| | Contrast | WCAG AA: at least 4.5:1 for body text, 3:1 for large text and essential UI components; add optional background plates behind HUD text and subtitles |
| | Screen-reader and UI narration | Retained-mode nodes expose name, role, and value to platform APIs: Unity's Accessibility module (iOS and Android, plus Windows Narrator and macOS VoiceOver since Unity 6.3), Godot 4.5 AccessKit support, platform text-to-speech on consoles |
| | Reduced motion and photosensitivity | Toggles for screen shake, camera bob, motion blur, and flashing effects; test cutscenes against photosensitive-epilepsy guidance (for example the Harding test) |
| **Motor** | Full remapping | Every action, including UI Navigate, Submit, and Cancel, rebindable through the action layer |
| | Timing | Hold-to-toggle options, adjustable or removable quick-time events, no time-limited menu interactions |
| | Target size | WCAG 2.2: at least 24×24 CSS px (AA) and 44×44 (AAA); Apple recommends 44×44 pt and Material Design 48×48 dp for touch |
| **Cognition** | Consistency | Same actions in the same places on every screen; clear focus highlight; objective reminders; adjustable text speed; assist and difficulty options |
| **Hearing** | Subtitles and captions | Adjustable size and background opacity, speaker names, captions for important sounds; see [Audio Design](audio-design.html#accessibility) |
| | Visualized audio | Directional indicators for off-screen threats and sounds so no critical information is audio-only |

A practical acceptance test: navigate every screen with a controller and the pointer disabled, at maximum text size, with a color-vision filter applied, with audio muted, and with a screen reader on. A UI that works under those constraints is usually better for every player.

## See also

- [Audio Design](audio-design.html): captions, audio accessibility, and UI sound feedback
- [Testing & QA](testing-qa.html): usability playtesting and certification checks on UI requirements
- [3D Graphics & Rendering](../graphics/3d-rendering.html): how UI is composited into the frame
- [VR/AR Development](../vr-ar/): spatial UI and comfort constraints in immersive interfaces
