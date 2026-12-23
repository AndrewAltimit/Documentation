---
layout: docs
title: "Game Dev: Audio Design & Implementation"
description: "How game audio works at runtime: voices and buses, middleware, 3D sound, adaptive music, mixing, filters and budgets."
permalink: /docs/gamedev/audio-design.html
---

**Interactive audio** is sound that is generated, positioned, and mixed at runtime in response to gameplay, rather than played back as a fixed track. A footstep has to pick a surface, a gunshot has to sound different through a wall, and the music has to change when combat starts without an audible seam. This page covers the runtime model that makes those things possible, the arithmetic behind it, and the budgets it has to fit.

## Fundamentals

### The runtime signal chain

Every engine and middleware package follows the same basic path from asset to speaker:

```mermaid
flowchart LR
    A["Asset<br/>PCM or compressed"] -->|"decode / stream"| V["Voice<br/>pitch, volume,<br/>playhead, envelope"]
    V --> S["Spatialization<br/>pan, attenuation,<br/>occlusion, HRTF"]
    S --> B["Bus graph<br/>grouping, DSP,<br/>ducking"]
    B --> M["Master bus<br/>limiter, output format"]
    M --> O["Device<br/>stereo / 5.1 / 7.1.4 /<br/>binaural"]
```

| Term | Meaning |
|------|---------|
| **Sound / asset** | Source audio data: a `.wav` during authoring, shipped as PCM, ADPCM, Vorbis, Opus, or a platform codec. |
| **Voice** | One *playing instance* of a sound, with its own pitch, volume, playhead, and envelope. Voices are the scarce runtime resource (see [voice management](#voice-management-and-limiting)). |
| **Emitter / game object** | The world entity a voice is attached to, which supplies position, orientation, and velocity. |
| **Listener** | The ear position, usually the camera or the player's head. Split-screen games have more than one. |
| **Bus** | A mixing node (also called a submix or group). Voices route into buses, which apply shared volume and effects and feed other buses, ending at the master. |

The audio engine runs on its own thread. Game code only sends commands such as "play", "set parameter", or "move emitter", and the audio thread renders fixed-size buffers ahead of the hardware. Buffer size sets the latency floor: a buffer of $N$ samples at sample rate $f_s$ adds $N / f_s$ seconds, so 512 samples at 48 kHz is about 10.7 ms. Double or triple buffering adds to that. Smaller buffers respond faster but raise the risk of dropouts when the audio thread misses a deadline.

### Sample rate and bit depth

By the Nyquist–Shannon theorem, a signal with bandwidth $f_{max}$ can be sampled without aliasing only if

$$
f_s \ge 2 f_{max}
$$

Human hearing tops out near 20 kHz. **48 kHz** is the game and video standard because it leaves room above 20 kHz for the anti-aliasing filter's transition band. 44.1 kHz is the legacy CD rate. Bit depth sets the quantization noise floor. For ideal $n$-bit linear PCM, the signal-to-quantization-noise ratio for a full-scale sine is

$$
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.02\, n + 1.76
$$

That gives about 98 dB for 16-bit, which is enough for shipped assets. Authoring uses 24-bit, and mix engines work internally in 32-bit float so that summing many voices cannot clip until the final limiter.

### Decibels and loudness

Level is expressed as a logarithmic amplitude ratio:

$$
G_{\mathrm{dB}} = 20 \log_{10}\!\left(\frac{A}{A_{\mathrm{ref}}}\right)
$$

A +6 dB change doubles amplitude. A change of about +10 dB is heard as roughly twice as loud. Peak level says little about perceived loudness, so games measure **integrated loudness** in LUFS (ITU-R BS.1770 K-weighting, as in EBU R128). Integrated loudness is averaged over a representative play session. The reference most studios start from is Sony's ASWG-R001 (2013): **−24 LUFS ± 2 for home consoles** and **−18 LUFS ± 2 for portable devices**, measured over at least 30 minutes of play, with true peak no higher than −1 dBTP. The Game Audio Network Guild's 2015 guidance agrees on −24 for consoles but suggests −16 for mobile. Dialogue is usually the anchor for the mix, and everything else is balanced against it.

## Middleware and Engine Audio

Most studios license **audio middleware** instead of writing a mixer. Middleware is a standalone authoring application plus a runtime library that the engine drives through an API. The two dominant packages are **Audiokinetic Wwise** (Audiokinetic has been owned by Sony Interactive Entertainment since 2019, but Wwise remains multi-platform) and **FMOD Studio** (Firelight Technologies). Both have a free tier for small projects. As of December 2026 Wwise's Indie tier covers production budgets up to \$250,000; FMOD's depends on both budget and annual revenue. Check current terms before committing.

### Why use middleware

- **Designers own the behavior.** Randomization, layering, attenuation curves, mixing, and music logic are authored in a tool and hot-reloaded into a running game, with no recompile.
- **Events are separated from assets.** Code posts `Play_Footstep` and sets a `Surface` parameter. The designer decides that this picks one of nine grass samples at random, varies pitch by ±3%, and routes to the Foley bus. The code stays the same when the sound design changes.
- **Live profiling.** The authoring tool connects to a running build, including a console devkit, and shows active and virtual voices, bus meters, CPU per plugin, and memory per bank.
- **Per-platform builds.** A single project produces banks with platform-specific codecs, sample rates, and spatializers.

### The event and parameter model

```mermaid
flowchart LR
    subgraph Game["Gameplay code"]
        E1["PostEvent Play_Engine"]
        E2["SetRTPC RPM = 4200"]
        E3["SetState Music = Combat"]
        E4["SetSwitch Surface = Metal"]
    end
    subgraph MW["Middleware runtime"]
        EV["Event starts a<br/>blend container"]
        P["Parameter drives pitch<br/>and loop crossfade"]
        ST["State changes the music<br/>segment and mix snapshot"]
        SW["Switch selects the<br/>metal footstep container"]
    end
    E1 --> EV
    E2 --> P
    E3 --> ST
    E4 --> SW
```

| Concept | Wwise | FMOD Studio | Role |
|---------|-------|-------------|------|
| Triggerable behavior | Event | Event | What code posts to start, stop, or modify sound |
| Continuous game value | RTPC (Game Parameter) | Parameter (local or global) | Maps a number such as RPM, health, or speed onto volume, pitch, filters, or layer blends |
| Global discrete mode | State | Global labeled parameter | Game phase (explore or combat), which drives music and mix |
| Per-object discrete choice | Switch | Local labeled parameter | Per-emitter variation, such as footstep surface |
| Mix node | Audio Bus, Auxiliary Bus | Group Bus, Return Bus | Routing, effects, and sends |
| Mix preset | States on buses, Mixer plug-ins | Snapshot | Context-driven mix changes |
| Shipped data | SoundBank | Bank | What ships and loads at runtime |
| Variation logic | Random, Sequence, Switch, Blend containers | Multi, Scatterer, and nested-event instruments | Authored playback behavior |

### Integration sketch

The engine side posts events, feeds parameters, and pushes transforms every frame. In Wwise:

```cpp
// Register once per emitter; the ID is any stable 64-bit value.
AK::SoundEngine::RegisterGameObj(carId, "Car");

// One-shot at an emitter
AK::SoundEngine::PostEvent("Play_Explosion", explosionId);

// Continuous parameter, updated each frame
AK::SoundEngine::SetRTPCValue("RPM", car.rpm, carId);

// Discrete per-object choice from a ground raycast
AK::SoundEngine::SetSwitch("Surface", "Metal", playerId);

// Global music/mix state
AK::SoundEngine::SetState("Music", "Combat");

// Each frame: move emitters and the listener, then render
AkSoundPosition pos;
pos.SetPosition(carPos.x, carPos.y, carPos.z);
pos.SetOrientation(carFwd.x, carFwd.y, carFwd.z, carUp.x, carUp.y, carUp.z);
AK::SoundEngine::SetPosition(carId, pos);
AK::SoundEngine::RenderAudio();   // submit this frame's commands to the audio thread
```

In FMOD Studio the equivalent is to create an `FMOD::Studio::EventInstance`, then call `setParameterByName`, `set3DAttributes` on each instance, and `setListenerAttributes` on the system, and call `Studio::System::update()` once per frame. Neither API blocks the game thread. The rule is the same in both: update listener and emitter transforms every frame, then flush once per frame. FMOD's 3D attributes also carry a velocity, which its built-in Doppler needs. Wwise positions have no velocity: there, compute the shift in the game and drive pitch with a game parameter.

### Engine-native audio

Built-in engine audio is a reasonable choice for many projects, especially small teams that don't need middleware's authoring workflow:

| Engine | Native audio stack | Notes |
|--------|--------------------|-------|
| **Unreal Engine 5** | MetaSounds (node-based procedural sound graphs, with sample-accurate triggering), Sound Classes and Submixes, Attenuation assets, Audio Modulation (control buses and parameter patches), Quartz (sample-accurate musical clock) | MetaSounds replaces Sound Cues for new work. See [Unreal Engine: Audio](../technology/unreal.html#audio-metasounds). |
| **Unity 6** | AudioSource/AudioListener, AudioMixer with snapshots, exposed parameters, and ducking via Send/Duck Volume effects | Wwise and FMOD both ship Unity integrations and are common for music-heavy games. |
| **Godot 4** | `AudioStreamPlayer`/`2D`/`3D`, bus layout with built-in effects, `AudioStreamInteractive`/`Synchronized`/`Playlist` for adaptive music | Interactive music streams were added in Godot 4.3. |

The concepts on the rest of this page apply to all of these. Only the names change.

## Spatial and 3D Audio

3D audio positions a sound in the world and reproduces the cues the brain uses to localize it: level and time differences between the ears, spectral shaping by the head and outer ear, distance cues, and the acoustics of the space between the source and the listener.

### Distance attenuation

In a free field, intensity falls with the inverse square of distance, which is a **6 dB drop per doubling of distance**:

$$
L(r) = L_{\mathrm{ref}} - 20 \log_{10}\!\left(\frac{r}{r_{\mathrm{ref}}}\right)
$$

Games seldom use pure inverse-square falloff because it makes sounds too quiet too quickly for gameplay. Designers author an **attenuation curve** instead: full level out to $r_{min}$, a shaped falloff, and silence (or a floor) beyond $r_{max}$. One common shape is

$$
g(r) =
\begin{cases}
1 & r \le r_{min} \\[4pt]
\left(\dfrac{r_{max} - r}{r_{max} - r_{min}}\right)^{p} & r_{min} < r < r_{max} \\[4pt]
0 & r \ge r_{max}
\end{cases}
$$

where the exponent $p$ controls how quickly the level falls.

<figure class="fig">
<svg viewBox="0 0 724 292" role="img" aria-label="Left: gain against distance for an inverse law and two authored attenuation curves reaching zero at 40 metres. Right: total power against pan position for linear and constant-power panning">
  <path class="grid" d="M60 244H330"/>
  <text x="53" y="248" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M60 191.5H330"/>
  <text x="53" y="195.5" class="t2" text-anchor="end">0.25</text>
  <path class="grid" d="M60 139H330"/>
  <text x="53" y="143" class="t2" text-anchor="end">0.5</text>
  <path class="grid" d="M60 86.5H330"/>
  <text x="53" y="90.5" class="t2" text-anchor="end">0.75</text>
  <path class="grid" d="M60 34H330"/>
  <text x="53" y="38" class="t2" text-anchor="end">1</text>
  <path class="axis" d="M60 244v5"/>
  <text x="60" y="263" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M114 244v5"/>
  <text x="114" y="263" class="t2" text-anchor="middle">10</text>
  <path class="axis" d="M168 244v5"/>
  <text x="168" y="263" class="t2" text-anchor="middle">20</text>
  <path class="axis" d="M222 244v5"/>
  <text x="222" y="263" class="t2" text-anchor="middle">30</text>
  <path class="axis" d="M276 244v5"/>
  <text x="276" y="263" class="t2" text-anchor="middle">40</text>
  <path class="axis" d="M330 244v5"/>
  <text x="330" y="263" class="t2" text-anchor="middle">50</text>
  <path class="axis" d="M60 34V244H330"/>
  <text x="195" y="282" class="t2" text-anchor="middle">distance (m)</text>
  <text x="30" y="24" class="t2">gain</text>
  <path class="s1" d="M60 34L61.4 34L62.7 34L64 34L65.4 34L66.8 34L68.1 34L69.5 34L70.8 34L72.2 57.3L73.5 76L74.8 91.3L76.2 104L77.5 114.8L78.9 124L80.2 132L81.6 139L83 145.2L84.3 150.7L85.7 155.6L87 160L88.3 164L89.7 167.6L91 171L92.4 174L93.8 176.8L95.1 179.4L96.5 181.8L97.8 184L99.2 186.1L100.5 188L101.8 189.8L103.2 191.5L104.6 193.1L105.9 194.6L107.2 196L108.6 197.3L110 198.6L111.3 199.8L112.7 200.9L114 202L115.3 203L116.7 204L118 204.9L119.4 205.8L120.8 206.7L122.1 207.5L123.4 208.3L124.8 209L126.2 209.7L127.5 210.4L128.8 211.1L130.2 211.7L131.6 212.3L132.9 212.9L134.2 213.5L135.6 214L136.9 214.5L138.3 215L139.6 215.5L141 216L142.3 216.5L143.7 216.9L145.1 217.3L146.4 217.8L147.8 218.2L149.1 218.5L150.4 218.9L151.8 219.3L153.1 219.7L154.5 220L155.8 220.3L157.2 220.7L158.6 221L159.9 221.3L161.2 221.6L162.6 221.9L163.9 222.2L165.3 222.5L166.7 222.7L168 223L169.4 223.3L170.7 223.5L172.1 223.8L173.4 224L174.8 224.2L176.1 224.5L177.4 224.7L178.8 224.9L180.2 225.1L181.5 225.3L182.9 225.5L184.2 225.7L185.6 225.9L186.9 226.1L188.2 226.3L189.6 226.5L190.9 226.7L192.3 226.9L193.7 227L195 227.2L196.3 227.4L197.7 227.5L199.1 227.7L200.4 227.8L201.8 228L203.1 228.2L204.5 228.3L205.8 228.4L207.2 228.6L208.5 228.7L209.9 228.9L211.2 229L212.5 229.1L213.9 229.3L215.2 229.4L216.6 229.5L217.9 229.6L219.3 229.8L220.7 229.9L222 230L223.3 230.1L224.7 230.2L226.1 230.3L227.4 230.5L228.8 230.6L230.1 230.7L231.4 230.8L232.8 230.9L234.2 231L235.5 231.1L236.8 231.2L238.2 231.3L239.6 231.4L240.9 231.5L242.2 231.6L243.6 231.6L245 231.7L246.3 231.8L247.6 231.9L249 232L250.3 232.1L251.7 232.2L253 232.3L254.4 232.3L255.8 232.4L257.1 232.5L258.4 232.6L259.8 232.6L261.1 232.7L262.5 232.8L263.9 232.9L265.2 232.9L266.6 233L267.9 233.1L269.2 233.2L270.6 233.2L272 233.3L273.3 233.4L274.6 233.4L276 233.5L277.4 233.6L278.7 233.6L280 233.7L281.4 233.8L282.8 233.8L284.1 233.9L285.4 233.9L286.8 234L288.1 234.1L289.5 234.1L290.9 234.2L292.2 234.2L293.6 234.3L294.9 234.3L296.2 234.4L297.6 234.5L298.9 234.5L300.3 234.6L301.6 234.6L303 234.7L304.4 234.7L305.7 234.8L307.1 234.8L308.4 234.9L309.8 234.9L311.1 235L312.5 235L313.8 235.1L315.1 235.1L316.5 235.2L317.8 235.2L319.2 235.2L320.6 235.3L321.9 235.3L323.2 235.4L324.6 235.4L325.9 235.5L327.3 235.5L328.6 235.6L330 235.6"/>
  <path class="s2" d="M60 34L62.2 34L64.5 34L66.8 34L69 34L71.2 34.5L73.5 36.8L75.8 39.1L78 41.4L80.2 43.7L82.5 46L84.8 48.3L87 50.6L89.2 52.9L91.5 55.2L93.8 57.5L96 59.8L98.2 62.1L100.5 64.4L102.8 66.7L105 69L107.2 71.3L109.5 73.6L111.8 75.9L114 78.2L116.2 80.5L118.5 82.8L120.8 85.1L123 87.4L125.2 89.7L127.5 92L129.8 94.3L132 96.6L134.2 98.9L136.5 101.2L138.8 103.5L141 105.8L143.2 108.1L145.5 110.4L147.8 112.8L150 115.1L152.2 117.4L154.5 119.7L156.8 122L159 124.3L161.2 126.6L163.5 128.9L165.8 131.2L168 133.5L170.2 135.8L172.5 138.1L174.8 140.4L177 142.7L179.2 145L181.5 147.3L183.8 149.6L186 151.9L188.2 154.2L190.5 156.5L192.8 158.8L195 161.1L197.2 163.4L199.5 165.7L201.8 168L204 170.3L206.2 172.6L208.5 174.9L210.8 177.2L213 179.5L215.2 181.8L217.5 184.1L219.8 186.4L222 188.7L224.3 191L226.5 193.3L228.8 195.6L231 197.9L233.2 200.2L235.5 202.6L237.8 204.9L240 207.2L242.2 209.5L244.5 211.8L246.8 214.1L249 216.4L251.2 218.7L253.5 221L255.8 223.3L258 225.6L260.2 227.9L262.5 230.2L264.8 232.5L267 234.8L269.2 237.1L271.5 239.4L273.8 241.7L276 244L278.2 244L280.5 244L282.8 244L285 244L287.2 244L289.5 244L291.8 244L294 244L296.2 244L298.5 244L300.8 244L303 244L305.2 244L307.5 244L309.8 244L312 244L314.2 244L316.5 244L318.8 244L321 244L323.2 244L325.5 244L327.8 244L330 244"/>
  <path class="s3" d="M60 34L61.8 34L63.6 34L65.4 34L67.2 34L69 34L70.8 34L72.6 38.6L74.4 43.1L76.2 47.5L78 51.9L79.8 56.3L81.6 60.6L83.4 64.8L85.2 68.9L87 73L88.8 77.1L90.6 81.1L92.4 85L94.2 88.8L96 92.7L97.8 96.4L99.6 100.1L101.4 103.8L103.2 107.3L105 110.9L106.8 114.3L108.6 117.8L110.4 121.1L112.2 124.4L114 127.7L115.8 130.9L117.6 134.1L119.4 137.2L121.2 140.2L123 143.2L124.8 146.1L126.6 149L128.4 151.9L130.2 154.6L132 157.4L133.8 160L135.6 162.7L137.4 165.3L139.2 167.8L141 170.3L142.8 172.7L144.6 175.1L146.4 177.4L148.2 179.7L150 182L151.8 184.1L153.6 186.3L155.4 188.4L157.2 190.4L159 192.4L160.8 194.4L162.6 196.3L164.4 198.2L166.2 200L168 201.8L169.8 203.5L171.6 205.2L173.4 206.9L175.2 208.5L177 210L178.8 211.6L180.6 213.1L182.4 214.5L184.2 215.9L186 217.2L187.8 218.6L189.6 219.8L191.4 221.1L193.2 222.3L195 223.4L196.8 224.6L198.6 225.7L200.4 226.7L202.2 227.7L204 228.7L205.8 229.6L207.6 230.5L209.4 231.4L211.2 232.2L213 233L214.8 233.8L216.6 234.5L218.4 235.2L220.2 235.9L222 236.5L223.8 237.1L225.6 237.7L227.4 238.3L229.2 238.8L231 239.3L232.8 239.7L234.6 240.2L236.4 240.6L238.2 240.9L240 241.3L241.8 241.6L243.6 241.9L245.4 242.2L247.2 242.5L249 242.7L250.8 242.9L252.6 243.1L254.4 243.2L256.2 243.4L258 243.5L259.8 243.6L261.6 243.7L263.4 243.8L265.2 243.9L267 243.9L268.8 244L270.6 244L272.4 244L274.2 244L276 244L277.8 244L279.6 244L281.4 244L283.2 244L285 244L286.8 244L288.6 244L290.4 244L292.2 244L294 244L295.8 244L297.6 244L299.4 244L301.2 244L303 244L304.8 244L306.6 244L308.4 244L310.2 244L312 244L313.8 244L315.6 244L317.4 244L319.2 244L321 244L322.8 244L324.6 244L326.4 244L328.2 244L330 244"/>
  <text x="184.2" y="128.5">p = 1 (linear)</text>
  <text x="143.7" y="168.4">p = 2.5</text>
  <text x="281.4" y="226.2">2 m / r</text>
  <path class="grid" d="M420 244H700"/>
  <text x="413" y="248" class="t2" text-anchor="end">−9</text>
  <path class="grid" d="M420 191.5H700"/>
  <text x="413" y="195.5" class="t2" text-anchor="end">−6</text>
  <path class="grid" d="M420 139H700"/>
  <text x="413" y="143" class="t2" text-anchor="end">−3</text>
  <path class="grid" d="M420 86.5H700"/>
  <text x="413" y="90.5" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M420 34H700"/>
  <text x="413" y="38" class="t2" text-anchor="end">3</text>
  <path class="axis" d="M420 244v5"/>
  <text x="420" y="263" class="t2" text-anchor="middle">-1</text>
  <path class="axis" d="M490 244v5"/>
  <text x="490" y="263" class="t2" text-anchor="middle">-0.5</text>
  <path class="axis" d="M560 244v5"/>
  <text x="560" y="263" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M630 244v5"/>
  <text x="630" y="263" class="t2" text-anchor="middle">0.5</text>
  <path class="axis" d="M700 244v5"/>
  <text x="700" y="263" class="t2" text-anchor="middle">1</text>
  <path class="axis" d="M420 34V244H700"/>
  <text x="560" y="282" class="t2" text-anchor="middle">pan position, left to right</text>
  <text x="390" y="24" class="t2">total power (dB)</text>
  <path class="s2" d="M420 86.5L422.3 87.8L424.7 89L427 90.3L429.3 91.6L431.7 92.8L434 94.1L436.3 95.3L438.7 96.6L441 97.9L443.3 99.1L445.7 100.3L448 101.6L450.3 102.8L452.7 104L455 105.3L457.3 106.5L459.7 107.7L462 108.9L464.3 110.1L466.7 111.2L469 112.4L471.3 113.5L473.7 114.7L476 115.8L478.3 116.9L480.7 118L483 119.1L485.3 120.2L487.7 121.2L490 122.2L492.3 123.2L494.7 124.2L497 125.2L499.3 126.1L501.7 127L504 127.9L506.3 128.8L508.7 129.6L511 130.4L513.3 131.2L515.7 131.9L518 132.6L520.3 133.3L522.7 134L525 134.6L527.3 135.2L529.7 135.7L532 136.2L534.3 136.7L536.7 137.1L539 137.5L541.3 137.8L543.7 138.2L546 138.4L548.3 138.7L550.7 138.8L553 139L555.3 139.1L557.7 139.2L560 139.2L562.3 139.2L564.7 139.1L567 139L569.3 138.8L571.7 138.7L574 138.4L576.3 138.2L578.7 137.8L581 137.5L583.3 137.1L585.7 136.7L588 136.2L590.3 135.7L592.7 135.2L595 134.6L597.3 134L599.7 133.3L602 132.6L604.3 131.9L606.7 131.2L609 130.4L611.3 129.6L613.7 128.8L616 127.9L618.3 127L620.7 126.1L623 125.2L625.3 124.2L627.7 123.2L630 122.2L632.3 121.2L634.7 120.2L637 119.1L639.3 118L641.7 116.9L644 115.8L646.3 114.7L648.7 113.5L651 112.4L653.3 111.2L655.7 110.1L658 108.9L660.3 107.7L662.7 106.5L665 105.3L667.3 104L669.7 102.8L672 101.6L674.3 100.3L676.7 99.1L679 97.9L681.3 96.6L683.7 95.3L686 94.1L688.3 92.8L690.7 91.6L693 90.3L695.3 89L697.7 87.8L700 86.5"/>
  <path class="s1" d="M420 86.5L700 86.5"/>
  <text x="560" y="77.5" text-anchor="middle">constant-power pan</text>
  <text x="560" y="159" text-anchor="middle">linear pan: −3 dB at centre</text>
</svg>
<figcaption>Left, the physical inverse law against two authored curves with r<sub>min</sub> = 2 m and r<sub>max</sub> = 40 m: the authored ones stay audible in the middle distance and then reach true silence, so the voice can be dropped. Right, why linear panning sounds like a hole in the middle.</figcaption>
</figure>

Distance also drives other curves: a low-pass filter for air absorption, the wet/dry ratio (distant sources sound more reverberant), and the **spread** (a nearby waterfall surrounds the listener, while a distant one is a point). $r_{max}$ matters for performance too. A voice beyond it should be virtualized or never started (see [budgets](#performance-budgets)).

### Panning

Positioning a source across speakers distributes its energy among them. Linear panning ($L = 1-x$, $R = x$) sounds about 3 dB quieter at the center because acoustic power, not amplitude, is what adds up. **Constant-power panning** keeps $L^2 + R^2 = 1$:

$$
L = \cos\!\left(\frac{\pi}{4}(1+\theta)\right), \qquad
R = \sin\!\left(\frac{\pi}{4}(1+\theta)\right), \qquad \theta \in [-1, 1]
$$

Multichannel layouts generalize this to **vector-base amplitude panning (VBAP)** between the nearest speaker pair or triplet. Many engines instead encode sources into **Ambisonics**, a speaker-independent spherical-harmonic sound field, and decode that to whatever the output is: speakers, binaural, or a head-tracked VR mix.

### HRTF and binaural rendering

On headphones, convincing elevation and front/back localization comes from the **head-related transfer function (HRTF)**, which is the direction-dependent filtering applied by the head, torso, and pinnae. The renderer convolves the dry source with the left and right head-related impulse responses (HRIRs) for the source direction $(\theta, \phi)$:

$$
y_{L}(t) = (x * h_{L,\theta,\phi})(t), \qquad
y_{R}(t) = (x * h_{R,\theta,\phi})(t)
$$

An HRTF combines two interaural cues. The **interaural time difference (ITD)**, up to about 0.7 ms, dominates below about 1.5 kHz. The **interaural level difference (ILD)**, caused by head shadowing, dominates at higher frequencies. The pinna adds spectral notches that encode elevation. Generic HRTFs work for most listeners. Personalized ones reduce front/back confusion further. Platform object renderers (Windows Sonic, Dolby Atmos for Headphones, PlayStation 5 Tempest 3D AudioTech, Apple spatial audio) and plugins (Steam Audio, Meta XR Audio SDK, and the built-in Wwise and FMOD spatializers) provide HRTF rendering. Head-tracked binaural audio is required in VR; see [VR/AR Development](../vr-ar/).

### Occlusion, obstruction, and propagation

The geometry between a source and the listener changes what reaches the ear:

| Effect | Geometry | Treatment |
|--------|----------|-----------|
| **Occlusion** | Source is fully enclosed, such as behind a closed door or wall | Low-pass and attenuate both the direct and reverberant signals |
| **Obstruction** | Direct path is blocked, but the room path is open, such as around a pillar | Filter the dry signal and leave the reverb send unchanged |
| **Exclusion** | Direct path is open but the rooms are acoustically separate, such as through an open doorway | Leave the dry signal and reduce the send into the listener's room reverb |
| **Diffraction / portals** | Sound bends around edges and passes through openings | Re-position the virtual source at the portal or edge, and attenuate by the bend angle |

The simplest approach casts a few rays from listener to emitter, spread across frames, and maps the fraction blocked onto a cutoff frequency and gain. Modern games increasingly use geometry-aware **propagation** systems:

- **Room and portal graphs.** Designers mark rooms and portals (doors, windows). Sound travels along the shortest path through open portals and is diffracted at edges. Wwise Spatial Audio (Rooms and Portals, geometric diffraction and reflection) and Unreal's Audio Gameplay Volumes work this way.
- **Ray- or path-traced propagation at runtime.** Steam Audio (open source under Apache 2.0 since 2024) traces reflections and pathing against scene geometry and can produce per-source reverb.
- **Baked wave simulation.** Solve the wave equation offline on a grid and look up the results at runtime. This gives accurate diffraction at very low runtime cost, but only for static geometry. Microsoft's Project Acoustics is the best-known example; its last public release was in November 2022 and its repository is archived, so treat it as a reference, not a dependency.

**Reverb** gives a sense of the space. **Convolution reverb** convolves the signal with a measured or simulated impulse response and sounds realistic but costs more. **Algorithmic reverb** uses feedback delay networks (FDNs), which are cheap and tunable. Games typically place one reverb per acoustic zone on an auxiliary bus and send voices to it based on the rooms they occupy.

## Adaptive and Interactive Music

Adaptive music responds to game state without audible seams. Two techniques dominate, and most scores use both.

### Horizontal re-sequencing

The score is cut into segments, and a state machine moves between them. Transitions are **quantized** to musical boundaries (the next beat, the next bar, or a custom cue) so that a change requested mid-phrase still lands on the music's grid:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Explore
    Explore --> Tension: enemy aware (next bar)
    Tension --> Explore: lost aggro (fade 4 bars)
    Tension --> Combat: engaged (next beat + stinger)
    Explore --> Combat: ambushed (immediate, stinger)
    Combat --> Victory: last enemy killed (transition segment)
    Combat --> Explore: fled (next bar, fade out)
    Victory --> Explore: segment ends
```

**Transition segments** are short bridging clips placed between sections whose key or tempo would otherwise clash. **Entry and exit cues** mark the points within a segment where a transition may start or end.

### Vertical layering

A looping passage is built from synchronized **stems** (for example percussion, bass, strings, and lead). The stems are faded in and out in real time according to an intensity value $I(t)$ derived from gameplay (enemy count, proximity, or health). Each layer $i$ has its own fade window $[I_i^{\mathrm{on}}, I_i^{\mathrm{full}}]$:

$$
g_{i}(t) = \mathrm{clamp}\!\left(\frac{I(t) - I_{i}^{\mathrm{on}}}{I_{i}^{\mathrm{full}} - I_{i}^{\mathrm{on}}},\, 0,\, 1\right)
$$

<figure class="fig">
<svg viewBox="0 0 680 274" role="img" aria-label="Five synchronised music stems, each fading in over its own window of combat intensity from 0 to 1">
  <text x="138" y="51" text-anchor="end">Pads</text>
  <path class="grid" d="M150 60H590"/>
  <path class="w1" d="M150 60L172 30H590V60z"/>
  <text x="138" y="91" text-anchor="end">Bass</text>
  <path class="grid" d="M150 100H590"/>
  <path class="w2" d="M216 100L304 70H590V100z"/>
  <text x="138" y="131" text-anchor="end">Percussion</text>
  <path class="grid" d="M150 140H590"/>
  <path class="w3" d="M304 140L414 110H590V140z"/>
  <text x="138" y="171" text-anchor="end">Strings</text>
  <path class="grid" d="M150 180H590"/>
  <path class="w4" d="M392 180L502 150H590V180z"/>
  <text x="138" y="211" text-anchor="end">Brass lead</text>
  <path class="grid" d="M150 220H590"/>
  <path class="w5" d="M502 220L568 190H590V220z"/>
  <path class="axis" d="M150 226v5"/>
  <text x="150" y="246" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M260 226v5"/>
  <text x="260" y="246" class="t2" text-anchor="middle">0.25</text>
  <path class="axis" d="M370 226v5"/>
  <text x="370" y="246" class="t2" text-anchor="middle">0.5</text>
  <path class="axis" d="M480 226v5"/>
  <text x="480" y="246" class="t2" text-anchor="middle">0.75</text>
  <path class="axis" d="M590 226v5"/>
  <text x="590" y="246" class="t2" text-anchor="middle">1</text>
  <path class="axis" d="M150 226H590"/>
  <text x="370" y="266" class="t2" text-anchor="middle">combat intensity I</text>
  <path class="edge dash" d="M436 18V226"/>
  <text x="436" y="13" class="t2" text-anchor="middle">I = 0.65</text>
  <text x="604" y="51" class="tm">1.00</text>
  <text x="604" y="91" class="tm">1.00</text>
  <text x="604" y="131" class="tm">1.00</text>
  <text x="604" y="171" class="tm">0.40</text>
  <text x="604" y="211" class="tm">0.00</text>
  <text x="604" y="13" class="t2">gain</text>
</svg>
<figcaption>Vertical layering. Every stem is always playing in sync; intensity only opens faders. The column on the right reads off the gains at the dashed line.</figcaption>
</figure>

All stems share tempo, key, and playhead, so a layer can enter or leave at any moment without re-sequencing. The intensity value is usually smoothed or given hysteresis so that the music doesn't jump back and forth when gameplay does.

### Stingers, parameters, and generative music

- **Stingers** are short one-shot phrases (a flourish on level-up, a hit on discovery) played over the running score and aligned to the next beat.
- **Parameter mapping** applies the RTPC/parameter mechanism used for engine pitch to the music. `Tension`, `PlayerHealth`, or `EnemyProximity` can drive layer gains, filter cutoffs, or a tempo change at a phrase boundary.
- **Generative and procedural music** assembles phrases at runtime from rules or small motifs, in MetaSounds, Wwise's Interactive Music hierarchy, or custom sequencers. It suits open-ended play where authored transitions can't cover every state.

A typical combination: combat intensity is handled **vertically**, phase changes (explore, combat, victory) are handled **horizontally**, and stingers mark discrete events.

## Mixing

The mix decides what the player hears when dozens of voices compete for attention. It is built as a **bus graph**. Voices route into category buses, category buses route into higher-level buses and the master, and effects and automation sit on the buses.

### Bus hierarchy

```mermaid
flowchart LR
    subgraph Voices
        W["Weapons"]
        F["Foley / footsteps"]
        AMB["Ambience"]
        VO["Dialogue"]
        MUS["Music stems"]
        UI["UI"]
    end
    W --> SFX["SFX bus"]
    F --> SFX
    AMB --> SFX
    VO --> DLG["Dialogue bus"]
    MUS --> MB["Music bus"]
    UI --> UIB["UI bus"]
    SFX -.->|send| RV["Aux: room reverb"]
    DLG -.->|send| RV
    SFX --> MST["Master bus<br/>limiter"]
    DLG --> MST
    MB --> MST
    UIB --> MST
    RV --> MST
```

Each bus has one fader and one effects chain for a whole category. The player's "Music / SFX / Dialogue" sliders are bus volumes, and a single EQ on the dialogue bus affects every line. Reverb lives on an **auxiliary (send/return) bus** that many voices share. UI and music are usually kept dry and non-spatialized.

### Ducking and sidechain compression

The core mixing problem in games is keeping dialogue intelligible over music and effects. **Ducking** lowers one bus while another is active, for example music by 8 dB and SFX by 5 dB while dialogue plays, with attack and release times so the change isn't noticed. **Sidechain compression** is the signal-driven version: the music compressor's detector listens to the dialogue bus level, so louder speech ducks the music more. Above a threshold $T$, a compressor with ratio $R$ applies gain

$$
G_{\mathrm{dB}} =
\begin{cases}
0 & L_{\mathrm{in}} \le T \\
-\left(1 - \dfrac{1}{R}\right)(L_{\mathrm{in}} - T) & L_{\mathrm{in}} > T
\end{cases}
$$

with attack and release times controlling how fast the gain reduction engages and recovers. For example, at a threshold of −24 dB and a ratio of 4:1, an input at −8 dB is 16 dB over, so it is turned down by 12 dB and comes out at −20 dB.

<figure class="fig">
<svg viewBox="0 0 724 292" role="img" aria-label="Left: compressor input against output level for ratios of 2, 4 and 20 to 1 above a threshold of minus 24 decibels. Right: music gain dropping by 8 decibels while dialogue plays, with a fast attack and slow release">
  <path class="grid" d="M60 244H330"/>
  <text x="53" y="248" class="t2" text-anchor="end">−50</text>
  <path class="grid" d="M60 202H330"/>
  <text x="53" y="206" class="t2" text-anchor="end">−40</text>
  <path class="grid" d="M60 160H330"/>
  <text x="53" y="164" class="t2" text-anchor="end">−30</text>
  <path class="grid" d="M60 118H330"/>
  <text x="53" y="122" class="t2" text-anchor="end">−20</text>
  <path class="grid" d="M60 76H330"/>
  <text x="53" y="80" class="t2" text-anchor="end">−10</text>
  <path class="grid" d="M60 34H330"/>
  <text x="53" y="38" class="t2" text-anchor="end">0</text>
  <path class="axis" d="M60 244v5"/>
  <text x="60" y="263" class="t2" text-anchor="middle">−50</text>
  <path class="axis" d="M114 244v5"/>
  <text x="114" y="263" class="t2" text-anchor="middle">−40</text>
  <path class="axis" d="M168 244v5"/>
  <text x="168" y="263" class="t2" text-anchor="middle">−30</text>
  <path class="axis" d="M222 244v5"/>
  <text x="222" y="263" class="t2" text-anchor="middle">−20</text>
  <path class="axis" d="M276 244v5"/>
  <text x="276" y="263" class="t2" text-anchor="middle">−10</text>
  <path class="axis" d="M330 244v5"/>
  <text x="330" y="263" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M60 34V244H330"/>
  <text x="195" y="282" class="t2" text-anchor="middle">input level (dB)</text>
  <text x="30" y="24" class="t2">output (dB)</text>
  <path class="edge dash" d="M60 244L330 34"/>
  <path class="s1" d="M200.4 134.8L330 84.4"/>
  <text x="336" y="88.4">2:1</text>
  <path class="s2" d="M200.4 134.8L330 109.6"/>
  <text x="336" y="113.6">4:1</text>
  <path class="s3" d="M200.4 134.8L330 129.8"/>
  <text x="336" y="137.8">20:1</text>
  <path class="s1" d="M60 244L200.4 134.8"/>
  <text x="192.4" y="128.8" class="t2" text-anchor="end">threshold</text>
  <path class="grid" d="M420 244H700"/>
  <text x="413" y="248" class="t2" text-anchor="end">−12</text>
  <path class="grid" d="M420 191.5H700"/>
  <text x="413" y="195.5" class="t2" text-anchor="end">−9</text>
  <path class="grid" d="M420 139H700"/>
  <text x="413" y="143" class="t2" text-anchor="end">−6</text>
  <path class="grid" d="M420 86.5H700"/>
  <text x="413" y="90.5" class="t2" text-anchor="end">−3</text>
  <path class="grid" d="M420 34H700"/>
  <text x="413" y="38" class="t2" text-anchor="end">0</text>
  <path class="axis" d="M420 244v5"/>
  <text x="420" y="263" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M476 244v5"/>
  <text x="476" y="263" class="t2" text-anchor="middle">1</text>
  <path class="axis" d="M532 244v5"/>
  <text x="532" y="263" class="t2" text-anchor="middle">2</text>
  <path class="axis" d="M588 244v5"/>
  <text x="588" y="263" class="t2" text-anchor="middle">3</text>
  <path class="axis" d="M644 244v5"/>
  <text x="644" y="263" class="t2" text-anchor="middle">4</text>
  <path class="axis" d="M700 244v5"/>
  <text x="700" y="263" class="t2" text-anchor="middle">5</text>
  <path class="axis" d="M420 34V244H700"/>
  <text x="560" y="282" class="t2" text-anchor="middle">time (s)</text>
  <text x="390" y="24" class="t2">music bus gain (dB)</text>
  <rect class="w4" stroke="none" x="476" y="34" width="112" height="210"/>
  <path class="s1" d="M420 34L422.2 34L424.5 34L426.7 34L429 34L431.2 34L433.4 34L435.7 34L437.9 34L440.2 34L442.4 34L444.6 34L446.9 34L449.1 34L451.4 34L453.6 34L455.8 34L458.1 34L460.3 34L462.6 34L464.8 34L467 34L469.3 34L471.5 34L473.8 34L476 59.4L478.2 122.5L480.5 150.9L482.7 163.6L485 169.3L487.2 171.9L489.4 173.1L491.7 173.6L493.9 173.8L496.2 173.9L498.4 174L500.6 174L502.9 174L505.1 174L507.4 174L509.6 174L511.8 174L514.1 174L516.3 174L518.6 174L520.8 174L523 174L525.3 174L527.5 174L529.8 174L532 174L534.2 174L536.5 174L538.7 174L541 174L543.2 174L545.4 174L547.7 174L549.9 174L552.2 174L554.4 174L556.6 174L558.9 174L561.1 174L563.4 174L565.6 174L567.8 174L570.1 174L572.3 174L574.6 174L576.8 174L579 174L581.3 174L583.5 174L585.8 174L588 170.5L590.2 157.5L592.5 145.8L594.7 135.2L597 125.5L599.2 116.8L601.4 108.9L603.7 101.8L605.9 95.4L608.2 89.5L610.4 84.2L612.6 79.5L614.9 75.1L617.1 71.2L619.4 67.7L621.6 64.5L623.8 61.6L626.1 58.9L628.3 56.6L630.6 54.4L632.8 52.5L635 50.7L637.3 49.1L639.5 47.7L641.8 46.4L644 45.2L646.2 44.1L648.5 43.2L650.7 42.3L653 41.5L655.2 40.8L657.4 40.2L659.7 39.6L661.9 39L664.2 38.6L666.4 38.1L668.6 37.7L670.9 37.4L673.1 37.1L675.4 36.8L677.6 36.5L679.8 36.3L682.1 36L684.3 35.9L686.6 35.7L688.8 35.5L691 35.4L693.3 35.2L695.5 35.1L697.8 35L700 34.9"/>
  <text x="532" y="54" class="t2" text-anchor="middle">dialogue playing</text>
  <text x="481.6" y="191.5" class="t2">fast attack</text>
  <text x="630" y="97" class="t2">slow release</text>
</svg>
<figcaption>Left, static compressor curves. At 20:1 the output barely rises above the threshold, which is a limiter. Right, a music bus ducked by 8 dB under a two-second line, with time constants of 50 ms down and 400 ms back up: the drop hides under the first syllable and the recovery is slow enough not to pump.</figcaption>
</figure>

**HDR audio** (used in DICE's Frostbite games and available in Wwise) extends this idea to the whole mix. Every sound is authored at a physically motivated loudness, and a sliding window of fixed size follows the loudest active sounds. When an explosion goes off nearby, quiet ambience drops below the window and is culled, which frees voices and imitates the ear adapting to loud sounds.

### Snapshots and mix states

Context changes such as a cutscene, the pause menu, going underwater, or low health are handled with **snapshots** (FMOD) or **states applied to buses** (Wwise). A snapshot is a stored set of bus volumes and effect parameters that the mixer interpolates toward over a fade time. An underwater snapshot might low-pass the SFX bus and add a heavy reverb send. A pause snapshot might duck everything except UI.

### Accessibility

Audio carries gameplay information that some players can't hear, and the mix should allow for this:

- **Separate volume sliders** for dialogue, music, SFX, and UI, plus a **dynamic range** option ("night mode" or "TV speakers") that compresses the master bus.
- A **mono downmix** option for players with single-sided hearing loss. Without it, hard-panned cues are lost.
- **Subtitles and captions** that include speaker names and important non-speech sounds, with size and background options.
- **Visualized sound cues**: on-screen direction indicators for footsteps, gunfire, and similar sounds, driven by the same emitter data the spatializer uses. Fortnite's sound visualization is a well-known example.

## DSP Basics

**Digital signal processing (DSP)** is the per-sample math applied on voices and buses. A few primitives account for most game audio effects.

### Gain, mixing, and resampling

- **Gain** is a per-sample multiply: $y[n] = g\,x[n]$.
- **Mixing** is summation: $y[n] = \sum_i g_i\,x_i[n]$. Summation is why float headroom and a master limiter matter.
- **Resampling / pitch shift** reads the source at a fractional rate $\rho$ with interpolation: $y[n] = x(n\rho)$. A rate of 2 plays an octave higher and twice as fast.

**Doppler shift** is resampling driven by relative motion. With speed of sound $c$, listener speed $v_l$ toward the source, and source speed $v_s$ toward the listener:

$$
\rho = \frac{c + v_l}{c - v_s}
$$

Games usually scale or clamp the effect, because physically correct Doppler at vehicle speeds sounds exaggerated. Velocities should come from smoothed positions so that teleports and frame hitches don't cause pitch spikes.

### Filters

The **biquad**, a second-order IIR filter, does most of the filtering work: low-pass for occlusion and distance, high-pass to remove rumble, and peaking and shelving EQ on buses:

$$
y[n] = b_0 x[n] + b_1 x[n-1] + b_2 x[n-2] - a_1 y[n-1] - a_2 y[n-2]
$$

{% include lab.html id="audio-filter" title="Filter and envelope" caption="Press Play note for sound; nothing plays before that. Pull the cutoff down to 500 Hz to hear the sawtooth move behind a wall. Raise the resonance and sweep the cutoff while a note plays: each harmonic rings as the peak crosses it. A long attack turns the same tone from a pluck into a swell." %}

The coefficients are computed from a cutoff (or center) frequency, $Q$, and gain, usually with the RBJ "Audio EQ Cookbook" formulas. Above the cutoff a second-order low-pass falls by about 12 dB per octave, and at the cutoff its gain is exactly $Q$, so $Q = 1/\sqrt{2}$ gives the flat −3 dB Butterworth response and larger values ring. Moving an occlusion low-pass from 20 kHz down to about 1 kHz is what makes a sound seem to come from behind a wall. When a cutoff is modulated every frame, interpolate the coefficients or use a state-variable filter to avoid zipper noise.

### Delay-based effects

A **delay line** is a ring buffer read $D$ samples behind its write head. It is the basis of echo, chorus, flanging, and algorithmic reverb:

$$
y[n] = x[n] + g\,y[n - D], \qquad |g| < 1
$$

Feedback produces a decaying echo. The level drops by a factor $g$ every $D$ samples, so the time to fall by 60 dB is $T_{60} = -3D / (f_s \log_{10} g)$: a 100 ms delay with $g = 0.5$ dies away in 1.0 s, and with $g = 0.8$ in 3.1 s. A **feedback delay network** of several mutually coupled delay lines produces a dense reverb tail. Convolution reverb computes $y = x * h$ against an impulse response, using partitioned FFT convolution so that long tails stay affordable in real time.

### Where effects go

Per-voice DSP, such as an occlusion filter on every source, scales with voice count. Per-bus DSP, such as one reverb or one compressor, costs the same no matter how many voices feed it. So **put expensive effects on buses, not voices**: use one shared reverb send per acoustic zone instead of a reverb on every voice.

## Performance Budgets

Audio shares the machine with everything else. It usually gets one dedicated thread (sometimes plus worker jobs for decoding and convolution), a CPU budget of a few percent of a core per frame, and a fixed memory pool. The audio thread must never block on the game or render thread. Budgets are set for three resources: **voices, CPU, and memory**.

### Voice management and limiting

Each active voice costs decoding, DSP, and mixing. Engines cap the number of physical voices (typically a few dozen on mobile and a few hundred on current consoles and PC) and handle the rest as follows:

- **Priority.** Every sound has a priority, often adjusted by distance. When the cap is reached, the lowest-priority voices are stolen or virtualized first. Player gunfire outranks a distant bird.
- **Virtual voices.** Inaudible or over-budget sounds keep advancing their playhead (or restart, or pause, depending on the chosen behavior) but render nothing until they become audible again.
- **Audibility culling.** Voices beyond the attenuation $r_{max}$, or below an audibility threshold under the current mix or HDR window, are not rendered. The cheapest voice is one that is never started.
- **Instance limits.** Rules such as "at most 4 footsteps" or "one of this UI ping", with a steal policy (oldest, quietest, or farthest), stop a swarm of identical sounds from smearing together and using up voices.

### CPU

| Cost center | Scales with | Main levers |
|-------------|-------------|-------------|
| Decoding | Number of compressed voices and codec cost | Stream long assets, use cheap-to-decode formats (ADPCM, PCM) for short frequent SFX, use hardware decoders where the platform has them |
| Per-voice DSP | Active voices × effects per voice | Virtualize aggressively; move effects to buses |
| Per-bus DSP | Number of buses and their effects | Share reverbs through sends; limit effect chains |
| Spatialization | Emitters × HRTF, rays, or paths | Spread occlusion rays over several frames; use HRTF only for near or important sources and cheaper panning for the rest |
| Mixing | Total active voices | The voice cap is effectively the mixing budget |

Profile on the target hardware with the middleware profiler connected (Wwise Profiler, FMOD Studio Profiler, or Unreal Insights), not on a development PC. Decode and DSP costs on consoles and mobile devices differ a lot from desktop costs. See [CPU Optimization](../optimization/cpu-optimization.html).

### Memory

- **Resident versus streamed.** Short, frequent, latency-sensitive sounds (footsteps, weapons, UI) are kept fully in memory in loaded banks. Long assets (music, ambience beds, dialogue) are streamed from disk in chunks. For streamed sounds that must start instantly, keep a small **prefetch** of the start of the file in memory.
- **Bank strategy.** Group assets into banks by level, region, or feature, and load or unload them with the content. Wwise's auto-defined SoundBanks (one bank per event, loaded on demand) avoid hand-maintaining large monolithic banks. This is the audio counterpart of texture and mesh streaming; see [Memory Optimization](../optimization/memory-optimization.html).
- **Codecs.** Choose a codec per asset based on how often it plays and how long it is. Vorbis and Opus give high compression at a higher decode cost. ADPCM gives about 4:1 compression with very cheap decoding. PCM is the reverse of Vorbis and Opus.
- **Localization.** Dialogue is often the largest audio asset set. Ship it in per-language packs and load only the selected language.

### Platform specifics

Mobile adds **battery and thermal** limits (audio is a constant CPU load), smaller voice and memory budgets, and OS audio-session rules such as interruptions, the silent switch, and routing to Bluetooth devices (which adds a lot of latency). Consoles impose **certification requirements**: correct behavior on suspend and resume, handling of output-device changes, and support for the platform's 3D audio path. Plan budgets for each target platform from the start, as you would for rendering; see [Platform Tuning](../optimization/platform-tuning.html).

## See also

- [Unreal Engine: Audio](../technology/unreal.html#audio-metasounds): MetaSounds, submixes, and Unreal's spatialization
- [VR/AR Development](../vr-ar/): head-tracked binaural audio and spatial tracking
- [CPU Optimization](../optimization/cpu-optimization.html): profiling and budgeting the audio thread
- [Platform Tuning](../optimization/platform-tuning.html): console and mobile audio constraints and certification
