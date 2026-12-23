---
layout: docs
title: Thermodynamics
description: "The four laws, entropy, free energies, phase equilibrium and engine cycles: what limits every process that moves heat."
permalink: /docs/physics/thermodynamics.html
---

A litre of air contains about $10^{22}$ molecules, yet its pressure, volume and temperature obey one short equation. Thermodynamics is the theory of such bulk quantities. It never asks what a system is made of, so the same few laws govern steam, batteries, magnets and black holes. By the end of this page you should be able to compute the best possible efficiency of an engine, say which way a reaction or phase change will go, and find where a real machine wastes work.

Mechanics runs equally well backwards. Heat does not: it flows from hot to cold, and never back without help. Entropy is the quantity that records this asymmetry, and most of the page is about using it. Sadi Carnot met the consequence first, in 1824, when he asked how much work a furnace can yield and found a ceiling that depends on two temperatures and nothing else:

$$\eta_{\max} = 1 - \frac{T_C}{T_H}.$$

| Law | Statement | What it forbids |
|-----|-----------|-----------------|
| Zeroth | Two systems in equilibrium with a third are in equilibrium with each other | A world without temperature |
| First | $dU = \delta Q - \delta W$: energy is conserved, and heat is one way of transferring it | Work from nothing |
| Second | $dS \geq \delta Q/T$: the entropy of an isolated system never decreases | Work from a single reservoir; heat flowing uphill unaided |
| Third | Entropy differences vanish as $T \to 0$ | Reaching absolute zero in finitely many steps |

## Systems, states and variables

### Types of system

| System | Exchanges energy | Exchanges matter | Example |
|--------|------------------|------------------|---------|
| Isolated | No | No | Gas in a sealed, rigid, insulated box |
| Closed | Yes | No | Gas behind a piston |
| Open | Yes | Yes | Turbine, compressor, living cell |

Walls matter as much as contents. **Adiabatic** walls block heat and **diathermal** walls pass it; **rigid** walls block work done by changing volume.

### State variables and equilibrium

A system is in **thermodynamic equilibrium** when its bulk variables are steady and nothing flows inside it. Very few numbers then fix the state. For a fixed amount of a simple fluid, any two of $P$, $V$, $T$ will do.

- **Extensive** variables double when you double the system: $V$, $U$, $S$, $N$. **Intensive** ones do not: $T$, $P$, $\mu$.
- **State functions**, such as $U$ and $S$, depend only on where the system is. They return to the same value after any closed cycle, $\oint dU = 0$.
- **Heat and work are not state functions.** They are amounts transferred along a path, written $\delta Q$ and $\delta W$. A body does not contain heat any more than a lake contains rain.

A **quasi-static** process is slow enough to pass through equilibrium states, so it can be drawn as a curve on a diagram. A **reversible** process is quasi-static and also free of friction and of heat flow across a finite temperature difference. No real process is reversible. Reversible ones matter because they set the limits.

### Equations of state

An **equation of state** describes a particular substance. The laws constrain it but do not supply it. The ideal gas ignores interactions:

$$PV = nRT = N k_B T.$$

The van der Waals equation gives molecules a volume $b$ and a mutual attraction $a$, which is enough to produce condensation and a critical point:

$$\left(P + \frac{a n^2}{V^2}\right)(V - nb) = nRT, \qquad T_c = \frac{8a}{27Rb},\quad P_c = \frac{a}{27b^2},\quad V_c = 3nb.$$

The [advanced page](thermodynamics-advanced.html#stability-and-convexity) works out how. For design work, use fitted reference equations such as IAPWS-95 for water, available through CoolProp or NIST REFPROP.

## The laws of thermodynamics

### Zeroth law and temperature

If $A$ and $B$ are each in equilibrium with $C$, they are in equilibrium with each other. That is what lets $C$ be a thermometer: every system in mutual equilibrium shares one number, its **temperature**.

The absolute scale does not depend on any substance. It is defined through a reversible engine, $T_C/T_H = Q_C/Q_H$. Since 2019 the size of the kelvin has been fixed by assigning $k_B = 1.380649 \times 10^{-23}\ \text{J/K}$ exactly, which makes the triple point of water (273.16 K) a measured quantity rather than the definition.

### First law: energy conservation

For a closed system, the change in internal energy is the heat added minus the work done *by* the system:

$$dU = \delta Q - \delta W, \qquad \delta W = P\,dV \ \text{(quasi-static)}.$$

> **Check the sign convention.** Chemistry texts, following IUPAC, count work done *on* the system and write $\Delta U = Q + W$. The physics is identical, but formulas from the two traditions cannot be mixed.
{: .warning }

A turbine or compressor is an **open system**. Pushing fluid in and out takes work too, and the enthalpy $H = U + PV$ absorbs it. In steady flow, with $h$ the enthalpy per unit mass,

$$\dot{Q} - \dot{W}_{\text{shaft}} = \dot{m}\left[(h_2 - h_1) + \tfrac{1}{2}(v_2^2 - v_1^2) + g(z_2 - z_1)\right].$$

This is the working form of the first law for power plants and refrigerators.

### Second law: direction and limits

Three classical statements turn out to be equivalent:

- **Clausius**: no process has as its *sole* result the transfer of heat from a colder body to a hotter one.
- **Kelvin–Planck**: no cycle has as its *sole* result the conversion of heat from a single reservoir into work.
- **Carathéodory**: near every equilibrium state there are others that no adiabatic process can reach.

Take any device that violates one of the first two, connect it to an ordinary engine or refrigerator, and the pair violates the other. Applied to an arbitrary cycle they give the **Clausius inequality**, with equality only when the cycle is reversible:

$$\oint \frac{\delta Q}{T} \leq 0 .$$

Equality for every reversible cycle means that $\delta Q_{\text{rev}}/T$ is the differential of a state function. That function is the **entropy**:

$$dS = \frac{\delta Q_{\text{rev}}}{T}, \qquad dS \geq \frac{\delta Q}{T}\ \text{(any process)}.$$

### Third law: the approach to absolute zero

Nernst (1906) found that the entropy change of any isothermal process in a condensed system tends to zero as $T \to 0$. Planck went further: the entropy of a perfect crystal itself tends to zero, which gives entropy an absolute scale. As a consequence, heat capacities and thermal expansion vanish at low temperature, and no finite sequence of steps reaches $T = 0$. Each cooling stage works by moving between two entropy curves, and those curves converge. Masanes and Oppenheim (2017) turned this **unattainability principle** into explicit bounds on cooling time.

Glasses and some crystals, including CO and ordinary ice, keep a **residual entropy** because they freeze into one of many disordered arrangements.

## Heat capacity and the ideal gas

Heat capacity is heat absorbed per degree, and it depends on what is held fixed:

$$C_V = \left(\frac{\partial U}{\partial T}\right)_V, \qquad C_P = \left(\frac{\partial H}{\partial T}\right)_P.$$

A gas heated at constant pressure also expands and does work, so it needs more heat per degree. For an ideal gas the molar values differ by exactly $R$ (**Mayer's relation**), and their ratio $\gamma = c_P/c_V$ controls everything adiabatic, from the speed of sound to engine efficiency. Lower-case $c_V$ and $c_P$ are per mole from here on.

| Gas | Active motions near room temperature | $c_V$ | $\gamma$ |
|-----|--------------------------------------|-------|----------|
| Monatomic (He, Ar) | 3 translations | $\tfrac{3}{2}R$ | $5/3 \approx 1.67$ |
| Diatomic (N₂, O₂, air) | 3 translations, 2 rotations | $\tfrac{5}{2}R$ | $7/5 = 1.40$ |
| Nonlinear polyatomic (CH₄) | 3 translations, 3 rotations, some vibration | $\geq 3R$ | $\leq 1.33$ |

Each active quadratic term contributes $\tfrac12 R$. Vibrations are missing from the diatomic row because their quantum spacing is too large, [a failure of classical physics](statistical-mechanics/classical-and-quantum.html#equipartition-and-its-failure) that puzzled Maxwell. Integrating $dS = (dU + P\,dV)/T$ gives the entropy change of an ideal gas between any two states:

$$\Delta S = n c_V \ln\frac{T_2}{T_1} + nR \ln\frac{V_2}{V_1}.$$

## Thermodynamic processes

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Pressure against volume for four ideal-gas processes leaving the same state A: isochoric vertical, isobaric horizontal, isothermal falling as one over V, adiabatic falling faster">
  <path class="grid" d="M64.0 280.0L520.0 280.0"/>
  <text class="t2" x="56" y="284" text-anchor="end">0</text>
  <path class="grid" d="M64.0 217.5L520.0 217.5"/>
  <text class="t2" x="56" y="221.5" text-anchor="end">0.5</text>
  <path class="grid" d="M64.0 155.0L520.0 155.0"/>
  <text class="t2" x="56" y="159" text-anchor="end">1</text>
  <path class="grid" d="M64.0 92.5L520.0 92.5"/>
  <text class="t2" x="56" y="96.5" text-anchor="end">1.5</text>
  <path class="grid" d="M64.0 30.0L520.0 30.0"/>
  <text class="t2" x="56" y="34" text-anchor="end">2</text>
  <path class="grid" d="M64.0 30.0L64.0 280.0"/>
  <text class="t2" x="64" y="298" text-anchor="middle">0.5</text>
  <path class="grid" d="M190.7 30.0L190.7 280.0"/>
  <text class="t2" x="190.7" y="298" text-anchor="middle">1</text>
  <path class="grid" d="M317.3 30.0L317.3 280.0"/>
  <text class="t2" x="317.3" y="298" text-anchor="middle">1.5</text>
  <path class="grid" d="M444.0 30.0L444.0 280.0"/>
  <text class="t2" x="444" y="298" text-anchor="middle">2</text>
  <path class="axis" d="M64 30V280H520"/>
  <text class="t2" x="292" y="318" text-anchor="middle">V / V<tspan dy="4" font-size="11">A</tspan></text>
  <text class="t2" x="30" y="20">P / P<tspan dy="4" font-size="11">A</tspan></text>
  <path class="w3" d="M190.7 280.0L190.7 155.0L195.0 157.9L199.3 160.7L203.5 163.4L207.8 166.0L212.1 168.5L216.4 170.8L220.7 173.2L225.0 175.4L229.3 177.5L233.6 179.6L237.9 181.6L242.2 183.5L246.5 185.4L250.8 187.2L255.1 189.0L259.4 190.7L263.7 192.3L268.0 193.9L272.2 195.4L276.5 196.9L280.8 198.4L285.1 199.8L289.4 201.2L293.7 202.5L298.0 203.8L302.3 205.0L306.6 206.2L310.9 207.4L315.2 208.6L319.5 209.7L323.8 210.8L328.1 211.9L332.4 212.9L336.7 213.9L340.9 214.9L345.2 215.8L349.5 216.8L353.8 217.7L358.1 218.6L362.4 219.4L366.7 220.3L371.0 221.1L375.3 221.9L379.6 222.7L383.9 223.5L388.2 224.2L392.5 225.0L396.8 225.7L401.1 226.4L405.4 227.1L409.6 227.7L413.9 228.4L418.2 229.0L422.5 229.7L426.8 230.3L431.1 230.9L435.4 231.5L439.7 232.1L444.0 232.6L444.0 280.0Z"/>
  <path class="grid" d="M64.0 30.0L67.8 37.3L71.7 44.3L75.5 50.8L79.3 57.0L83.2 62.8L87.0 68.4L90.8 73.7L94.7 78.7L98.5 83.5L102.3 88.1L106.2 92.4L110.0 96.6L113.8 100.6L117.6 104.4L121.5 108.0L125.3 111.5L129.1 114.9L133.0 118.1L136.8 121.2L140.6 124.2L144.5 127.1L148.3 129.9L152.1 132.6L156.0 135.2L159.8 137.7L163.6 140.1L167.5 142.4L171.3 144.6L175.1 146.8L179.0 148.9L182.8 151.0L186.6 153.0L190.5 154.9L194.3 156.8L198.1 158.6L201.9 160.3L205.8 162.0L209.6 163.7L213.4 165.3L217.3 166.9L221.1 168.4L224.9 169.9L228.8 171.3L232.6 172.8L236.4 174.1L240.3 175.5L244.1 176.8L247.9 178.0L251.8 179.3L255.6 180.5L259.4 181.7L263.3 182.8L267.1 184.0L270.9 185.1L274.8 186.2L278.6 187.2L282.4 188.2L286.3 189.2L290.1 190.2L293.9 191.2L297.7 192.1L301.6 193.1L305.4 194.0L309.2 194.9L313.1 195.7L316.9 196.6L320.7 197.4L324.6 198.2L328.4 199.0L332.2 199.8L336.1 200.6L339.9 201.3L343.7 202.1L347.6 202.8L351.4 203.5L355.2 204.2L359.1 204.9L362.9 205.6L366.7 206.3L370.6 206.9L374.4 207.5L378.2 208.2L382.1 208.8L385.9 209.4L389.7 210.0L393.5 210.6L397.4 211.2L401.2 211.7L405.0 212.3L408.9 212.8L412.7 213.4L416.5 213.9L420.4 214.4L424.2 215.0L428.0 215.5L431.9 216.0L435.7 216.5L439.5 216.9L443.4 217.4L447.2 217.9L451.0 218.4L454.9 218.8L458.7 219.3L462.5 219.7L466.4 220.1L470.2 220.6L474.0 221.0L477.8 221.4L481.7 221.8L485.5 222.2L489.3 222.6L493.2 223.0L497.0 223.4L500.8 223.8L504.7 224.2L508.5 224.6L512.3 224.9L516.2 225.3L520.0 225.7"/>
  <path class="grid" d="M94.7 36.5L98.5 44.5L102.3 52.1L106.2 59.4L110.0 66.2L113.8 72.7L117.6 78.8L121.5 84.6L125.3 90.2L129.1 95.5L133.0 100.5L136.8 105.3L140.6 109.9L144.5 114.3L148.3 118.5L152.1 122.5L156.0 126.4L159.8 130.1L163.6 133.6L167.5 137.0L171.3 140.3L175.1 143.4L179.0 146.4L182.8 149.3L186.6 152.2L190.5 154.9L194.3 157.5L198.1 160.0L201.9 162.4L205.8 164.7L209.6 167.0L213.4 169.2L217.3 171.3L221.1 173.4L224.9 175.3L228.8 177.3L232.6 179.1L236.4 180.9L240.3 182.7L244.1 184.4L247.9 186.0L251.8 187.6L255.6 189.2L259.4 190.7L263.3 192.2L267.1 193.6L270.9 195.0L274.8 196.3L278.6 197.6L282.4 198.9L286.3 200.2L290.1 201.4L293.9 202.5L297.7 203.7L301.6 204.8L305.4 205.9L309.2 207.0L313.1 208.0L316.9 209.0L320.7 210.0L324.6 211.0L328.4 211.9L332.2 212.9L336.1 213.8L339.9 214.6L343.7 215.5L347.6 216.3L351.4 217.2L355.2 218.0L359.1 218.8L362.9 219.5L366.7 220.3L370.6 221.0L374.4 221.7L378.2 222.5L382.1 223.1L385.9 223.8L389.7 224.5L393.5 225.1L397.4 225.8L401.2 226.4L405.0 227.0L408.9 227.6L412.7 228.2L416.5 228.8L420.4 229.4L424.2 229.9L428.0 230.5L431.9 231.0L435.7 231.5L439.5 232.0L443.4 232.6L447.2 233.0L451.0 233.5L454.9 234.0L458.7 234.5L462.5 235.0L466.4 235.4L470.2 235.9L474.0 236.3L477.8 236.7L481.7 237.2L485.5 237.6L489.3 238.0L493.2 238.4L497.0 238.8L500.8 239.2L504.7 239.6L508.5 239.9L512.3 240.3L516.2 240.7L520.0 241.1"/>
  <path class="s1" d="M190.7 155.0L444.0 155.0"/>
  <path class="s2" d="M190.7 155.0L195.0 157.1L199.3 159.1L203.5 161.0L207.8 162.9L212.1 164.8L216.4 166.5L220.7 168.3L225.0 169.9L229.3 171.5L233.6 173.1L237.9 174.6L242.2 176.1L246.5 177.6L250.8 179.0L255.1 180.3L259.4 181.7L263.7 183.0L268.0 184.2L272.2 185.4L276.5 186.6L280.8 187.8L285.1 189.0L289.4 190.1L293.7 191.1L298.0 192.2L302.3 193.2L306.6 194.2L310.9 195.2L315.2 196.2L319.5 197.1L323.8 198.1L328.1 199.0L332.4 199.8L336.7 200.7L340.9 201.5L345.2 202.4L349.5 203.2L353.8 204.0L358.1 204.7L362.4 205.5L366.7 206.2L371.0 207.0L375.3 207.7L379.6 208.4L383.9 209.1L388.2 209.8L392.5 210.4L396.8 211.1L401.1 211.7L405.4 212.3L409.6 213.0L413.9 213.6L418.2 214.2L422.5 214.7L426.8 215.3L431.1 215.9L435.4 216.4L439.7 217.0L444.0 217.5"/>
  <path class="s3" d="M190.7 155.0L195.0 157.9L199.3 160.7L203.5 163.4L207.8 166.0L212.1 168.5L216.4 170.8L220.7 173.2L225.0 175.4L229.3 177.5L233.6 179.6L237.9 181.6L242.2 183.5L246.5 185.4L250.8 187.2L255.1 189.0L259.4 190.7L263.7 192.3L268.0 193.9L272.2 195.4L276.5 196.9L280.8 198.4L285.1 199.8L289.4 201.2L293.7 202.5L298.0 203.8L302.3 205.0L306.6 206.2L310.9 207.4L315.2 208.6L319.5 209.7L323.8 210.8L328.1 211.9L332.4 212.9L336.7 213.9L340.9 214.9L345.2 215.8L349.5 216.8L353.8 217.7L358.1 218.6L362.4 219.4L366.7 220.3L371.0 221.1L375.3 221.9L379.6 222.7L383.9 223.5L388.2 224.2L392.5 225.0L396.8 225.7L401.1 226.4L405.4 227.1L409.6 227.7L413.9 228.4L418.2 229.0L422.5 229.7L426.8 230.3L431.1 230.9L435.4 231.5L439.7 232.1L444.0 232.6"/>
  <path class="s4" d="M190.7 155.0L190.7 42.5"/>
  <text x="454" y="159">Isobaric: T doubles</text>
  <text x="454" y="215.5">Isothermal: T fixed</text>
  <text x="454" y="244.6">Adiabatic: T falls 24%</text>
  <text x="200.7" y="52.75">Isochoric: no work</text>
  <circle class="fa" cx="190.7" cy="155.0" r="5"/>
  <text class="th" x="172.7" y="149">A</text>
  <text class="t2" x="304.7" y="248.8" text-anchor="middle">adiabatic work</text>
</svg>
<figcaption>Three quasi-static expansions of a diatomic gas ($\gamma = 1.4$) that start at $A$ and end at twice the volume, plus isochoric heating. The area under each curve is the work done. Doubling the volume delivers $1.00\,P_AV_A$ at constant pressure, $\ln 2 = 0.69$ at constant temperature and $0.61$ adiabatically, where the gas pays for the work out of its own internal energy.</figcaption>
</figure>

The adiabat is steeper than the isotherm by the factor $\gamma$, because a gas that does work without receiving heat must cool. The gap between the two curves is what allows a cycle to enclose area and deliver net work.

| Process | Path (ideal gas) | Work by gas $W$ | Heat in $Q$ | $\Delta U$ |
|---------|------------------|-----------------|-------------|------------|
| Isothermal | $PV = \text{const}$ | $nRT\ln(V_f/V_i)$ | $W$ | $0$ |
| Reversible adiabatic | $PV^{\gamma} = \text{const}$, $TV^{\gamma-1} = \text{const}$ | $-nc_V\Delta T$ | $0$ | $nc_V\Delta T$ |
| Isobaric | $V/T = \text{const}$ | $P(V_f - V_i)$ | $nc_P\Delta T$ | $nc_V\Delta T$ |
| Isochoric | $P/T = \text{const}$ | $0$ | $nc_V\Delta T$ | $nc_V\Delta T$ |

Two irreversible processes matter as much as these four:

- **Free expansion** into vacuum. No heat flows and no work is done, so an ideal gas keeps its temperature. Its entropy still rises by $nR\ln(V_f/V_i)$. Entropy is a state function, so it can be computed along the reversible isotherm that joins the same two states.
- **Throttling** through a valve. Enthalpy is conserved, $H_1 = H_2$. A real gas cools if $\mu_{JT} = (\partial T/\partial P)_H = \frac{V}{C_P}(T\alpha - 1)$ is positive, with $\alpha$ the thermal expansion coefficient. That holds below the gas's inversion temperature and is the basis of Linde liquefaction. In a refrigerator the liquid also flashes partly to vapour in the valve, and the latent heat does most of the cooling.

## Entropy

Clausius defined entropy through heat, $dS = \delta Q_{\text{rev}}/T$. Boltzmann defined it by counting: $S = k_B \ln \Omega$, where $\Omega$ is the number of microscopic arrangements that look the same from outside. The two agree wherever both apply.

Counting explains the direction of time. High-entropy macrostates contain exponentially more arrangements, so a system wandering among arrangements ends up there and stays. "Disorder" is a loose gloss for this. Entropy measures how much the macroscopic description leaves unsaid, which is why the same formula appears in [information theory](thermodynamics-advanced.html#thermodynamics-of-information).

**Entropy generation is lost work.** Every irreversibility produces entropy $S_{\text{gen}} \geq 0$. In surroundings at temperature $T_0$ it destroys an amount of work that a reversible process could have delivered (the Gouy–Stodola theorem):

$$W_{\text{lost}} = T_0\,S_{\text{gen}} .$$

> **Worked example.** Mix 1 kg of water at 80 °C with 1 kg at 20 °C. With equal masses the result is at 50 °C, or 323.15 K, and the entropy change is
>
> $$\Delta S = mc\,\ln\frac{T_f^2}{T_1T_2} = 4184\,\ln\frac{323.15^2}{353.15 \times 293.15} = 36\ \text{J/K}.$$
>
> No energy was lost. But an engine run between the two could have delivered work first, and with surroundings at 20 °C the opportunity thrown away is $293 \times 36 \approx 10.6$ kJ.
{: .tip }

Engineers call this accounting **exergy analysis** and use it to find which component of a plant wastes the most. Two other cases are standard. Heat $Q$ leaking from $T_H$ to $T_C$ generates $Q(1/T_C - 1/T_H)$. Mixing different ideal gases generates $-nR\sum_i x_i \ln x_i$, where $x_i$ are the mole fractions; mixing two samples of the same gas generates nothing, since the particles are indistinguishable.

## Thermodynamic potentials

Combining the first two laws, and allowing the particle number to vary, gives the **fundamental relation**:

$$dU = T\,dS - P\,dV + \mu\,dN.$$

The **chemical potential** $\mu$ is the energy cost of adding a particle. Particles flow from high $\mu$ to low, as heat flows from high $T$ to low.

An isolated system maximizes its entropy. A beaker on a bench is not isolated: it is held at the temperature and pressure of the room, and the room's entropy counts too. Each potential below packages "total entropy increases" as "this quantity decreases" for a particular set of fixed conditions.

| Potential | Differential | Decreases at fixed | Typical use |
|-----------|--------------|--------------------|-------------|
| Internal energy $U$ | $T\,dS - P\,dV + \mu\,dN$ | $S, V$ | Foundations |
| Enthalpy $H = U + PV$ | $T\,dS + V\,dP + \mu\,dN$ | $S, P$ | Flow processes, heats of reaction |
| Helmholtz $F = U - TS$ | $-S\,dT - P\,dV + \mu\,dN$ | $T, V$ | Rigid vessels, statistical mechanics |
| Gibbs $G = H - TS$ | $-S\,dT + V\,dP + \mu\,dN$ | $T, P$ | Chemistry, phase equilibrium |

At constant pressure $\Delta H$ is the heat a calorimeter measures. At constant temperature $-\Delta F$ is the most work a system can deliver, and at constant $T$ and $P$, $-\Delta G$ is the most *non-expansion* work. For a battery that work is electrical, so $\Delta G = -zF_{\!A}E$, where $z$ moles of electrons cross a voltage $E$ and $F_{\!A} = 96{,}485\ \text{C/mol}$ is Faraday's constant.

**Which way will it go?** At fixed $T$ and $P$ a change is spontaneous if $\Delta G = \Delta H - T\Delta S < 0$. Energy favours one side, entropy the other, and temperature sets the exchange rate:

| $\Delta H$ | $\Delta S$ | Spontaneous | Example |
|------------|------------|-------------|---------|
| $< 0$ | $> 0$ | Always | Combustion of octane to CO₂ and steam |
| $< 0$ | $< 0$ | Below $T = \Delta H/\Delta S$ | Freezing of water |
| $> 0$ | $> 0$ | Above $T = \Delta H/\Delta S$ | Melting of ice |
| $> 0$ | $< 0$ | Never | |

For ice, $\Delta H = 6.01$ kJ/mol and $\Delta S = 22.0$ J/(mol K), and the ratio is 273 K. The sign of $\Delta G$ says nothing about speed. Diamond is unstable relative to graphite at room conditions and is in no hurry.

### Maxwell relations

Mixed second derivatives of a state function are equal in either order. Applied to the four potentials, that gives the Maxwell relations. The two most useful are

$$\left(\frac{\partial S}{\partial V}\right)_T = \left(\frac{\partial P}{\partial T}\right)_V, \qquad \left(\frac{\partial S}{\partial P}\right)_T = -\left(\frac{\partial V}{\partial T}\right)_P.$$

No instrument reads entropy. These relations replace its derivatives with slopes of the equation of state, which are easy to measure. The first one gives, for example,

$$\left(\frac{\partial U}{\partial V}\right)_T = T\left(\frac{\partial P}{\partial T}\right)_V - P,$$

which is zero for an ideal gas and $an^2/V^2$ for a van der Waals gas. All four relations, a mnemonic and the Jacobian method are on the [advanced page](thermodynamics-advanced.html#maxwell-relations-and-the-thermodynamic-square).

## Phase equilibrium

Two phases coexist when temperature, pressure and chemical potential are equal in both. For a pure substance $\mu$ is the Gibbs energy per mole, so the stable phase is the one with the lowest molar $G$, and phase boundaries are where two such surfaces cross.

<figure class="fig">
<svg viewBox="0 0 720 400" role="img" aria-label="Pressure-temperature phase diagram of water computed from IAPWS equations, with triple point, normal boiling point and critical point">
  <path class="grid" d="M78.0 307.3L690.0 307.3"/>
  <text class="t2" x="70" y="311.3" text-anchor="end">1 Pa</text>
  <path class="grid" d="M78.0 241.9L690.0 241.9"/>
  <text class="t2" x="70" y="245.9" text-anchor="end">100 Pa</text>
  <path class="grid" d="M78.0 176.4L690.0 176.4"/>
  <text class="t2" x="70" y="180.4" text-anchor="end">10 kPa</text>
  <path class="grid" d="M78.0 111.0L690.0 111.0"/>
  <text class="t2" x="70" y="115" text-anchor="end">1 MPa</text>
  <path class="grid" d="M78.0 45.6L690.0 45.6"/>
  <text class="t2" x="70" y="49.61" text-anchor="end">100 MPa</text>
  <path class="grid" d="M78.0 30.0L78.0 340.0"/>
  <text class="t2" x="78" y="358" text-anchor="middle">200</text>
  <path class="grid" d="M195.7 30.0L195.7 340.0"/>
  <text class="t2" x="195.7" y="358" text-anchor="middle">300</text>
  <path class="grid" d="M313.4 30.0L313.4 340.0"/>
  <text class="t2" x="313.4" y="358" text-anchor="middle">400</text>
  <path class="grid" d="M431.1 30.0L431.1 340.0"/>
  <text class="t2" x="431.1" y="358" text-anchor="middle">500</text>
  <path class="grid" d="M548.8 30.0L548.8 340.0"/>
  <text class="t2" x="548.8" y="358" text-anchor="middle">600</text>
  <path class="grid" d="M666.5 30.0L666.5 340.0"/>
  <text class="t2" x="666.5" y="358" text-anchor="middle">700</text>
  <path class="axis" d="M78 30V340H690"/>
  <text class="t2" x="384" y="378" text-anchor="middle">Temperature (K)</text>
  <text class="t2" x="44" y="20">Pressure</text>
  <path class="s1" d="M78.0 333.1L79.5 330.4L80.9 327.8L82.4 325.1L83.8 322.5L85.3 320.0L86.8 317.5L88.2 315.0L89.7 312.5L91.1 310.0L92.6 307.6L94.1 305.2L95.5 302.9L97.0 300.5L98.4 298.2L99.9 296.0L101.4 293.7L102.8 291.5L104.3 289.3L105.7 287.1L107.2 284.9L108.6 282.8L110.1 280.7L111.6 278.6L113.0 276.6L114.5 274.5L115.9 272.5L117.4 270.5L118.9 268.5L120.3 266.6L121.8 264.6L123.2 262.7L124.7 260.8L126.2 258.9L127.6 257.1L129.1 255.2L130.5 253.4L132.0 251.6L133.5 249.8L134.9 248.1L136.4 246.3L137.8 244.6L139.3 242.9L140.8 241.2L142.2 239.5L143.7 237.8L145.1 236.2L146.6 234.6L148.1 232.9L149.5 231.3L151.0 229.8L152.4 228.2L153.9 226.6L155.3 225.1L156.8 223.6L158.3 222.1L159.7 220.6L161.2 219.1L162.6 217.6L164.1 216.1"/>
  <path class="s1" d="M164.1 216.1L167.8 212.9L171.5 209.8L175.2 206.8L178.9 203.8L182.6 200.9L186.3 198.1L190.0 195.3L193.7 192.6L197.4 190.0L201.1 187.5L204.8 184.9L208.5 182.5L212.2 180.1L215.9 177.8L219.6 175.5L223.3 173.2L227.0 171.1L230.7 168.9L234.4 166.8L238.1 164.8L241.8 162.8L245.5 160.8L249.2 158.9L252.9 157.0L256.6 155.2L260.3 153.4L264.0 151.6L267.7 149.9L271.4 148.2L275.1 146.5L278.8 144.9L282.4 143.3L286.1 141.7L289.8 140.1L293.5 138.6L297.2 137.1L300.9 135.7L304.6 134.2L308.3 132.8L312.0 131.5L315.7 130.1L319.4 128.8L323.1 127.5L326.8 126.2L330.5 124.9L334.2 123.7L337.9 122.4L341.6 121.2L345.3 120.1L349.0 118.9L352.7 117.8L356.4 116.6L360.1 115.5L363.8 114.4L367.5 113.4L371.2 112.3L374.9 111.3L378.6 110.3L382.3 109.2L386.0 108.3L389.7 107.3L393.4 106.3L397.1 105.4L400.8 104.4L404.5 103.5L408.2 102.6L411.9 101.7L415.6 100.8L419.3 99.9L423.0 99.1L426.7 98.2L430.4 97.4L434.1 96.6L437.8 95.8L441.5 95.0L445.2 94.2L448.9 93.4L452.6 92.6L456.3 91.8L460.0 91.1L463.7 90.3L467.4 89.6L471.1 88.9L474.8 88.2L478.5 87.4L482.2 86.7L485.9 86.1L489.6 85.4L493.2 84.7L496.9 84.0L500.6 83.4L504.3 82.7L508.0 82.1L511.7 81.4L515.4 80.8L519.1 80.1L522.8 79.5L526.5 78.9L530.2 78.3L533.9 77.7L537.6 77.1L541.3 76.5L545.0 75.9L548.7 75.3L552.4 74.8L556.1 74.2L559.8 73.6L563.5 73.1L567.2 72.5L570.9 71.9L574.6 71.4L578.3 70.8L582.0 70.3L585.7 69.8L589.4 69.2L593.1 68.7L596.8 68.1L600.5 67.6L604.2 67.1"/>
  <path class="s1" d="M138.2 35.2L138.3 35.2L138.5 35.3L138.6 35.3L138.7 35.4L138.9 35.4L139.0 35.5L139.1 35.6L139.3 35.6L139.4 35.7L139.5 35.7L139.6 35.8L139.8 35.9L139.9 35.9L140.0 36.0L140.2 36.0L140.3 36.1L140.4 36.2L140.6 36.2L140.7 36.3L140.8 36.3L140.9 36.4L141.1 36.5L141.2 36.5L141.3 36.6L141.5 36.7L141.6 36.7L141.7 36.8L141.9 36.9L142.0 36.9L142.1 37.0L142.2 37.1L142.4 37.1L142.5 37.2L142.6 37.3L142.8 37.3L142.9 37.4L143.0 37.5L143.2 37.5L143.3 37.6L143.4 37.7L143.6 37.7L143.7 37.8L143.8 37.9L143.9 38.0L144.1 38.0L144.2 38.1L144.3 38.2L144.5 38.3L144.6 38.3L144.7 38.4L144.9 38.5L145.0 38.6L145.1 38.6L145.2 38.7L145.4 38.8L145.5 38.9L145.6 39.0L145.8 39.0L145.9 39.1L146.0 39.2L146.2 39.3L146.3 39.4L146.4 39.5L146.5 39.5L146.7 39.6L146.8 39.7L146.9 39.8L147.1 39.9L147.2 40.0L147.3 40.1L147.5 40.2L147.6 40.3L147.7 40.3L147.8 40.4L148.0 40.5L148.1 40.6L148.2 40.7L148.4 40.8L148.5 40.9L148.6 41.0L148.8 41.1L148.9 41.2L149.0 41.3L149.1 41.4L149.3 41.5L149.4 41.6L149.5 41.7L149.7 41.8L149.8 41.9L149.9 42.0L150.1 42.2L150.2 42.3L150.3 42.4L150.4 42.5L150.6 42.6L150.7 42.7L150.8 42.8L151.0 42.9L151.1 43.1L151.2 43.2L151.4 43.3L151.5 43.4L151.6 43.6L151.7 43.7L151.9 43.8L152.0 43.9L152.1 44.1L152.3 44.2L152.4 44.3L152.5 44.5L152.7 44.6L152.8 44.7L152.9 44.9L153.0 45.0L153.2 45.2L153.3 45.3L153.4 45.5L153.6 45.6L153.7 45.8L153.8 45.9L154.0 46.1L154.1 46.2L154.2 46.4L154.3 46.5L154.5 46.7L154.6 46.9L154.7 47.0L154.9 47.2L155.0 47.4L155.1 47.6L155.3 47.8L155.4 47.9L155.5 48.1L155.6 48.3L155.8 48.5L155.9 48.7L156.0 48.9L156.2 49.1L156.3 49.3L156.4 49.5L156.6 49.7L156.7 50.0L156.8 50.2L156.9 50.4L157.1 50.6L157.2 50.9L157.3 51.1L157.5 51.4L157.6 51.6L157.7 51.9L157.9 52.1L158.0 52.4L158.1 52.7L158.2 53.0L158.4 53.2L158.5 53.5L158.6 53.8L158.8 54.2L158.9 54.5L159.0 54.8L159.2 55.1L159.3 55.5L159.4 55.8L159.6 56.2L159.7 56.6L159.8 57.0L159.9 57.4L160.1 57.8L160.2 58.2L160.3 58.7L160.5 59.1L160.6 59.6L160.7 60.1L160.9 60.6L161.0 61.2L161.1 61.8L161.2 62.4L161.4 63.0L161.5 63.6L161.6 64.3L161.8 65.1L161.9 65.8L162.0 66.7L162.2 67.5L162.3 68.5L162.4 69.5L162.5 70.6L162.7 71.8L162.8 73.1L162.9 74.6L163.1 76.2L163.2 78.0L163.3 80.2L163.5 82.7L163.6 85.9L163.7 89.9L163.8 95.6L164.0 105.4L164.1 215.8"/>
  <path class="edge dash" d="M78.0 143.6L690.0 143.6"/>
  <text class="t2" x="684" y="136.6" text-anchor="end">1 atm</text>
  <path class="grid" d="M604.2 67.1L604.2 30.0"/>
  <path class="grid" d="M604.2 67.1L690.0 67.1"/>
  <circle class="fa" cx="164.1" cy="216.1" r="5"/>
  <circle class="fa" cx="604.2" cy="67.1" r="5"/>
  <circle class="fa" cx="281.8" cy="143.6" r="5"/>
  <text x="176.1" y="232.1">Triple point: 273.16 K, 611.66 Pa</text>
  <text x="592.2" y="59.08" text-anchor="end">Critical point: 647.10 K, 22.06 MPa</text>
  <text x="291.7" y="161.6">Boils at 373.12 K</text>
  <text class="th" x="108.6" y="160.8" text-anchor="middle">Ice</text>
  <text class="th" x="248.7" y="85.57" text-anchor="middle">Liquid</text>
  <text class="th" x="454.6" y="226.3" text-anchor="middle">Vapour</text>
  <text class="t2" x="647.6" y="58.62" text-anchor="middle">Supercritical</text>
</svg>
<figcaption>Phase diagram of water, computed from the IAPWS melting, sublimation and saturation equations. The pressure axis is logarithmic. The melting line leans slightly left, because ice is less dense than water, and is so steep that 100 MPa lowers the melting point by only 9 K. Atmospheric pressure passes above the triple point, so ice melts before it boils; on Mars, near 600 Pa, it usually sublimates.</figcaption>
</figure>

**Gibbs phase rule.** With $C$ components in $\Pi$ coexisting phases, $C - \Pi + 2$ intensive variables remain free. Pure water has two in a single phase (an area on the diagram), one where two phases meet (a line) and none where three meet, which is why the triple point is a *point* and made a good thermometric standard.

**Clausius–Clapeyron relation.** Requiring $\mu$ to stay equal along a boundary gives its slope from the latent heat $L$ and the volume change $\Delta V$:

$$\frac{dP}{dT} = \frac{L}{T\,\Delta V}.$$

Water expands on freezing, so its melting line leans backwards. For boiling well below the critical point the liquid volume is negligible, and the vapour pressure grows as $P \propto e^{-L_m/RT}$. Near 15 °C that means 6 to 7% more water vapour per kelvin, which is why a warmer atmosphere produces heavier rain.

Melting and boiling have a latent heat and are **first-order** transitions. At the critical point the distinction between liquid and vapour disappears continuously, with no latent heat but with diverging fluctuations. The theory of such [continuous transitions](statistical-mechanics/phase-transitions-and-advanced.html) belongs to statistical mechanics.

## Heat engines, refrigerators and heat pumps

An engine takes heat $Q_H$ from a hot reservoir, delivers work $W$, and must pass $Q_C = Q_H - W$ on to a cold one. The rejected heat is not poor design: it carries away the entropy that arrived with $Q_H$.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Energy flows to scale: a Carnot engine turns 100 units of heat into 40 of work and 60 of waste heat; the reversed cycle uses 40 of work to lift 60 from cold and deliver 100">
  <text class="th" x="170" y="20" text-anchor="middle">Heat engine</text>
  <rect class="w2" x="20" y="34" width="300" height="40" rx="6"/>
  <text x="34" y="59">Hot reservoir, 500 K</text>
  <rect class="w1" x="20" y="266" width="300" height="40" rx="6"/>
  <text x="34" y="291">Cold reservoir, 300 K</text>
  <path class="w2" d="M80 74V120H180V74z"/>
  <path class="w1" d="M80 200V240H68L110 264L152 240H140V200z"/>
  <path class="w3" d="M180 140H222V128L246 160L222 192V180H180z"/>
  <text x="252" y="156">Work</text>
  <text x="252" y="174">40</text>
  <rect class="hot" x="68" y="120" width="112" height="80" rx="8"/>
  <text class="th" x="124" y="165" text-anchor="middle">Cycle</text>
  <text x="130" y="100" text-anchor="middle">Heat 100</text>
  <text x="110" y="226" text-anchor="middle">Heat 60</text>
  <text class="th" x="550" y="20" text-anchor="middle">Refrigerator or heat pump</text>
  <rect class="w2" x="400" y="34" width="300" height="40" rx="6"/>
  <text x="414" y="59">Hot reservoir, 500 K</text>
  <rect class="w1" x="400" y="266" width="300" height="40" rx="6"/>
  <text x="414" y="291">Cold reservoir, 300 K</text>
  <path class="w1" d="M460 266V200H520V266z"/>
  <path class="w2" d="M460 120V98H448L510 76L572 98H560V120z"/>
  <path class="w3" d="M626 140H586V128L562 160L586 192V180H626z"/>
  <text x="632" y="156">Work</text>
  <text x="632" y="174">40</text>
  <rect class="hot" x="448" y="120" width="112" height="80" rx="8"/>
  <text class="th" x="504" y="165" text-anchor="middle">Cycle</text>
  <text x="510" y="104" text-anchor="middle">Heat 100</text>
  <text x="490" y="236" text-anchor="middle">Heat 60</text>
</svg>
<figcaption>Energy flows drawn to scale for a reversible machine between 500 K and 300 K. Forward, it is an engine with $\eta = 40\%$. Reversed, the same numbers describe a refrigerator with $\text{COP}_R = 60/40 = 1.5$, or a heat pump with $\text{COP}_{HP} = 100/40 = 2.5$. In both directions the entropy taken from one reservoir equals the entropy given to the other: $100/500 = 60/300$.</figcaption>
</figure>

| Device | Figure of merit | Carnot limit |
|--------|-----------------|--------------|
| Heat engine | $\eta = W/Q_H$ | $1 - T_C/T_H$ |
| Refrigerator | $\text{COP}_R = Q_C/W$ | $T_C/(T_H - T_C)$ |
| Heat pump | $\text{COP}_{HP} = Q_H/W$ | $T_H/(T_H - T_C)$ |

### The Carnot cycle

Two isotherms joined by two adiabats: absorb $Q_H$ while expanding at $T_H$, cool by expanding without heat, reject $Q_C$ while compressing at $T_C$, warm by compressing without heat. On a temperature–entropy diagram this is a rectangle. Its area is the work and the area under its top edge is $Q_H$, so the efficiency $1 - T_C/T_H$ can be read off without algebra.

**Carnot's theorem.** No engine between two reservoirs beats a reversible one. If one did, it could drive a reversed Carnot engine and the pair would move heat from cold to hot with no other effect. It follows that all reversible engines between the same temperatures share one efficiency, whatever they contain.

### Practical cycles

{% include lab.html id="heat-engine" title="Heat engine cycles" caption="Reversible cycles for one mole of diatomic gas working against a 300 K cold side. Both shaded areas equal the work. Start with Otto and raise the volume ratio: efficiency climbs while the loop thins, and it reaches the Carnot limit just as the work vanishes. Raising the peak temperature gives an Otto engine more work but no extra efficiency. Then try Carnot, which needs a very large volume ratio to work across a useful temperature range." %}

| Cycle | Heat added | Ideal efficiency | Used in |
|-------|------------|------------------|---------|
| Otto | At constant volume | $1 - r^{1-\gamma}$, with $r$ the compression ratio | Petrol engines |
| Diesel | At constant pressure | $1 - \dfrac{r^{1-\gamma}(r_c^{\gamma} - 1)}{\gamma(r_c - 1)}$, with $r_c$ the cutoff ratio | Compression-ignition engines |
| Brayton | At constant pressure, in steady flow | $1 - r_p^{-(\gamma-1)/\gamma}$, with $r_p$ the pressure ratio | Gas turbines, jet engines |
| Rankine | Boiling a liquid | From steam tables | Steam, nuclear and solar thermal plants |
| Stirling | Along an isotherm | $1 - T_C/T_H$ with a perfect regenerator | Cryocoolers, niche engines |

At equal compression ratio Otto beats Diesel. Diesel engines win in practice because they compress air alone and so cannot knock, which allows ratios of about 15 to 22 against 8 to 13 for petrol. A **combined-cycle** plant sends the exhaust of a gas turbine to a steam cycle, using the waste of one engine as the fuel of another.

A Carnot engine is also infinitely slow, so its power is zero. If heat must cross finite temperature differences and the engine is tuned for maximum power, the simplest model (Chambadal, Novikov, Curzon and Ahlborn) gives $\eta = 1 - \sqrt{T_C/T_H}$. It is a model result rather than a law, but often lands closer to real plants.

### Worked examples

**Power plant.** Steam at 810 K, condensed at 300 K, has a Carnot limit of $1 - 300/810 = 63\%$. Subcritical coal plants reach roughly 33 to 38% and ultra-supercritical ones 42 to 47%, losing the rest to friction, throttling, finite-rate heat transfer and the fact that much of the heat enters well below the peak temperature. Gas turbines start much hotter. The Guinness record for a combined-cycle plant is 64.18%, set by Keadby 2 in England and verified in May 2024.

**Petrol engine.** With $r = 10$ and $\gamma = 1.4$ the Otto formula gives $1 - 10^{-0.4} = 60\%$. Real engines manage 25 to 40% at the crankshaft. The gap comes from heat lost to the cylinder walls, combustion that takes time, pumping, friction, and the lower $\gamma$ of hot combustion gas.

**Heat pump.** Holding a room at 293 K with outdoor air at 273 K allows a COP of $293/20 = 14.7$. Real air-source units reach about 2 to 5, partly because their heat exchangers must run hotter than the room and colder than the air. Even a COP of 3 delivers three times the heat of a resistive heater from the same electricity.

## Where it is used

- **Refrigeration.** The vapour-compression cycle evaporates a refrigerant at low pressure and condenses it at high pressure. The Kigali Amendment is phasing down high-warming HFCs in favour of fluids such as propane (R-290) and CO₂ (R-744).
- **Chemistry.** Equilibrium constants follow from $\Delta G^\circ = -RT\ln K$. At 298 K, every 5.7 kJ/mol changes $K$ by a factor of ten.
- **Materials.** Alloy phase diagrams are computed by minimizing fitted Gibbs energies, a method called CALPHAD.
- **Atmosphere.** Rising air expands adiabatically and cools at $g/c_P = 9.8$ K per kilometre when dry (with $c_P$ per kilogram, 1005 J/(kg·K)), and more slowly once vapour condenses.
- **Computing.** Erasing a bit costs at least $k_BT\ln 2$ of heat, [Landauer's bound](thermodynamics-advanced.html#thermodynamics-of-information).

## Further reading

- Schroeder, *An Introduction to Thermal Physics*: the best first book.
- Callen, *Thermodynamics and an Introduction to Thermostatistics*: the clearest formal treatment.
- Çengel and Boles, *Thermodynamics: An Engineering Approach*: cycles, tables and exergy.
- Carnot, [*Reflections on the Motive Power of Heat*](https://www.gutenberg.org/ebooks/78610) (1824), and the [Feynman Lectures, chapter 44](https://www.feynmanlectures.caltech.edu/I_44.html).
- [MIT 5.60, Thermodynamics & Kinetics](https://ocw.mit.edu/courses/5-60-thermodynamics-kinetics-spring-2008/): full lecture course.
- [CoolProp](https://github.com/CoolProp/CoolProp) and [thermo](https://github.com/CalebBell/thermo): fluid properties in Python.

## See also

- [Advanced Thermodynamics](thermodynamics-advanced.html): Legendre structure, stability, and thermodynamics away from equilibrium.
- [Statistical Mechanics](statistical-mechanics/): where the laws come from.
- [Phase Transitions](statistical-mechanics/phase-transitions-and-advanced.html): critical points and universality.
- [Black Holes](relativity/black-holes.html): horizons that carry entropy and temperature.
