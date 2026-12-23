---
layout: docs
title: "Languages & Runtimes: Compilers & Runtimes"
description: "How source text becomes running code: parsing, SSA, optimisation and code generation, then JIT tiers, garbage collectors and WebAssembly."
permalink: /docs/languages/compilers-and-runtimes.html
---

After this page you should be able to read compiler output without fear, predict which optimisations a compiler can and cannot do for you, explain why a program is slow for its first few seconds, and choose a garbage collector for a reason. The examples are small and real: the machine code came from a compiler and the timings were measured.

## From text to instructions

A compiler is a chain of translations. Each stage uses a representation in which its own job is easy.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="One statement shown as tokens, syntax tree, SSA intermediate code and x86-64 instructions">
  <defs><marker id="ah3" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="2" y="46" width="164" height="276" rx="4"/>
  <text class="th" x="4" y="18">1  Tokens</text>
  <text class="t2" x="4" y="36">made by: lexer</text>
  <rect class="box" x="186" y="46" width="164" height="276" rx="4"/>
  <text class="th" x="188" y="18">2  Syntax tree</text>
  <text class="t2" x="188" y="36">made by: parser, type checker</text>
  <rect class="box" x="370" y="46" width="164" height="276" rx="4"/>
  <text class="th" x="372" y="18">3  SSA form</text>
  <text class="t2" x="372" y="36">made by: optimiser</text>
  <rect class="box" x="554" y="46" width="164" height="276" rx="4"/>
  <text class="th" x="556" y="18">4  Machine code</text>
  <text class="t2" x="556" y="36">made by: code generator</text>
  <path class="edge" d="M167 184H184" marker-end="url(#ah3)"/>
  <path class="edge" d="M351 184H368" marker-end="url(#ah3)"/>
  <path class="edge" d="M535 184H552" marker-end="url(#ah3)"/>
  <rect class="w1" x="14" y="58" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="74" text-anchor="middle">s</text>
  <text class="t2" x="60" y="74">name</text>
  <rect class="w1" x="14" y="86" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="102" text-anchor="middle">+=</text>
  <text class="t2" x="60" y="102">operator</text>
  <rect class="w1" x="14" y="114" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="130" text-anchor="middle">a</text>
  <text class="t2" x="60" y="130">name</text>
  <rect class="w1" x="14" y="142" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="158" text-anchor="middle">[</text>
  <text class="t2" x="60" y="158">bracket</text>
  <rect class="w1" x="14" y="170" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="186" text-anchor="middle">i</text>
  <text class="t2" x="60" y="186">name</text>
  <rect class="w1" x="14" y="198" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="214" text-anchor="middle">]</text>
  <text class="t2" x="60" y="214">bracket</text>
  <rect class="w1" x="14" y="226" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="242" text-anchor="middle">*</text>
  <text class="t2" x="60" y="242">operator</text>
  <rect class="w1" x="14" y="254" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="270" text-anchor="middle">8</text>
  <text class="t2" x="60" y="270">integer</text>
  <rect class="w1" x="14" y="282" width="36" height="22" rx="3"/>
  <text class="tm" x="32" y="298" text-anchor="middle">;</text>
  <text class="t2" x="60" y="298">end</text>
  <path class="edge" d="M268 92L228 138"/>
  <path class="edge" d="M268 92L306 138"/>
  <path class="edge" d="M306 152L276 200"/>
  <path class="edge" d="M306 152L332 200"/>
  <path class="edge" d="M276 214L250 264"/>
  <path class="edge" d="M276 214L302 264"/>
  <rect class="w1" x="248" y="69" width="40" height="26" rx="13"/>
  <text class="tm" x="268" y="86" text-anchor="middle">+=</text>
  <rect class="w1" x="208" y="137" width="40" height="26" rx="13"/>
  <text class="tm" x="228" y="154" text-anchor="middle">s</text>
  <rect class="w1" x="286" y="137" width="40" height="26" rx="13"/>
  <text class="tm" x="306" y="154" text-anchor="middle">*</text>
  <rect class="w1" x="251" y="199" width="50" height="26" rx="13"/>
  <text class="tm" x="276" y="216" text-anchor="middle">a[i]</text>
  <rect class="w1" x="316" y="199" width="32" height="26" rx="13"/>
  <text class="tm" x="332" y="216" text-anchor="middle">8</text>
  <rect class="w1" x="230" y="261" width="40" height="26" rx="13"/>
  <text class="tm" x="250" y="278" text-anchor="middle">a</text>
  <rect class="w1" x="282" y="261" width="40" height="26" rx="13"/>
  <text class="tm" x="302" y="278" text-anchor="middle">i</text>
  <text class="t2" x="268" y="310" text-anchor="middle">every node: int</text>
  <text class="tm" x="380" y="82">p1 = a + i1 * 4</text>
  <text class="tm" x="380" y="112">v1 = load p1</text>
  <text class="tm" x="380" y="142">w1 = v1 &lt;&lt; 3</text>
  <text class="tm" x="380" y="172">s2 = s1 + w1</text>
  <text class="t2" x="380" y="224">Each name is assigned</text>
  <text class="t2" x="380" y="242">once. The indexing is</text>
  <text class="t2" x="380" y="260">now visible arithmetic,</text>
  <text class="t2" x="380" y="278">and * 8 became a shift.</text>
  <text class="tm" x="562" y="82">mov esi,</text>
  <text class="tm" x="578" y="106">[rdi + 4*rdx]</text>
  <text class="tm" x="562" y="130">lea eax,</text>
  <text class="tm" x="578" y="154">[rax + 8*rsi]</text>
  <text class="t2" x="562" y="224">rdi is a, rdx is i,</text>
  <text class="t2" x="562" y="242">eax is s, esi is a</text>
  <text class="t2" x="562" y="260">temporary. Two</text>
  <text class="t2" x="562" y="278">instructions remain.</text>
</svg>
<figcaption>The statement <code>s += a[i] * 8;</code> in four forms. Each stage throws away something the next does not need: spacing, then grammar, then names, then the unlimited supply of registers. The machine code is clang's, with the multiply folded into the address arithmetic of <code>lea</code>.</figcaption>
</figure>

**The front end** knows the language. A *lexer* groups characters into tokens, normally with a finite automaton. A *parser* checks them against the grammar and builds a tree. Textbooks use parser generators, but Clang, GCC, Go, Rust and TypeScript all use hand-written recursive descent, because it gives better error messages and can carry on after a mistake. Name resolution and type checking then decorate the tree. Most of the errors you see are produced here.

**The middle end** knows neither the language nor the machine. It works on an *intermediate representation* (IR) and does most of the optimisation. LLVM's IR serves Clang, Rust, Swift, Julia and others, so one good pass benefits them all.

**The back end** knows the processor. It selects instructions, assigns registers and orders the result.

The theory of the first stage is on [Automata & Formal Languages](../advanced/automata-and-formal-languages/). The rest of this page is about what comes after it.

## Static single assignment

Ask a simple question about a variable `x`: where did this value come from? If `x` is assigned in five places, answering means tracing every path through the function. **Static single assignment** (SSA) form removes the problem by giving every assignment its own name. Then each use has exactly one definition, and "where did it come from" is a pointer lookup.

Loops and branches seem to break the rule, because the value at a join depends on the path taken. SSA adds a notation for that: a **φ (phi) node** selects among values according to the edge along which control arrived.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 400" role="img" aria-label="Control-flow graph of a loop before and after conversion to SSA form">
  <defs><marker id="ah4" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="4" y="18">As written</text>
  <rect class="box" x="44" y="32" width="236" height="72" rx="4"/>
  <text class="t2" x="38" y="50" text-anchor="end">entry</text>
  <text class="tm" x="56" y="53">unit = 4</text>
  <text class="tm" x="56" y="71">s = 0</text>
  <text class="tm" x="56" y="89">i = 0</text>
  <rect class="box" x="44" y="126" width="236" height="36" rx="4"/>
  <text class="t2" x="38" y="144" text-anchor="end">head</text>
  <text class="tm" x="56" y="147">if i &lt; n</text>
  <rect class="box" x="44" y="226" width="236" height="90" rx="4"/>
  <text class="t2" x="38" y="244" text-anchor="end">body</text>
  <text class="tm" x="56" y="247">v = load a[i]</text>
  <text class="tm" x="56" y="265">t = unit * 2</text>
  <text class="tm" x="56" y="283">s = s + v * t</text>
  <text class="tm" x="56" y="301">i = i + 1</text>
  <rect class="box" x="44" y="346" width="236" height="36" rx="4"/>
  <text class="t2" x="38" y="360" text-anchor="end">exit</text>
  <text class="tm" x="56" y="367">return s</text>
  <path class="edge" d="M162 104V125" marker-end="url(#ah4)"/>
  <path class="edge" d="M162 162V225" marker-end="url(#ah4)"/>
  <text class="t2" x="173" y="216">yes</text>
  <path class="edge" d="M162 316v10H304V144H281" marker-end="url(#ah4)"/>
  <path class="edge" d="M44 152H4V372H43" marker-end="url(#ah4)"/>
  <text class="t2" x="10" y="168">no</text>
  <text class="th" x="384" y="18">SSA, after folding constants</text>
  <rect class="box" x="424" y="32" width="236" height="36" rx="4"/>
  <text class="t2" x="418" y="50" text-anchor="end">entry</text>
  <text class="tm" x="436" y="53">(nothing left to do)</text>
  <rect class="hot" x="424" y="126" width="236" height="72" rx="4"/>
  <text class="t2" x="418" y="144" text-anchor="end">head</text>
  <text class="tm" x="436" y="147">i1 = φ(0 entry, i2 body)</text>
  <text class="tm" x="436" y="165">s1 = φ(0 entry, s2 body)</text>
  <text class="tm" x="436" y="183">if i1 &lt; n</text>
  <rect class="box" x="424" y="226" width="236" height="90" rx="4"/>
  <text class="t2" x="418" y="244" text-anchor="end">body</text>
  <text class="tm" x="436" y="247">v1 = load a[i1]</text>
  <text class="tm" x="436" y="265">w1 = v1 &lt;&lt; 3</text>
  <text class="tm" x="436" y="283">s2 = s1 + w1</text>
  <text class="tm" x="436" y="301">i2 = i1 + 1</text>
  <rect class="box" x="424" y="346" width="236" height="36" rx="4"/>
  <text class="t2" x="418" y="360" text-anchor="end">exit</text>
  <text class="tm" x="436" y="367">return s1</text>
  <path class="edge" d="M542 68V125" marker-end="url(#ah4)"/>
  <path class="edge" d="M542 198V225" marker-end="url(#ah4)"/>
  <text class="t2" x="553" y="216">yes</text>
  <path class="edge" d="M542 316v10H684V144H661" marker-end="url(#ah4)"/>
  <path class="edge" d="M424 188H384V372H423" marker-end="url(#ah4)"/>
  <text class="t2" x="390" y="204">no</text>
</svg>
<figcaption>Left: the loop as written, with variables that change. Right: the same loop in SSA form after constant folding. At the loop header two values of each variable meet, so a φ node picks the one belonging to the edge just taken. <code>unit</code> has disappeared: it was always 4.</figcaption>
</figure>

Phi nodes are needed only where definitions from different paths meet. Those points are the *dominance frontier* of each definition, which Cytron and colleagues showed how to compute efficiently in 1991. (Block A *dominates* B if every path from the entry to B goes through A. The frontier of A is where that stops being true.) At the end the compiler replaces each φ with copies on the incoming edges, most of which register allocation then removes.

Almost every optimising compiler uses SSA: LLVM, GCC, Go, HotSpot's C2, V8 and .NET's RyuJIT. With it, several classic optimisations become a few lines each:

- *Constant propagation*: if a definition is a constant, replace every use.
- *Dead code elimination*: if a definition has no uses and no side effects, delete it.
- *Value numbering*: if two definitions apply the same operation to the same operands, keep one.

## A worked optimisation

Here is the function from the figure, with a constant that a person would leave in for readability.

```c
int weigh(const int *a, int n) {
    int unit = 4, s = 0;
    for (int i = 0; i < n; i++)
        s += a[i] * (unit * 2);
    return s;
}
```

Clang without optimisation gives every variable a slot on the stack and reloads it each time. The loop is 15 instructions, with eight loads and two stores per element. At `-O2` the passes run roughly like this:

| Step | What changes | What makes it possible |
|---|---|---|
| Promote memory to registers | `unit`, `s`, `i`, `a`, `n` stop being stack slots and become SSA values | No pointer to them escapes |
| Propagate and fold constants | `unit * 2` becomes `8` | `unit` has one definition, a constant |
| Strength reduction | `a[i] * 8` becomes `a[i] << 3` | 8 is a power of two |
| Loop inversion | The test moves to the bottom, saving a jump per pass | One check before the loop covers `n <= 0` |
| Widen the induction variable | `i` becomes 64-bit; the sign extension of the index disappears | Signed overflow is undefined, so `i` cannot wrap |
| Select instructions | Shift and add merge into one `lea` | x86 addresses can scale by 8 |

What is left is five instructions and one load per element:

```nasm
.loop:
    mov  esi, dword ptr [rdi + 4*rdx]   ; v = a[i]
    lea  eax, [rax + 8*rsi]             ; s = s + v * 8
    add  rdx, 1                         ; i = i + 1
    cmp  rcx, rdx
    jne  .loop
```

(Clang 12, with vectorisation and unrolling switched off so that the scalar loop is visible. By default it goes on to process several elements per instruction with SIMD.)

No single step was clever. Each one exposed the next, which is why compilers run dozens of passes, some of them several times, and why their order matters.

### What compilers do well, and what stops them

**Inlining is the key that opens the rest.** Within one function the optimiser sees everything; at a call it must assume the worst. Copying a small callee into its caller lets constants flow in and dead branches fall away. Virtual calls, function pointers and separately compiled libraries block it. Link-time optimisation, profile feedback and JIT compilation are largely ways to win it back.

**Compilers can change algorithms, a little.** Given a loop that adds `0 + 1 + ... + (n-1)`, Clang emits no loop at all, only a multiplication and a shift for $n(n-1)/2$. It will not replace your quadratic search with a hash table.

**Aliasing is the usual obstacle.** If two pointers might refer to the same memory, a write through one invalidates everything known about the other. That is why `restrict` exists in C, and why Rust's exclusive references help the optimiser as well as the programmer.

**Floating point is left alone.** Addition of floats is not associative, so summing in a different order, as vectorising requires, may change the result. The compiler refuses unless you permit it with a flag such as `-ffast-math`.

> **Undefined behaviour is an assumption, and the optimiser uses it.** Signed overflow is undefined in C, so Clang compiles `int above(int x) { return x + 1 > x; }` to "return 1". An overflow check written this way is deleted. Use `__builtin_add_overflow`, C23's `ckd_add`, or test before adding.
{: .warning }

## Code generation

Three problems remain, and they interact.

- **Instruction selection** covers the IR with the target's instructions, as tiles cover a shape. The `lea` above covers a shift and an addition with one tile.
- **Register allocation** fits unlimited SSA values into a fixed set of registers: 16 general-purpose ones on x86-64, 31 on 64-bit Arm. Two values that are live at the same time interfere and need different registers, which makes this a graph-colouring problem. When there are too many, some values are *spilled* to the stack. Ahead-of-time compilers spend effort here. JITs often prefer a *linear scan*, which is faster and nearly as good.
- **Scheduling** orders instructions so that they do not wait for each other. Out-of-order processors do much of this themselves, so it matters most on small in-order cores.

[CPU Profiling & Tuning](../optimization/cpu-optimization.html) covers how the hardware then runs the result.

## Interpreters and JIT compilers

Compiling ahead of time is hard for JavaScript or Python, because the source does not say what `a + b` means. It could be integer addition, float addition, string concatenation or a user-defined method. The answer is known only when the code runs, so that is when to compile.

Compilation takes time, though, and most code runs only a few times. Runtimes resolve this with **tiers**: start every function in an interpreter, count how often it runs, and promote the hot ones to compilers that take longer and produce better code.

<figure class="fig">
<svg viewBox="0 0 720 190" role="img" aria-label="Nanoseconds per array element for one JavaScript loop at each V8 tier">
  <text class="th" x="4" y="25">Ignition</text>
  <text class="t2" x="4" y="41">bytecode interpreter</text>
  <rect class="w1" x="180" y="12" width="453" height="28" rx="2"/>
  <text x="641" y="31">15.1 ns</text>
  <text class="th" x="4" y="69">Sparkplug</text>
  <text class="t2" x="4" y="85">baseline, no optimisation</text>
  <rect class="w1" x="180" y="56" width="348" height="28" rx="2"/>
  <text x="536" y="75">11.6 ns</text>
  <text class="th" x="4" y="113">Maglev</text>
  <text class="t2" x="4" y="129">quick optimiser</text>
  <rect class="w1" x="180" y="100" width="24.9" height="28" rx="2"/>
  <text x="212.9" y="119">0.83 ns</text>
  <text class="th" x="4" y="157">TurboFan</text>
  <text class="t2" x="4" y="173">full optimiser</text>
  <rect class="w1" x="180" y="144" width="10.5" height="28" rx="2"/>
  <text x="198.5" y="163">0.35 ns</text>
  <path class="axis" d="M180 4V184"/>
</svg>
<figcaption>The same loop, <code>s = (s + a[i] * 3) | 0</code> over 1,000 small integers, held at each tier with V8 flags. Best of repeated runs, Node 25.5 (V8 14.1), Ryzen 9 7950X3D. One small loop shows the shape of the ladder, not a general ratio.</figcaption>
</figure>

| Runtime | Start | Middle | Top |
|---|---|---|---|
| V8 (Chrome, Node) | Ignition interpreter | Sparkplug baseline, Maglev | TurboFan |
| JavaScriptCore (Safari) | LLInt interpreter | Baseline, DFG | FTL |
| HotSpot (Java) | Bytecode interpreter | C1 | C2 |
| .NET | Precompiled code, or tier 0: quick JIT | Instrumented tier | Tier 1, using the profile |
| CPython 3.15 | Interpreter that specialises its own bytecodes | | Experimental JIT, off by default |

A function already inside a long loop cannot wait for its next call to be promoted. **On-stack replacement** swaps the running frame for an optimised one in the middle of the loop.

### Speculation and deoptimisation

The real power of a JIT is that it can bet. The interpreter records what it sees at each operation: at this `+`, always small integers; at this property access, always objects of one shape. The optimising compiler then emits code for that case alone, protected by a cheap **guard**:

```text
function add(a, b) { return a + b; }     after thousands of integer calls:

    if a is not a small integer: deoptimise
    if b is not a small integer: deoptimise
    r = a + b                    (one machine instruction)
    if overflow: deoptimise
    return r
```

If a guard fails, **deoptimisation** rebuilds the interpreter's frame from the optimised one and continues in the slow tier. The function may be compiled again later with a wider assumption. This yields practical advice: keep a hot function's argument types stable, build objects with the same fields in the same order, and do not mix integers, floats and strings in one array.

The same mechanism lets HotSpot inline a virtual call. If only one class implementing the interface has been loaded, it assumes there will never be another, and deoptimises if one arrives. An ahead-of-time compiler cannot make that bet.

### Python's version

CPython has moved in the same direction in steps. Since 3.11 the interpreter rewrites hot bytecodes into specialised forms, such as an integer-only add. The JIT, first included in 3.13, joins pre-compiled machine-code templates end to end, a technique called *copy and patch* that makes compilation very cheap. In 3.15 it is still experimental. The [release notes](https://docs.python.org/3/whatsnew/3.15.html) report geometric-mean gains of 7-8% on x86-64 Linux and 11-12% on Apple silicon, with individual benchmarks from 15% slower to more than twice as fast.

### Ahead of time or just in time

| | Ahead of time | Just in time |
|---|---|---|
| Start-up | Immediate | Slow until warm |
| Peak speed | High; profile-guided builds narrow the gap | High; adapts to real types and the real CPU |
| Memory | Program only | Plus compiler, profiles and several versions of the code |
| Dynamic loading, reflection | Restricted or declared in advance | Natural |
| Platform limits | None | Needs permission to create executable memory, which iOS gives only to browser engines |

GraalVM Native Image and .NET Native AOT move managed languages into the first column. They suit command-line tools, serverless functions and small containers.

## Garbage collection

A tracing collector does not look for garbage. It looks for what is *alive*, starting from the **roots** (stacks, registers, globals) and following references. Everything not reached is free. Two families differ in what they do next.

**Mark-sweep** marks live objects where they are, then walks the heap and puts the unmarked ones on a free list. Nothing moves, so no pointer needs updating, but the free space ends up in fragments.

**Copying** moves live objects into an empty region as it finds them, leaving a forwarding address behind so that later references can be corrected. Free space is then one block, allocation is just advancing a pointer, and dead objects cost nothing at all. The price is a second region kept empty.

Step through both on the same heap.

{% include lab.html id="garbage-collector" title="Two garbage collectors on one heap" caption="Run Mark-sweep to the end, then Copying, and compare the largest free block and the number of visits. E and G point at each other but no root reaches them, so tracing frees both; pure reference counting would leak them. Switch off root r1 and see how much less work copying does." %}

At the end of mark-sweep there are 19 free words but no room for an object of 6. This is fragmentation. Real mark-sweep collectors reduce it by allocating each size class from its own pages, as Go does, or by compacting now and then.

### What collection costs

The cost depends on how full the heap is, more than on anything else.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Tracing work per byte allocated against heap size, for marking and for copying">
  <path class="grid" d="M60 270.0H700"/>
  <text class="t2" x="52" y="274" text-anchor="end">0</text>
  <path class="grid" d="M60 220.8H700"/>
  <text class="t2" x="52" y="224.8" text-anchor="end">0.5</text>
  <path class="grid" d="M60 171.6H700"/>
  <text class="t2" x="52" y="175.6" text-anchor="end">1</text>
  <path class="grid" d="M60 122.4H700"/>
  <text class="t2" x="52" y="126.4" text-anchor="end">1.5</text>
  <path class="grid" d="M60 73.2H700"/>
  <text class="t2" x="52" y="77.2" text-anchor="end">2</text>
  <path class="grid" d="M60 24.0H700"/>
  <text class="t2" x="52" y="28" text-anchor="end">2.5</text>
  <path class="axis" d="M60.0 270v5"/>
  <text class="t2" x="60" y="290" text-anchor="middle">1×</text>
  <path class="axis" d="M151.4 270v5"/>
  <text class="t2" x="151.429" y="290" text-anchor="middle">2×</text>
  <path class="axis" d="M242.9 270v5"/>
  <text class="t2" x="242.857" y="290" text-anchor="middle">3×</text>
  <path class="axis" d="M334.3 270v5"/>
  <text class="t2" x="334.286" y="290" text-anchor="middle">4×</text>
  <path class="axis" d="M425.7 270v5"/>
  <text class="t2" x="425.714" y="290" text-anchor="middle">5×</text>
  <path class="axis" d="M517.1 270v5"/>
  <text class="t2" x="517.143" y="290" text-anchor="middle">6×</text>
  <path class="axis" d="M608.6 270v5"/>
  <text class="t2" x="608.571" y="290" text-anchor="middle">7×</text>
  <path class="axis" d="M700.0 270v5"/>
  <text class="t2" x="700" y="290" text-anchor="middle">8×</text>
  <path class="axis" d="M60 24V270H700"/>
  <text class="t2" x="380" y="312" text-anchor="middle">heap size as a multiple of live data (H / L)</text>
  <text class="t2" x="60" y="14">bytes traced per byte allocated</text>
  <path class="s1" d="M96.6 24.0L96.7 25.1L97.2 28.4L98.1 33.7L99.3 40.8L100.8 49.3L102.6 58.8L104.8 69.1L107.3 79.8L110.1 90.6L113.3 101.3L116.9 111.8L120.7 121.8L124.9 131.4L129.4 140.4L134.3 148.9L139.5 156.8L145.0 164.2L150.9 171.0L157.1 177.3L163.6 183.2L170.5 188.6L177.7 193.6L185.2 198.2L193.1 202.4L201.3 206.3L209.9 210.0L218.8 213.3L228.0 216.4L237.5 219.3L247.4 222.0L257.7 224.5L268.2 226.8L279.1 228.9L290.3 230.9L301.9 232.8L313.8 234.6L326.0 236.2L338.6 237.7L351.5 239.1L364.8 240.5L378.3 241.7L392.3 242.9L406.5 244.0L421.1 245.1L436.0 246.1L451.3 247.0L466.8 247.9L482.8 248.7L499.0 249.5L515.6 250.3L532.5 251.0L549.8 251.6L567.4 252.3L585.3 252.9L603.6 253.5L622.2 254.0L641.2 254.5L660.4 255.0L680.1 255.5L700.0 255.9"/>
  <path class="s2" d="M224.6 24.0L224.7 24.4L225.1 25.8L225.8 27.9L226.7 30.9L227.9 34.6L229.3 39.0L231.0 44.0L233.0 49.5L235.3 55.4L237.8 61.6L240.6 68.1L243.6 74.8L246.9 81.5L250.5 88.3L254.3 95.1L258.4 101.8L262.7 108.3L267.4 114.8L272.2 121.1L277.4 127.2L282.8 133.0L288.5 138.7L294.4 144.2L300.6 149.4L307.1 154.4L313.8 159.2L320.8 163.8L328.1 168.2L335.6 172.3L343.4 176.3L351.5 180.1L359.8 183.7L368.4 187.1L377.2 190.3L386.3 193.4L395.7 196.3L405.4 199.1L415.3 201.8L425.4 204.3L435.9 206.7L446.6 209.0L457.5 211.2L468.8 213.3L480.2 215.3L492.0 217.2L504.0 219.0L516.3 220.7L528.8 222.3L541.7 223.9L554.7 225.4L568.1 226.8L581.7 228.2L595.5 229.5L609.7 230.7L624.1 231.9L638.7 233.1L653.6 234.2L668.8 235.2L684.3 236.2L700.0 237.2"/>
  <circle class="f2" cx="334.286" cy="171.6" r="5"/>
  <text x="344.286" y="165.6">copying at 4×: 1.0</text>
  <circle class="f1" cx="334.286" cy="237.2" r="5"/>
  <text x="332.286" y="259.2" text-anchor="middle">marking at 4×: 0.33</text>
  <text class="th" x="243.714" y="57.52">copying</text>
  <text class="th" x="115.714" y="77.2">marking</text>
</svg>
<figcaption>Bytes traced per byte allocated, if every collection finds the same amount of live data L in a heap of size H. Marking frees H − L each time, so the cost is L/(H − L). A copying collector can fill only half the heap, so it is L/(H/2 − L). Both curves are steep near the left: a heap that is almost full makes any collector slow.</figcaption>
</figure>

Suppose 100 MB is live. In a 200 MB heap, marking traces 100 MB to win back 100 MB: one byte traced per byte allocated. In an 800 MB heap the same tracing wins back 700 MB, seven times cheaper. Memory buys time. When a managed program spends 30% of its CPU on collection, a larger heap or a lower allocation rate will usually do more than a different algorithm.

### Generations

Most objects die young: temporary strings, iterators, request-scoped data. **Generational** collectors use this by giving new objects a small nursery and collecting it often, by copying. If 95% of it is dead, only the remaining 5% costs anything.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="A generational heap with a nursery, survivor spaces, an old generation and a remembered set">
  <defs><marker id="ah7" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="10" y="20">Young generation</text>
  <text class="th" x="392" y="20">Old generation</text>
  <rect class="box" x="10" y="32" width="220" height="84" rx="4"/>
  <text class="t2" x="20" y="50">nursery: new objects, bump-allocated</text>
  <rect class="box" x="238" y="32" width="64" height="84" rx="4"/>
  <text class="t2" x="270" y="50" text-anchor="middle">survivors</text>
  <rect class="box" x="392" y="32" width="318" height="84" rx="4"/>
  <text class="t2" x="402" y="50">collected rarely, by marking</text>
  <rect class="box dash" x="18" y="62" width="20" height="26" rx="2"/>
  <rect class="box dash" x="43" y="62" width="20" height="26" rx="2"/>
  <rect class="w1" x="68" y="62" width="20" height="26" rx="2"/>
  <rect class="box dash" x="93" y="62" width="20" height="26" rx="2"/>
  <rect class="box dash" x="118" y="62" width="20" height="26" rx="2"/>
  <rect class="w1" x="143" y="62" width="20" height="26" rx="2"/>
  <rect class="box dash" x="168" y="62" width="20" height="26" rx="2"/>
  <rect class="box dash" x="193" y="62" width="20" height="26" rx="2"/>
  <rect class="w1" x="252" y="62" width="20" height="26" rx="2"/>
  <rect class="w3" x="404" y="62" width="44" height="26" rx="2"/>
  <rect class="w3" x="456" y="62" width="28" height="26" rx="2"/>
  <rect class="w3" x="494" y="62" width="60" height="26" rx="2"/>
  <rect class="w3" x="566" y="62" width="30" height="26" rx="2"/>
  <rect class="w3" x="612" y="62" width="52" height="26" rx="2"/>
  <path class="edge" d="M80 88C110 112 220 112 258 90" marker-end="url(#ah7)"/>
  <path class="edge" d="M272 75H403" marker-end="url(#ah7)"/>
  <text class="t2" x="347" y="68" text-anchor="middle">promote</text>
  <path class="s2" d="M532 88C514 160 170 160 154 90" marker-end="url(#ah7)"/>
  <text class="t2" x="330" y="162" text-anchor="middle">old object points at a young one</text>
  <rect class="box" x="392" y="182" width="318" height="30" rx="0"/>
  <rect class="box" x="392" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="418.5" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="445" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="471.5" y="182" width="26.5" height="30" rx="0"/>
  <rect class="w2" x="498" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="524.5" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="551" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="577.5" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="604" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="630.5" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="657" y="182" width="26.5" height="30" rx="0"/>
  <rect class="box" x="683.5" y="182" width="26.5" height="30" rx="0"/>
  <text class="t2" x="392" y="232">card table: one mark per block of the old generation</text>
  <path class="edge dash" d="M511 88V181"/>
  <rect class="hot" x="10" y="182" width="150" height="30" rx="4"/>
  <text class="t2" x="85" y="202" text-anchor="middle">roots: stacks, globals</text>
  <path class="edge" d="M66 182C60 150 66 110 74 90" marker-end="url(#ah7)"/>
</svg>
<figcaption>A minor collection traces only from the roots and the remembered set, and copies survivors out of the nursery. The one pointer from old to young would be missed without the write barrier that recorded it.</figcaption>
</figure>

The complication is an old object that points at a young one. The compiler therefore emits a **write barrier** with each reference store, a couple of instructions that record the location in a *card table* or remembered set. A minor collection treats those entries as extra roots.

This changes the usual intuition. Short-lived garbage is nearly free. The expensive objects are those that live just long enough to be promoted and then die, and large caches of medium-lived data are the classic case.

### Collecting while the program runs

Stopping the program for the whole trace is simple, but the pause grows with the live data. Concurrent collectors trace while the program runs, which creates a race between the two.

<figure class="fig">
<svg viewBox="0 0 720 222" role="img" aria-label="How a concurrent marker can miss a live object">
  <defs><marker id="ah8" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="2" y="46" width="228" height="168" rx="4"/>
  <text class="th" x="4" y="18">1. Marker has scanned A</text>
  <text class="t2" x="4" y="37">B is next</text>
  <circle class="f1" cx="60" cy="90" r="20"/>
  <text class="th inv" x="60" y="95" text-anchor="middle">A</text>
  <circle class="w2" cx="172" cy="90" r="20"/>
  <text class="th" x="172" y="95" text-anchor="middle">B</text>
  <circle class="box" cx="116" cy="170" r="20"/>
  <text class="th" x="116" y="175" text-anchor="middle">C</text>
  <path class="edge" d="M160 107L130 154" marker-end="url(#ah8)"/>
  <rect class="box" x="246" y="46" width="228" height="168" rx="4"/>
  <text class="th" x="248" y="18">2. Program runs</text>
  <text class="tm" x="248" y="37">A.f = C;  B.f = null</text>
  <circle class="f1" cx="304" cy="90" r="20"/>
  <text class="th inv" x="304" y="95" text-anchor="middle">A</text>
  <circle class="w2" cx="416" cy="90" r="20"/>
  <text class="th" x="416" y="95" text-anchor="middle">B</text>
  <circle class="box" cx="360" cy="170" r="20"/>
  <text class="th" x="360" y="175" text-anchor="middle">C</text>
  <path class="s1" d="M316 107L346 154" marker-end="url(#ah8)"/>
  <rect class="box" x="490" y="46" width="228" height="168" rx="4"/>
  <text class="th" x="492" y="18">3. Marker scans B</text>
  <text class="t2" x="492" y="37">finds nothing; C is lost</text>
  <circle class="f1" cx="548" cy="90" r="20"/>
  <text class="th inv" x="548" y="95" text-anchor="middle">A</text>
  <circle class="f1" cx="660" cy="90" r="20"/>
  <text class="th inv" x="660" y="95" text-anchor="middle">B</text>
  <circle class="box" cx="604" cy="170" r="20"/>
  <text class="th" x="604" y="175" text-anchor="middle">C</text>
  <path class="s1" d="M560 107L590 154" marker-end="url(#ah8)"/>
  <text class="t2" x="60" y="126" text-anchor="middle">black</text>
  <text class="t2" x="190" y="126" text-anchor="middle">grey</text>
  <text class="t2" x="116" y="206" text-anchor="middle">white</text>
</svg>
<figcaption>While the collector is between steps, the program moves the only pointer to C from an unscanned object to a scanned one. The collector never returns to A, so C stays white and would be freed while in use.</figcaption>
</figure>

The colours are the standard vocabulary: *white* is not yet reached, *grey* is reached but not scanned, *black* is scanned. An object is lost only if a black object comes to point at a white one **and** every path to the white object from a grey one is removed. Breaking either condition is enough, and a barrier in the compiled code does so. An *insertion* barrier (Dijkstra) shades the new target when a pointer is stored. A *deletion* or snapshot barrier (Yuasa) shades the old target when a pointer is overwritten. Go combines the two.

Moving objects concurrently is harder, because the program may hold the old address. ZGC adds a **load barrier**: each time a reference is read from the heap, a quick check of bits in the pointer decides whether it must first be corrected.

### Collectors in production

| Collector | Design | Suits |
|---|---|---|
| HotSpot Parallel | Generational, moving, stops the program, uses all cores | Batch jobs: best throughput |
| HotSpot G1 | Heap split into regions; concurrent marking; pauses copy the regions with most garbage first | The default; aims at a pause target (200 ms unless set) |
| HotSpot ZGC | Concurrent marking and moving, generational | Large heaps and strict latency; pauses below 1 ms whatever the heap size |
| .NET | Three generations and a large-object heap; background marking of the oldest | Workstation and server variants |
| Go | Concurrent mark-sweep; does not move objects; not generational | Low latency with one main knob, `GOGC` |
| V8 | Parallel copying nursery; concurrent marking and sweeping of the old space | Many small, short-lived heaps |
| OCaml 5 | Copying nursery per domain; mostly concurrent mark-sweep above it | Functional code that allocates heavily |
| CPython | Reference counts, plus a generational collector for cycles only | Prompt release |

Two notes on dates. G1 became the default in every environment with JDK 27; before that, HotSpot chose Serial on machines with fewer than two processors or little memory. CPython 3.14.0 introduced an incremental cycle collector and withdrew it in 3.14.5 after reports of memory pressure, so 3.15 uses the older generational design.

> **Three numbers compete: throughput, pause time and memory.** A collector can be good at two. Decide which one your program can give up, then tune.
{: .key }

A collector handles memory, and only memory. Files, sockets and locks need deterministic release: `with` in Python, `using` in C#, try-with-resources in Java, `defer` in Go. A growing map that is still reachable is also a leak that no collector can see.

## WebAssembly

WebAssembly (Wasm) is a compilation target that is not a real processor. It is a compact bytecode for a **stack machine**, designed to be validated in one pass, compiled quickly to native code, and confined. This is a sum over an `int` array, as emitted by Clang and shown in the text format:

```wasm
(func (export "sum") (param $a i32) (param $n i32) (result i32)
  (local $s i32)
  (block $done
    (br_if $done (i32.lt_s (local.get $n) (i32.const 1)))
    (loop $next
      (local.set $s (i32.add (i32.load (local.get $a)) (local.get $s)))
      (local.set $a (i32.add (local.get $a) (i32.const 4)))
      (br_if $next
        (local.tee $n (i32.add (local.get $n) (i32.const -1))))))
  (local.get $s))
```

Three design choices deserve attention.

- **Structured control flow.** There is no arbitrary jump. A branch can only leave a `block` or repeat a `loop`, which makes validation a single linear pass.
- **Linear memory.** A pointer is an offset into one resizable byte array, and access is bounds-checked, usually by reserving address space so that the hardware does the checking. A module cannot touch the host's memory. It *can* corrupt its own, so a buffer overflow in C remains a bug inside the sandbox.
- **No ambient authority.** A module can call only the functions it is given as imports. It has no files, network or clock by default.

[WebAssembly 3.0](https://webassembly.org/news/2025-09-17-wasm-3.0/) became the standard in September 2025. It added garbage-collected types, so that Kotlin, Dart or OCaml can use the host's collector instead of shipping one, along with 64-bit memories, multiple memories, tail calls and exception handling. Threads are widely implemented but, as of December 2026, still at phase 4 of 5 in the standards process, and stack switching for coroutines is at phase 3.

Outside the browser, **WASI** defines system interfaces and the **component model** lets modules written in different languages exchange typed values. WASI 0.3, ratified in June 2026, added native async. The appeal is a sandbox that starts far faster than a container, used for plug-ins, edge functions and untrusted extensions. The limits are toolchain support that varies by language, threads that are still being settled in components, and a cost for every value copied across the boundary.

## See also

- [Languages & Runtimes](./): how these mechanisms divide the languages
- [Concurrency & Memory Models](concurrency.html): what compilers and processors may reorder between threads
- [CPU Profiling & Tuning](../optimization/cpu-optimization.html): caches, branch prediction and SIMD
- [Memory](../optimization/memory-optimization.html): allocators, fragmentation and data layout
- [Automata & Formal Languages](../advanced/automata-and-formal-languages/): grammars, and why no tool can decide every question about a program
