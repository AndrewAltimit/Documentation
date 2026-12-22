---
layout: docs
title: "Languages & Runtimes"
description: "What choosing a programming language decides: who frees memory, when types are checked, how code is executed and how concurrent work is expressed."
permalink: /docs/languages/
---

Syntax is the part of a language you notice first and the part that matters least after a month. What stays with a project is a set of commitments: who frees memory, which mistakes are caught before the program runs, what sits between the source and the processor, and how two things happen at once. This page compares the mainstream languages on those four, fairly, so that a choice can be made on purpose. [Compilers & Runtimes](compilers-and-runtimes.html) and [Concurrency & Memory Models](concurrency.html) then explain how the machinery works.

## Four decisions

<figure class="fig fig--wide">
<svg viewBox="0 0 720 372" role="img" aria-label="Grid placing languages by memory management and by execution model">
  <text class="th" x="184" y="20" text-anchor="middle">Manual</text>
  <text class="t2" x="184" y="38" text-anchor="middle">you call free</text>
  <text class="th" x="336" y="20" text-anchor="middle">Scope and ownership</text>
  <text class="t2" x="336" y="38" text-anchor="middle">freed at a known point</text>
  <text class="th" x="488" y="20" text-anchor="middle">Reference counts</text>
  <text class="t2" x="488" y="38" text-anchor="middle">freed at count zero</text>
  <text class="th" x="640" y="20" text-anchor="middle">Tracing collector</text>
  <text class="t2" x="640" y="38" text-anchor="middle">freed some time later</text>
  <text class="th" x="4" y="115">Native code,</text>
  <text class="t2" x="4" y="133">ahead of time</text>
  <rect class="box" x="112" y="50" width="146" height="136" rx="4"/>
  <rect class="box" x="264" y="50" width="146" height="136" rx="4"/>
  <rect class="box" x="416" y="50" width="146" height="136" rx="4"/>
  <rect class="box" x="568" y="50" width="146" height="136" rx="4"/>
  <text class="th" x="4" y="243">Bytecode and</text>
  <text class="t2" x="4" y="261">a JIT compiler</text>
  <rect class="box" x="112" y="194" width="146" height="104" rx="4"/>
  <rect class="box" x="264" y="194" width="146" height="104" rx="4"/>
  <rect class="box" x="416" y="194" width="146" height="104" rx="4"/>
  <rect class="box" x="568" y="194" width="146" height="104" rx="4"/>
  <text class="th" x="4" y="332">Bytecode,</text>
  <text class="t2" x="4" y="350">interpreted</text>
  <rect class="box" x="112" y="306" width="146" height="58" rx="4"/>
  <rect class="box" x="264" y="306" width="146" height="58" rx="4"/>
  <rect class="box" x="416" y="306" width="146" height="58" rx="4"/>
  <rect class="box" x="568" y="306" width="146" height="58" rx="4"/>
  <rect class="w1" x="122" y="62" width="62" height="28" rx="14"/>
  <text x="153" y="81" text-anchor="middle">C</text>
  <rect class="w1" x="192" y="62" width="62" height="28" rx="14"/>
  <text x="223" y="81" text-anchor="middle">Zig</text>
  <rect class="w1" x="274" y="62" width="62" height="28" rx="14"/>
  <text x="305" y="81" text-anchor="middle">Rust</text>
  <rect class="w1" x="344" y="62" width="62" height="28" rx="14"/>
  <text x="375" y="81" text-anchor="middle">C++</text>
  <rect class="w1" x="426" y="62" width="62" height="28" rx="14"/>
  <text x="457" y="81" text-anchor="middle">Swift</text>
  <rect class="w1" x="578" y="62" width="62" height="28" rx="14"/>
  <text x="609" y="81" text-anchor="middle">Go</text>
  <rect class="w1" x="648" y="62" width="60" height="28" rx="14"/>
  <text x="678" y="81" text-anchor="middle">OCaml</text>
  <rect class="w1" x="578" y="100" width="76" height="28" rx="14"/>
  <text x="616" y="119" text-anchor="middle">Haskell</text>
  <rect class="w1" x="578" y="206" width="60" height="28" rx="14"/>
  <text x="608" y="225" text-anchor="middle">Java</text>
  <rect class="w1" x="646" y="206" width="62" height="28" rx="14"/>
  <text x="677" y="225" text-anchor="middle">Kotlin</text>
  <rect class="w1" x="578" y="240" width="46" height="28" rx="14"/>
  <text x="601" y="259" text-anchor="middle">C#</text>
  <rect class="w2 dash" x="630" y="240" width="78" height="28" rx="14"/>
  <text x="669" y="259" text-anchor="middle">JS / TS</text>
  <rect class="w2 dash" x="426" y="321" width="72" height="28" rx="14"/>
  <text x="462" y="340" text-anchor="middle">Python</text>
  <text class="t2" x="578" y="288"></text>
  <text class="t2" x="578" y="152">Also native: Java and</text>
  <text class="t2" x="578" y="168">C# with an AOT build</text>
  <text class="t2" x="274" y="112">C++ also allows</text>
  <text class="t2" x="274" y="128">manual; Rust needs</text>
  <text class="t2" x="274" y="144">unsafe to do so</text>
  <text class="t2" x="506" y="332">plus a</text>
  <text class="t2" x="506" y="348">cycle GC</text>
</svg>
<figcaption>The four memory strategies across, the three usual ways of running code down. A dashed outline marks languages that check types at run time. TypeScript sits with JavaScript because its types are erased before execution. Most of the grid is empty: garbage collection and a virtual machine tend to arrive together, and so do native code and manual or compiler-checked freeing.</figcaption>
</figure>

### Who frees memory

Every program that allocates must decide when an object is dead. There are four answers in wide use.

- **The programmer decides** (C, Zig). Nothing is hidden and nothing is wasted, and a mistake is a leak, a double free or a use after free. Zig reduces the risk with `defer`, explicit allocators and a checking allocator for debug builds, but does not prove the absence of errors.
- **Scope decides** (C++, Rust). A value is destroyed when its owner goes out of scope, and ownership can be moved. In C++ this is a convention the compiler assists. In Rust it is a rule: the borrow checker rejects a program in which a reference could outlive what it points at, or in which one reference can write while another is alive.
- **A count decides** (Swift, and CPython's first line of defence). Each object records how many references it has and is freed when the count reaches zero. Freeing is prompt and spread out, every copy of a reference costs a memory write, and cycles are never freed without extra help.
- **A tracing collector decides** (Java, Kotlin, C#, Go, JavaScript, Haskell, OCaml). Periodically the runtime finds everything reachable and reclaims the rest. Allocation is cheap and cycles are no problem. The price is extra memory, some CPU, and pauses that range from well under a millisecond to much longer, depending on the collector.

The security consequence is large. Google reported that memory-safety bugs fell from 76% of Android's vulnerabilities in 2019 to below 20% in 2025, as new code moved to Rust, Kotlin and Java ([Google, November 2025](https://blog.google/security/rust-in-android-move-fast-fix-things/)). Every language in the grid except C, C++ and Zig is memory-safe by default (in Go, provided there are no data races), and each has some escape hatch, such as `unsafe` or a foreign function call.

### When types are checked

A static checker proves some properties of every run before the first one. A dynamic language checks each operation as it happens. Three distinctions matter more in practice than "static or dynamic":

- **Can the type system be trusted?** In Rust, Java, Go, Haskell and OCaml a value of static type `T` really is a `T`, apart from explicit escapes. TypeScript is unsound by design: its types are erased, array indexing is assumed to succeed by default, and data from the network is whatever it is. Python's annotations are likewise not enforced at run time.
- **Is absence in the type?** Rust, Haskell, OCaml, Kotlin and Swift make "might be missing" a distinct type that must be unpacked. TypeScript with `strict` and C# with nullable reference types do so by static analysis. In Java and Go any reference or pointer may be null.
- **Can alternatives be exhaustive?** With sum types the compiler reports every `match` that a new case has broken. Rust, Haskell, OCaml, Swift and Kotlin (sealed classes) have long had this, Java added it with sealed types and pattern `switch`, and C# 15 added `union` types in November 2026.

[Category & Type Theory](../advanced/category-and-type-theory/) covers the theory behind these systems.

### What executes the code

A native compiler does all its work before shipping. The program starts at full speed, needs no runtime installed, and is tuned for an assumed processor and assumed inputs. A just-in-time compiler starts slowly in an interpreter, watches what the program does, and compiles the hot parts for the actual machine and the actual types. A plain interpreter does neither and leans on libraries written in C, C++ or Rust.

This is a property of the implementation and not of the language. Java and C# can be compiled ahead of time with GraalVM Native Image and .NET Native AOT, PyPy has a JIT for Python, and CPython 3.15 ships an experimental one. The defaults still shape each ecosystem: command-line tools and serverless functions care about start-up, while a server that runs for weeks does not.

### How concurrent work is expressed

| Model | Languages | What it is good at | What to watch |
|---|---|---|---|
| OS threads and locks | C, C++, Rust, Java, C# | Using all cores on CPU-bound work | Data races, except in safe Rust; a stack per thread |
| Lightweight threads on a scheduler | Go, Java (virtual threads, since 21), Haskell, Erlang | Very many blocking tasks in ordinary code | Shared memory is still shared |
| `async`/`await` | JavaScript, Python, C#, Rust, Swift, Kotlin | Many waiting tasks on few threads | One blocking call stalls its thread; async spreads through signatures |
| Isolated workers and messages | Erlang, JavaScript workers, Python `multiprocessing` | Fault isolation, no data races by construction | Copying; bottleneck mailboxes |

Two languages stand out. Rust makes a data race a compile error. JavaScript avoids most of them by giving each worker its own heap, with `SharedArrayBuffer` as the explicit exception.

## The languages side by side

Each has a home ground where it is the default for good reasons, and each asks for something in return.

| Language | Home ground | What you get | What you pay |
|---|---|---|---|
| **C** | Kernels, firmware, the shared binary interface | Runs everywhere; every language can call it | No memory safety; few abstractions |
| **C++** | Game engines, browsers, HPC, trading | Zero-overhead abstraction; deep libraries | Size and history; undefined behaviour; slow builds |
| **Rust** | Systems code, infrastructure, safe native libraries | Memory and thread safety without a collector | Learning curve; designs with cyclic ownership are awkward; slow builds |
| **Zig** | Small native programs, C interop, cross-compiling | Simplicity, `comptime`, no hidden allocation | Before 1.0, with breaking releases; safety is by checks |
| **Go** | Network services, cloud tooling | Fast builds, one obvious style, cheap goroutines | Plain type system; nil; verbose error handling |
| **Java / Kotlin** | Large back ends, data platforms, Android | Mature JITs and collectors, excellent profiling | Warm-up; memory footprint |
| **C#** | Back ends, Windows, Unity | Value types and spans alongside a managed heap | Several generations of idiom to know |
| **Python** | Data, machine learning, scripting, glue | Shortest path to a working result; the libraries | Slow loops; packaging; types are optional |
| **JavaScript / TypeScript** | Anything in a browser, web back ends | One language on both sides; fast JITs | One thread per heap; dependency sprawl; unsound types |
| **Haskell** | Compilers, finance, research | Effects tracked in types; laziness; strong inference | Hard-to-predict space use; small pool of users |
| **OCaml** | Compilers, provers, finance | Strong inference with predictable performance; quick compiles | Smaller library ecosystem |

"Zero-overhead" deserves a footnote. It means that you do not pay at run time for features you do not use, and could not write the ones you do use much better by hand. It says nothing about compile time, code size or the effort of reading the result.

## Where memory layout shows

Performance differences between languages are often explained by "compiled against interpreted". For data-heavy code, layout matters as much. Take an array of points, each two 64-bit floats, which is 16 bytes of information.

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Bytes used per element by an array of two-field points in three languages">
  <text class="th" x="8" y="20">C, Rust, Go, Zig: 16 bytes</text>
  <rect class="w1" x="8" y="30" width="49.6" height="34" rx="0"/>
  <text class="t2" x="32.8" y="52" text-anchor="middle">x</text>
  <rect class="w1" x="57.6" y="30" width="49.6" height="34" rx="0"/>
  <text class="t2" x="82.4" y="52" text-anchor="middle">y</text>
  <text class="t2" x="119.2" y="52">inline in the array; the next point starts here</text>
  <text class="th" x="8" y="98">Java: 28 bytes</text>
  <rect class="w4" x="8" y="108" width="24.8" height="34" rx="0"/>
  <text class="t2" x="20.4" y="130" text-anchor="middle">ref</text>
  <rect class="w2" x="32.8" y="108" width="49.6" height="34" rx="0"/>
  <text class="t2" x="57.6" y="130" text-anchor="middle">header</text>
  <rect class="w1" x="82.4" y="108" width="49.6" height="34" rx="0"/>
  <text class="t2" x="107.2" y="130" text-anchor="middle">x</text>
  <rect class="w1" x="132" y="108" width="49.6" height="34" rx="0"/>
  <text class="t2" x="156.8" y="130" text-anchor="middle">y</text>
  <text class="t2" x="193.6" y="130">reference in the array, object on the heap</text>
  <text class="th" x="8" y="176">Python: 104 bytes</text>
  <rect class="w4" x="8" y="186" width="49.6" height="34" rx="0"/>
  <text class="t2" x="32.8" y="208" text-anchor="middle">ref</text>
  <rect class="w2" x="57.6" y="186" width="198.4" height="34" rx="0"/>
  <text class="t2" x="156.8" y="208" text-anchor="middle">object header (with GC links)</text>
  <rect class="w4" x="256" y="186" width="99.2" height="34" rx="0"/>
  <text class="t2" x="305.6" y="208" text-anchor="middle">two refs</text>
  <rect class="w2" x="355.2" y="186" width="99.2" height="34" rx="0"/>
  <text class="t2" x="404.8" y="208" text-anchor="middle">header</text>
  <rect class="w1" x="454.4" y="186" width="49.6" height="34" rx="0"/>
  <text class="t2" x="479.2" y="208" text-anchor="middle">x</text>
  <rect class="w2" x="504" y="186" width="99.2" height="34" rx="0"/>
  <text class="t2" x="553.6" y="208" text-anchor="middle">header</text>
  <rect class="w1" x="603.2" y="186" width="49.6" height="34" rx="0"/>
  <text class="t2" x="628" y="208" text-anchor="middle">y</text>
  <path class="axis" d="M8 236H652.8"/>
  <path class="axis" d="M8 236v5"/>
  <text class="t2" x="8" y="256">0 B</text>
  <path class="axis" d="M57.6 236v5"/>
  <path class="axis" d="M107.2 236v5"/>
  <text class="t2" x="107.2" y="256" text-anchor="middle">16 B</text>
  <path class="axis" d="M156.8 236v5"/>
  <path class="axis" d="M206.4 236v5"/>
  <text class="t2" x="206.4" y="256" text-anchor="middle">32 B</text>
  <path class="axis" d="M256 236v5"/>
  <path class="axis" d="M305.6 236v5"/>
  <text class="t2" x="305.6" y="256" text-anchor="middle">48 B</text>
  <path class="axis" d="M355.2 236v5"/>
  <path class="axis" d="M404.8 236v5"/>
  <text class="t2" x="404.8" y="256" text-anchor="middle">64 B</text>
  <path class="axis" d="M454.4 236v5"/>
  <path class="axis" d="M504 236v5"/>
  <text class="t2" x="504" y="256" text-anchor="middle">80 B</text>
  <path class="axis" d="M553.6 236v5"/>
  <path class="axis" d="M603.2 236v5"/>
  <text class="t2" x="603.2" y="256" text-anchor="middle">96 B</text>
  <path class="axis" d="M652.8 236v5"/>
</svg>
<figcaption>One element of an array of points, each holding two 64-bit floats, drawn to scale. Only the blue parts are data. Sizes: C, Rust, Go and Zig 16 bytes; Java 27 on a 64-bit JVM 28 bytes (4-byte compressed reference, 8-byte compact header); CPython 3.13 104 bytes (measured with <code>sys.getsizeof</code> on a class with <code>__slots__</code>).</figcaption>
</figure>

A million points are 16 MB in C, 28 MB in Java and up to 104 MB in Python. Only the first is read by the hardware as one continuous stream; the others follow a pointer to reach each point, and every pointer is a chance to miss the cache. This also explains the standard remedies: store columns and not objects (NumPy, Arrow, two `double[]` arrays in Java), or use value types where the language has them (C# structs, Go structs, and Java's value classes, which are in preview for JDK 28). [Memory optimisation](../optimization/memory-optimization.html#cache-locality-and-data-layout) goes further.

The sizes have changed recently: compact 8-byte object headers became the HotSpot default in JDK 27. With the older 12-byte headers the same Java object rounds up to 32 bytes, or 36 with its reference.

## Choosing

Start with whatever is not negotiable, because it usually removes most candidates.

1. **Platform.** A browser means JavaScript, or WebAssembly behind it. iOS means Swift. A kernel or a microcontroller means C, C++, Rust or Zig.
2. **Libraries.** If the work is training neural networks, the ecosystem is Python with native kernels underneath. Rewriting an ecosystem costs more than any language feature saves.
3. **Latency limits.** A hard deadline in microseconds argues against a tracing collector. A service with a 50 ms budget is well served by any modern one.
4. **Attack surface.** Code that parses untrusted input should be in a memory-safe language.
5. **People.** The language a team knows, reviews well and can hire for beats a slightly better one.

What remains is preference, and it is fine to say so.

Mixed systems are normal. The common pattern is a high-level language for the parts that change often, calling native code through the C ABI for the parts that are hot or already written. Make those calls coarse: crossing the boundary once per array is cheap, and crossing it once per element throws the gain away. Ownership must also be agreed at the border, since each side has its own allocator and its own idea of when an object dies.

Be wary of benchmark tables. They compare one author's program against another's, often dominated by a library call, usually after warm-up and rarely with memory use reported. Measure your own workload, using the methods in [CPU Profiling & Tuning](../optimization/cpu-optimization.html).

## State of play, December 2026

| Language | Current release | Recent change worth knowing |
|---|---|---|
| Rust | 1.100 (November 2026) | The never type `!` is stable |
| Go | 1.27 (August 2026) | Generic methods; goroutine-leak profiles. The Green Tea collector has been the default since 1.26 |
| Java | 27 (September 2026); 25 is the long-term release | G1 is the default collector on all machines; compact headers by default |
| Kotlin | 2.4 (June 2026) | Context parameters are stable |
| C# / .NET | C# 15, .NET 11 (November 2026) | Union types; runtime-implemented `async`, opt-in per project |
| Python | 3.15 (October 2026) | Lazy imports; a faster experimental JIT; stable ABI for free-threaded extensions |
| TypeScript | 7.0 (July 2026) | The compiler is now a native Go program, about ten times faster |
| OCaml | 5.5 (June 2026) | Modular explicits |
| Zig | 0.17 (October 2026) | I/O has been passed in as an interface since 0.16; still before 1.0 |
| C++ | C++23 | C++26 was finished by the committee in March 2026, then failed its ISO ballot in October over contracts. The committee approved revised text in November; compilers already implement parts of it |

## See also

- [Compilers & Runtimes](compilers-and-runtimes.html): parsing, SSA, optimisation, JIT tiers, garbage collection and WebAssembly
- [Concurrency & Memory Models](concurrency.html): races, locks, atomics, async, structured concurrency
- [CPU Profiling & Tuning](../optimization/cpu-optimization.html): finding out where time really goes
- [Automata & Formal Languages](../advanced/automata-and-formal-languages/): the theory of grammars behind every parser
