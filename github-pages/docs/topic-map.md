---
layout: docs
title: Topic Map
description: "What each topic in the notebook builds on and what it unlocks, with ordered reading paths by goal."
nav_exclude: true
permalink: /docs/topic-map.html
---

Most confusion with a hard topic comes from a gap one or two steps below it. The map shows those steps. Pick the topic you want to understand: the solid, numbered topics are what it rests on, in a workable reading order, and the dashed ones are what it opens up. Start from the last number you already know.

{% include lab.html id="topic-map" title="What builds on what" caption="Every link runs downwards, so a topic's prerequisites are always above it. Hover to preview, click or tap to pin, and use the links under the map to open pages. Colour shows the section. Try Electromagnetism: relativity, particle physics and string theory all sit downstream of it." %}

The links are advice about depth, not gates. An overview page can be read cold; the prerequisites matter when you reach the derivations. Three cases where the map is stricter than you need to be:

- **Kubernetes, AWS, CI/CD.** You can use these long before you understand networking or Linux. You cannot debug them without those.
- **Quantum computing.** The algorithms need linear algebra over complex numbers and nothing else. Quantum mechanics is there for the hardware.
- **Language models and image generation.** Using them well needs no mathematics. Start with [Prompting & Context](llm/context-engineering.html) or the [ComfyUI guide](ai-ml/comfyui-guide.html) and come back for the theory when a setting stops making sense.

## Reading paths by goal {#reading-paths-by-role}

Each path is short enough to finish. Read in order, and stop when you can do what the heading says.

### Build and ship a web service

1. [Git Crash Course](technology/git-crash-course.html): the everyday loop of commit, branch and merge
2. [Docker Fundamentals](technology/docker/fundamentals.html): package the service so it runs the same everywhere
3. [Database Crash Course](technology/database-crash-course.html), then [Modeling & Normalization](technology/database-design/modeling.html): a schema that survives new features
4. [REST](api-design/rest.html): an interface other people can use without asking you
5. [Unit & Integration Testing](testing/unit-and-integration.html): the confidence to change it
6. [Platforms & Pipeline Design](technology/ci-cd/platforms-and-pipelines.html): every merge tested and deployable

### Run a platform in production

1. [Processes & Memory](linux/processes-and-memory.html): what a container is made of
2. [Layers & Addressing](technology/networking/fundamentals.html): how packets reach it
3. [Kubernetes: Architecture & Core Objects](technology/kubernetes/fundamentals.html), then [Operations](technology/kubernetes/operations.html)
4. [Terraform Core Concepts](technology/terraform/core-concepts.html): infrastructure as reviewed code
5. [Metrics & Monitoring](observability/metrics.html): service levels, and alerts worth waking for
6. [Diagnosing a Live System](linux/diagnostics.html): finding the cause under pressure

### Design systems that survive failure

1. [Transactions & Concurrency](technology/database-design/transactions-and-concurrency.html): correctness on one machine
2. [Distributed Systems](distributed-systems/): what changes with two
3. [Replication Strategies](distributed-systems/replication-strategies.html): the consistency you get and what it costs
4. [Consensus & Coordination](distributed-systems/consensus-and-coordination.html): agreement when nodes fail
5. [Resilience Patterns](distributed-systems/resilience-patterns.html): timeouts, retries and load shedding
6. [Sagas, CQRS & Event Sourcing](event-driven/patterns.html): workflows without a global transaction
7. [Distributed Systems Theory](advanced/distributed-systems-theory/): the impossibility results behind all of it

### Defend a system

1. [Cryptography](technology/cybersecurity/cryptography.html): which guarantee each primitive gives
2. [Attacks & Network Defense](technology/cybersecurity/attacks-and-defense.html): how intrusions unfold
3. [Application Security](technology/cybersecurity/application-and-cloud-security.html): the bugs in your own code
4. [Cloud & Container Security](technology/cybersecurity/cloud-and-container-security.html): identity, isolation and supply chain
5. [Security Operations](technology/cybersecurity/security-operations.html) and [Incident Response](technology/cybersecurity/incident-response.html): noticing, and then acting

### Understand and train machine-learning models

1. [Linear Algebra](math/linear-algebra.html) and [Probability & Statistics](math/probability-and-statistics.html)
2. [ML Foundations](technology/ai/ml-foundations.html): what it means to generalise
3. [Core ML Algorithms](technology/ai/core-ml-algorithms.html): the baselines a network has to beat
4. [Deep Learning Architectures](technology/ai/deep-learning-architectures.html)
5. [Fine-Tuning & Transfer](technology/ai/fine-tuning.html): the kind of training most teams do
6. [Production ML](ai-ml/mlops-production.html): keeping a model good after launch

### Build with language models

1. [Language Models Explained](technology/ai-lecture-2023.html): no mathematics
2. [Inside the Transformer](llm/transformer-internals.html): attention, position and the KV cache
3. [Prompting & Context](llm/context-engineering.html)
4. [Retrieval & RAG](llm/retrieval.html): answers from your own documents
5. [Agents & Tool Use](llm/agents.html)
6. [Evaluation](llm/evaluation.html): knowing whether a change helped. Read it before you tune anything.

### Generate and control images

1. [Diffusion Fundamentals](ai-ml/stable-diffusion-fundamentals.html): what steps, guidance and the VAE do
2. [Base Models Compared](ai-ml/base-models-comparison.html): choose one
3. [ComfyUI](ai-ml/comfyui-guide.html): build the pipeline
4. [ControlNet](ai-ml/controlnet.html) and [Inpainting & Editing](ai-ml/inpainting-editing.html): put things where you want them
5. [LoRA Training](ai-ml/lora-training.html): teach it a style or a subject

### Make a multiplayer game

1. [Game Development](gamedev/): the loop, time steps and architecture
2. [3D Rendering](graphics/3d-rendering.html), then [Shader Programming](graphics/shaders.html)
3. [Unreal Engine](technology/unreal.html): the same ideas in one engine
4. [Game AI](ai-ml/game-ai.html): behaviour trees and pathfinding
5. [Multiplayer Networking](gamedev/multiplayer-networking.html): prediction and reconciliation
6. [GPU Optimization](optimization/gpu-optimization.html): holding the frame budget

### Learn physics in the usual order

1. [Newtonian Mechanics](physics/classical-mechanics/newtonian.html), with [Differential Equations](math/differential-equations.html) beside it
2. [Oscillations & Waves](physics/classical-mechanics/waves.html): the most reused mathematics in the subject
3. [Maxwell's Equations & Waves](physics/electromagnetism/maxwell-and-waves.html)
4. [Thermodynamics](physics/thermodynamics.html), then [Statistical Mechanics](physics/statistical-mechanics/)
5. [Special Relativity](physics/relativity/special-relativity.html)
6. [Lagrangian & Hamiltonian](physics/classical-mechanics/lagrangian-hamiltonian.html): the form of mechanics the quantum theory inherits
7. [Quantum Mechanics](physics/quantum-mechanics/)

From there the [Physics hub](physics/#where-to-go-from-here) has paths into gravity, particles and quantum matter.

### Understand quantum computing

1. [Linear Algebra](math/linear-algebra.html): unitary matrices, eigenvalues and tensor products
2. [Quantum Computing](quantum-computing/): what it is and is not good for
3. [Qubits to Hardware](technology/quantumcomputing.html): gates, circuits, noise and error correction
4. [The Physics of Qubits](physics/quantum-mechanics/qm-computing.html): how the hardware works
5. [Quantum Algorithms Research](advanced/quantum-algorithms-research/): speedups and their proofs

### See what computers cannot do

1. [Automata & Formal Languages](advanced/automata-and-formal-languages/): from regular expressions to undecidability
2. [Computational Complexity](advanced/complexity-theory/): P, NP and the classes around them
3. [Approximation Algorithms](advanced/approximation-algorithms/): how close you can get, and proofs that you can get no closer
4. [Information & Coding Theory](advanced/information-coding-theory/): the limits of compression and communication
5. [Cryptography](advanced/cryptography/): hardness put to work

## See also

- [Getting Started](../getting-started.html): how pages are organised and how to find one
- [All Pages](./): the complete listing
- [Labs](labs.html): every interactive figure
