---
layout: docs
title: "Testing: Unit & Integration"
description: "Writing fast, trustworthy tests: structure, test doubles, TDD, real databases in containers, what coverage means, and curing flaky tests."
permalink: /docs/testing/unit-and-integration.html
---

**Unit tests** exercise a small piece of behavior in isolation. **Integration tests** connect real collaborators (databases, queues, HTTP servers) and check the seams between them. The useful question about any test is how much of the system is real while it runs.

<figure class="fig fig--wide">
<svg viewBox="0 0 726 316" role="img" aria-label="A browser, a service made of handler, pricing and repository, and two dependencies, with a bar for the part each kind of test runs for real">
<defs><marker id="sc-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="150" y="20" width="390" height="96" rx="6"/>
<text class="t2" x="162" y="38">order service, one process</text>
<rect class="box" x="20" y="54" width="96" height="40" rx="5"/>
<text x="68" y="79" text-anchor="middle">Browser</text>
<rect class="w1" x="166" y="54" width="96" height="40" rx="5"/>
<text x="214" y="79" text-anchor="middle">Handler</text>
<rect class="w1" x="296" y="54" width="96" height="40" rx="5"/>
<text x="344" y="79" text-anchor="middle">Pricing</text>
<rect class="w1" x="426" y="54" width="96" height="40" rx="5"/>
<text x="474" y="79" text-anchor="middle">Repository</text>
<rect class="w2" x="596" y="20" width="110" height="40" rx="5"/>
<text x="651" y="45" text-anchor="middle">Postgres</text>
<rect class="w2" x="596" y="76" width="110" height="40" rx="5"/>
<text x="651" y="101" text-anchor="middle">Payment API</text>
<path class="edge" d="M116 74H163" marker-end="url(#sc-ar)"/>
<path class="edge" d="M262 74H293" marker-end="url(#sc-ar)"/>
<path class="edge" d="M392 74H423" marker-end="url(#sc-ar)"/>
<path class="edge" d="M522 66L593 42" marker-end="url(#sc-ar)"/>
<path class="edge" d="M522 82L593 96" marker-end="url(#sc-ar)"/>
<path class="s1" d="M296 150L392 150"/>
<path class="edge" d="M296 144L296 156"/>
<path class="edge" d="M392 144L392 156"/>
<text class="t2" x="286" y="154" text-anchor="end">Unit, solitary: one class, neighbours doubled</text>
<path class="s1" d="M166 186L522 186"/>
<path class="edge" d="M166 180L166 192"/>
<path class="edge" d="M522 180L522 192"/>
<text class="t2" x="344" y="178" text-anchor="middle">Unit, sociable: real objects, doubled at the process edge</text>
<path class="s2" d="M426 222L706 222"/>
<path class="edge" d="M426 216L426 228"/>
<path class="edge" d="M706 216L706 228"/>
<text class="t2" x="416" y="226" text-anchor="end">Integration, narrow: an adapter and one real dependency</text>
<path class="s2" d="M166 258L706 258"/>
<path class="edge" d="M166 252L166 264"/>
<path class="edge" d="M706 252L706 264"/>
<text class="t2" x="436" y="250" text-anchor="middle">Integration, broad: the service and all it calls</text>
<path class="s3" d="M20 294L706 294"/>
<path class="edge" d="M20 288L20 300"/>
<path class="edge" d="M706 288L706 300"/>
<text class="t2" x="363" y="286" text-anchor="middle">End-to-end: everything, through the real interface</text>
</svg>
<figcaption>Each bar covers what runs for real in that kind of test. Everything the bar does not reach is a double or is absent. A longer bar can see more kinds of bug and takes longer to say where one is.</figcaption>
</figure>

## Unit Tests

A **unit test** exercises the smallest independently meaningful piece of behavior, usually one function, method or class, and asserts that its observable result matches an expectation. What defines it is cost and determinism rather than size. A good unit test is:

- **fast**: milliseconds, so the whole unit suite runs in seconds;
- **isolated**: no network, disk, real clock, or shared mutable state;
- **deterministic**: the same code always gets the same verdict;
- **focused**: one logical reason to fail, so a failure names the broken behavior.

### Structure: Arrange–Act–Assert

The standard layout is **Arrange–Act–Assert** (AAA), equivalent to BDD's *Given–When–Then*:

```python
def test_discount_applies_to_subtotal():
    # Arrange: build the system under test and its inputs
    cart = Cart(items=[Item("book", price=Decimal("20.00")),
                       Item("pen", price=Decimal("5.00"))])

    # Act: invoke exactly one behavior
    total = cart.total_with_discount(percent=10)

    # Assert: one logical expectation
    assert total == Decimal("22.50")
```

A test that acts, asserts, then acts again is testing two behaviors and will fail for two reasons. (Note the `Decimal`: comparing money computed in binary floating point with `==` is itself a classic test bug; use `Decimal`, integer cents, or `pytest.approx` for genuinely floating-point results.)

### Test Behavior, Not Implementation

Tests should pin down *observable behavior* (return values, state visible through the public interface, and effects on collaborators the unit is responsible for) and say nothing about how that behavior is achieved. "The total is 22.50" survives any refactoring that preserves the answer; "the private `_apply_discount` helper was called with 0.10" breaks when the helper is inlined, although nothing a caller cares about changed. The first kind of test enables refactoring; the second taxes it.

### Parametrized Tests

When the same behavior should hold across several inputs, one parametrized test replaces a copy-pasted family and reports each case separately:

```python
import pytest

@pytest.mark.parametrize(
    ("percent", "expected"),
    [
        (0,   Decimal("25.00")),   # no discount
        (10,  Decimal("22.50")),
        (50,  Decimal("12.50")),   # maximum allowed
        (80,  Decimal("12.50")),   # clamped to 50%
    ],
    ids=["none", "ten", "max", "clamped"],
)
def test_discount(percent, expected):
    assert make_cart().total_with_discount(percent=percent) == expected
```

Choose cases by **equivalence partitioning** (one representative per class of input that should behave the same) and **boundary-value analysis** (values at and on either side of each boundary). The 50 and 80 above are weaker than they look: 51 is the value that tells a working clamp from a clamp that is off by one, as the [mutation testing example](advanced-testing.html#mutation-testing) shows.

### Solitary vs. Sociable Unit Tests

Practitioners disagree about what "isolated" means, and the disagreement is really about *how much* to replace:

| Style | Also called | Collaborators | Strength | Weakness |
|-------|-------------|---------------|----------|----------|
| **Solitary** | London school, mockist | Replaced with doubles, often mocks | Pinpoint failure localization; drives interface design | Tests coupled to call structure; can pass while the real parts don't fit together |
| **Sociable** | Chicago/Detroit school, classicist | Real in-process objects; only slow or nondeterministic dependencies (I/O, clock) replaced | Survives refactoring; exercises real interactions | A bug in a shared class fails many tests at once |

Most mature codebases lean sociable and reserve doubles for process boundaries: the database, the network, the clock, the random source.

### Common Frameworks

| Language | Test runner / framework | Doubles and mocking | Notes |
|----------|------------------------|---------------------|-------|
| Python | pytest (dominant), `unittest` | `unittest.mock`, `pytest-mock` | Fixtures and parametrization are pytest's core features |
| JavaScript / TypeScript | Vitest, Jest, Node's built-in `node:test` | `vi.fn` / `jest.fn`, MSW for HTTP | Vitest is the common choice for Vite-based projects |
| Java / Kotlin | JUnit (Jupiter API), TestNG, Kotest | Mockito, MockK | AssertJ for fluent assertions |
| C# | xUnit.net, NUnit, MSTest | Moq, NSubstitute | |
| Go | built-in `testing` package | Hand-written fakes, `gomock` | Table-driven tests are idiomatic |
| Rust | built-in `#[test]`, `cargo test`, `cargo-nextest` runner | `mockall` | Unit tests live in the same file as the code |

## Test Doubles

To test a unit without its real collaborators you substitute **test doubles** (Gerard Meszaros, *xUnit Test Patterns*). The five kinds differ in what they do and, more importantly, in what the test then asserts on.

```mermaid
flowchart TD
    TD["Test double"]
    TD --> Q["Replace a query<br/>(something the unit reads)"]
    TD --> C["Replace a command<br/>(something the unit tells to act)"]
    TD --> N["Satisfy a signature only"]
    N --> Dummy["Dummy<br/>passed, never used"]
    Q --> Stub["Stub<br/>canned answers"]
    Q --> Fake["Fake<br/>working lightweight implementation"]
    C --> Spy["Spy<br/>records calls; test asserts after"]
    C --> Mock["Mock<br/>expectations set up front; self-verifying"]
```

| Double | Behavior | Verification style | Typical use |
|--------|----------|--------------------|-------------|
| **Dummy** | None | — | Filling a required parameter the test path never touches |
| **Stub** | Returns canned responses | State | Forcing a collaborator to return an error, a specific rate, a timeout |
| **Fake** | Real but simplified (in-memory repository, fake clock) | State | Data-access logic, time-dependent logic |
| **Spy** | Records calls for later inspection | Interaction | Verifying an email was sent, an event published |
| **Mock** | Pre-programmed with expected calls, fails if they don't happen | Interaction | Same as spy, when the framework's mock API is convenient |

A **stub** controls the unit's inputs:

```python
class StubRates:
    def usd_to(self, currency):
        return Decimal("0.91")

def test_converts_with_current_rate():
    assert convert(Decimal("100"), to="EUR", rates=StubRates()) == Decimal("91.00")
```

A **fake** actually works, but takes a shortcut that makes it unfit for production:

```python
class FakeUserRepo:
    def __init__(self):
        self._rows = {}

    def save(self, user):
        self._rows[user.id] = user

    def get(self, user_id):
        return self._rows.get(user_id)

def test_registration_persists_user():
    repo = FakeUserRepo()
    register(User(id=1, email="a@b.com"), repo=repo)
    assert repo.get(1).email == "a@b.com"
```

A **spy** or **mock** verifies a command the unit issues. Python's `unittest.mock` objects are spies in practice. They record everything and the test asserts afterwards:

```python
from unittest.mock import create_autospec

def test_charges_card_once():
    gateway = create_autospec(PaymentGateway, instance=True)
    checkout(cart, gateway)
    gateway.charge.assert_called_once_with(amount=Decimal("25.00"), currency="USD")
```

Prefer `create_autospec` (or `Mock(spec=...)`) over a bare `Mock()`: a bare mock accepts *any* attribute and any arguments, so a misspelled method name or a changed signature still "passes." An autospecced mock rejects calls the real class would reject.

### State vs. Interaction Verification

- **State verification** (stubs, fakes): act, then assert on the result or the resulting state. "After registering, the user is in the repository."
- **Interaction verification** (spies, mocks): act, then assert on calls made. "Registering sends exactly one welcome email."

State verification survives refactoring because it pins only the outcome. Interaction verification is necessary when the outcome *is* a call you cannot observe otherwise, such as sending email, charging a card or publishing an event. It also couples the test to call structure, and over-mocked suites break on every refactor while catching few real bugs. Two rules of thumb:

- **Mock roles, not objects**: define a narrow interface (a port) for each external responsibility and double that.
- **Don't mock what you don't own**: mocking a third-party client's internals tests your *assumptions* about the library, which are exactly what break on upgrade. Wrap the library in your own adapter, double the adapter in unit tests, and cover the adapter with an integration test against the real thing.

## Test-Driven Development

**Test-driven development** (TDD), formalized by Kent Beck, writes a failing test *before* the code that makes it pass, in a short **Red–Green–Refactor** cycle:

1. **Red.** Write a small test for behavior that does not exist yet and watch it fail for the right reason (missing behavior, not a typo). A test that passes immediately is testing nothing new.
2. **Green.** Write the least code that passes, even naively.
3. **Refactor.** With behavior pinned, clean up names, duplication, and structure, re-running tests after each step.

TDD's main payoff is *design feedback*: using an interface before it exists exposes awkward APIs, hidden dependencies, and global state early, because code that is hard to test is usually hard to use. It is less suited to exploratory work where the design is unknown; a common approach is to spike to learn, discard the spike, and rebuild test-first.

**Behavior-driven development** (BDD) is TDD with specifications written in domain language (`Given a logged-in user, When they add an item, Then the cart count is 1`), sometimes executed by tools such as Cucumber or `pytest-bdd`, so that non-engineers can read and review them.

## Fixtures and Test Data

A **fixture** is the known baseline a test runs against, plus the setup and teardown that create and destroy it. In pytest, fixtures are functions requested by name; code after `yield` is teardown and runs even if the test fails:

```python
import pytest

@pytest.fixture
def cart():
    c = Cart()
    yield c          # the test runs here
    c.close()        # teardown

def test_adding_item_increases_count(cart):
    cart.add(Item("book", Decimal("20.00")))
    assert cart.count == 1
```

Fixture **scope** (`function`, `class`, `module`, `session`) trades isolation for speed. A fresh per-test fixture guarantees no test sees another's leftovers; a shared session-scoped fixture (an expensive database container, say) is fast but must be immutable or reset between tests, or the suite develops **order-dependent failures**, tests that pass alone and fail together.

Anti-patterns to avoid:

- **General fixture**: one enormous setup shared by every test, so no reader can tell which parts matter.
- **Mystery guest**: the test depends on data in a remote fixture or external file that is invisible where the test is read.

### Builders and Factories

**Test data builders** (and libraries such as `factory_boy`, FactoryBot, or Faker-backed factories) supply sensible defaults so each test states only the field that matters to it:

```python
def a_user(**overrides):
    defaults = dict(id=1, email="user@example.com", role="member", active=True)
    return User(**{**defaults, **overrides})

def test_admins_can_delete():
    assert can_delete(a_user(role="admin"))
```

### Ambient Inputs: Clock, Randomness, IDs

Anything the code reads from its environment (current time, random numbers, UUIDs, locale, timezone, environment variables) makes a test nondeterministic unless the test controls it. Inject these as dependencies (a `Clock` interface, a seeded `random.Random`), or pin them with tools such as `freezegun`/`time-machine` for time. When generating random data, **log the seed** so a failure can be replayed exactly.

## Integration Tests

An **integration test** checks that components work *together*. It targets bugs that unit tests cannot see by construction, because each side passes its own tests against its own assumptions:

- a column renamed in a migration but not in the ORM mapping;
- a field serialized as a string by one side and parsed as an integer by the other;
- a transaction that commits a partial write, or a query that behaves differently under the real isolation level;
- a SQL dialect feature (upsert syntax, JSON operators) the in-memory substitute doesn't implement.

### Narrow and Broad Integration Tests

| Kind | What is real | Speed | Use for |
|------|--------------|-------|---------|
| **Narrow** | Your code plus *one* real dependency (repository + Postgres; HTTP client + a local test server) | Seconds | Most integration testing: the adapter layer for each external system |
| **Broad** | Several real services together | Minutes | A few flows whose correctness depends on several components cooperating |
| **Contract** | Neither side runs against the other; both verify against a shared contract | Seconds | Boundaries between independently deployed services ([details](advanced-testing.html#contract-testing)) |

Prefer narrow tests: they exercise the real serialization, schema, and protocol boundary while staying fast and localizing failures.

### Real Dependencies with Testcontainers

The old objection that integration tests need a shared, slow and flaky test database is largely answered by **ephemeral containerized dependencies**. Testcontainers (libraries for Java, Go, .NET, Node.js, Python, Rust, and others) starts a throwaway Postgres, Kafka, Redis, or LocalStack container for the test run, hands the test its connection details, and removes it afterwards.

```mermaid
sequenceDiagram
    participant T as Test session
    participant TC as Testcontainers
    participant D as Docker / container runtime
    participant PG as postgres:18 container
    T->>TC: start PostgresContainer
    TC->>D: pull image, create and start container
    D-->>PG: running
    TC->>PG: wait until ready (accepting connections)
    TC-->>T: connection URL
    T->>PG: apply migrations once per session
    loop each test
        T->>PG: BEGIN, exercise repository, assert, ROLLBACK
    end
    T->>TC: session ends
    TC->>D: stop and remove container
```

```python
import pytest
import sqlalchemy
from testcontainers.postgres import PostgresContainer

@pytest.fixture(scope="session")
def engine():
    with PostgresContainer("postgres:18") as pg:
        eng = sqlalchemy.create_engine(pg.get_connection_url())
        run_migrations(eng)            # the real schema, not a hand-written copy
        yield eng

@pytest.fixture
def conn(engine):
    with engine.connect() as c:
        tx = c.begin()
        yield c
        tx.rollback()                  # each test leaves no trace

def test_user_repo_round_trips(conn):
    repo = SqlUserRepo(conn)
    repo.save(User(id=1, email="a@b.com"))
    assert repo.get(1).email == "a@b.com"

def test_email_is_unique(conn):
    repo = SqlUserRepo(conn)
    repo.save(User(id=1, email="a@b.com"))
    with pytest.raises(DuplicateEmail):
        repo.save(User(id=2, email="a@b.com"))
```

The second test is the reason to use the real engine: an in-memory fake enforces only the constraints someone remembered to reimplement, and won't reproduce `UNIQUE`, `CHECK`, foreign-key, or `SERIALIZABLE` locking behavior. Use fakes where database semantics are irrelevant to the behavior under test; use the real engine when they are the behavior under test.

### Isolating Tests That Share a Database

| Strategy | How | Trade-off |
|----------|-----|-----------|
| Transaction rollback | Each test runs in a transaction rolled back at teardown (as above) | Fastest; cannot test code that commits or manages its own transactions |
| Truncate between tests | Delete from all tables after each test | Works with committing code; slower on large schemas |
| Database per test / worker | Template database clone, or one container per parallel worker | Strongest isolation, supports parallelism; most resource use |

The invariant to protect: **every test passes when run alone, and the suite passes in any order.** Randomizing order (`pytest-randomly`, JUnit's `MethodOrderer.Random`) finds violations early.

### HTTP Dependencies

For third-party HTTP APIs, run your client against a local stand-in rather than the live service: WireMock or a Testcontainers module for a simulated service, MSW (Mock Service Worker) in JavaScript, or `responses`/`respx` in Python. Record-and-replay tools (VCR-style cassettes) capture real responses once; re-record them periodically, or they silently drift from the real API.

## Code Coverage and Its Limits

**Code coverage** measures which parts of the code were *executed* by the tests. Common granularities, weakest to strongest:

| Metric | Question | Weakness |
|--------|----------|----------|
| Line / statement | Did each line run? | A line can run without its result being checked |
| Branch | Was each outcome of each decision taken? | Misses combinations inside compound conditions |
| Condition / MC/DC | Did each sub-condition independently affect the decision? | Required by DO-178C for the most critical avionics software; costly elsewhere |
| Path | Was every path through the function taken? | Combinatorially explosive |

Coverage measures execution, not verification. This test covers `divide` completely and checks nothing:

```python
def test_divide():
    divide(10, 2)      # executed, so "covered", but nothing is asserted
```

By Goodhart's law, a coverage *quota* ("90% or the build fails") produces tests written to touch lines (assertion-free tests, tests of trivial getters) while hard logic stays under-verified. Use coverage instead:

- to **find** untested code, especially untested error paths;
- as a **ratchet** on changed lines ("new code must be covered", "total must not fall"), which is harder to game than a global number;
- together with **mutation testing**, which measures whether tests would detect a fault on a covered line. See [Mutation Testing](advanced-testing.html#mutation-testing).

Tooling: Coverage.py / `pytest-cov` (Python), V8 or Istanbul coverage via Vitest/Jest (JavaScript), JaCoCo (JVM), `go test -cover`, `cargo llvm-cov` (Rust).

## Running Tests in CI

Tests deliver their value only when they run automatically on every change and block merges on failure (see [CI/CD Pipelines](../technology/ci-cd/)). Order stages so the cheapest, most precise checks fail first:

```mermaid
flowchart LR
    Lint["Lint, format,<br/>type-check<br/>seconds"] --> Unit["Unit tests<br/>seconds,<br/>sharded"]
    Unit --> Int["Integration tests<br/>minutes,<br/>containerized deps"]
    Int --> E2E["E2E / smoke<br/>critical journeys"]
    E2E --> Deploy["Deploy"]
```

Practices that keep CI fast and trustworthy:

- **Parallelize and shard.** Independent tests can be split across processes and machines (`pytest-xdist`, Vitest/Jest workers, Playwright `--shard`, `cargo nextest`), balanced by recorded timings.
- **Select tests by impact.** Large monorepos run only tests whose dependency graph includes changed files (Bazel, Nx, Gradle, and similar build tools support this), with a full run on the main branch.
- **Keep runs reproducible.** Pin dependencies (lock files), seed randomness, pin container image tags, and avoid shared external environments. A test that is green locally and red in CI usually has an undeclared dependency or ambient nondeterminism.
- **Publish structured results.** JUnit XML (supported by virtually every runner) lets the CI system show per-test history, durations, and flakiness trends.
- **Gate on the right signals.** A required test job, a coverage ratchet, and a quarantine for known-flaky tests do more than any single percentage threshold.

## Flaky Tests

A **flaky test** passes and fails nondeterministically on the same code. Flakiness destroys the trust that a suite exists to provide. Once red might mean "real bug" or "that test again," engineers re-run until green, and eventually a real regression is waved through.

Flakiness compounds with suite size. If each of $n$ tests independently fails spuriously with probability $p$, a run is falsely red with probability $1 - (1-p)^n$. For 2,000 tests each flaking just 0.01% of the time, that is $1 - 0.9999^{2000} \approx 18\%$. Nearly one run in five fails for no reason.

<figure class="fig">
<svg viewBox="0 0 720 288" role="img" aria-label="Probability of a spurious red run against suite size for three per-test flake rates">
<path class="grid" d="M64 236L664 236"/>
<text class="t2" x="56" y="240" text-anchor="end">0%</text>
<path class="grid" d="M64 186L664 186"/>
<text class="t2" x="56" y="190" text-anchor="end">25%</text>
<path class="grid" d="M64 136L664 136"/>
<text class="t2" x="56" y="140" text-anchor="end">50%</text>
<path class="grid" d="M64 86L664 86"/>
<text class="t2" x="56" y="90" text-anchor="end">75%</text>
<path class="grid" d="M64 36L664 36"/>
<text class="t2" x="56" y="40" text-anchor="end">100%</text>
<text class="t2" x="64" y="256" text-anchor="middle">10</text>
<text class="t2" x="264" y="256" text-anchor="middle">100</text>
<text class="t2" x="464" y="256" text-anchor="middle">1,000</text>
<text class="t2" x="664" y="256" text-anchor="middle">10,000</text>
<path class="axis" d="M64 236L664 236"/>
<text class="t2" x="64" y="22">runs that go red for no reason</text>
<text class="t2" x="364" y="278" text-anchor="middle">tests in the suite (log scale)</text>
<path class="s1" d="M64.0 234.0L69.0 233.9L74.0 233.8L79.0 233.6L84.0 233.5L89.0 233.3L94.0 233.2L99.0 233.0L104.0 232.9L109.0 232.7L114.0 232.5L119.0 232.3L124.0 232.0L129.0 231.8L134.0 231.6L139.0 231.3L144.0 231.0L149.0 230.7L154.0 230.4L159.0 230.1L164.0 229.8L169.0 229.4L174.0 229.0L179.0 228.6L184.0 228.2L189.0 227.7L194.0 227.3L199.0 226.8L204.0 226.2L209.0 225.7L214.0 225.1L219.0 224.4L224.0 223.8L229.0 223.1L234.0 222.3L239.0 221.5L244.0 220.7L249.0 219.9L254.0 218.9L259.0 218.0L264.0 217.0L269.0 215.9L274.0 214.8L279.0 213.6L284.0 212.3L289.0 211.0L294.0 209.6L299.0 208.2L304.0 206.7L309.0 205.1L314.0 203.4L319.0 201.6L324.0 199.8L329.0 197.9L334.0 195.9L339.0 193.8L344.0 191.6L349.0 189.3L354.0 186.9L359.0 184.4L364.0 181.8L369.0 179.0L374.0 176.2L379.0 173.3L384.0 170.3L389.0 167.2L394.0 163.9L399.0 160.6L404.0 157.1L409.0 153.6L414.0 149.9L419.0 146.2L424.0 142.4L429.0 138.5L434.0 134.5L439.0 130.4L444.0 126.3L449.0 122.2L454.0 118.0L459.0 113.8L464.0 109.5L469.0 105.3L474.0 101.1L479.0 96.9L484.0 92.8L489.0 88.7L494.0 84.7L499.0 80.8L504.0 77.0L509.0 73.3L514.0 69.8L519.0 66.4L524.0 63.2L529.0 60.1L534.0 57.3L539.0 54.6L544.0 52.2L549.0 50.0L554.0 47.9L559.0 46.1L564.0 44.5L569.0 43.0L574.0 41.7L579.0 40.7L584.0 39.7L589.0 38.9L594.0 38.3L599.0 37.8L604.0 37.3L609.0 37.0L614.0 36.7L619.0 36.5L624.0 36.4L629.0 36.2L634.0 36.2L639.0 36.1L644.0 36.1L649.0 36.0L654.0 36.0L659.0 36.0L664.0 36.0"/>
<text class="th" x="393.794" y="149.276" text-anchor="end">1 in 1,000</text>
<path class="s2" d="M64.0 235.8L69.0 235.8L74.0 235.8L79.0 235.8L84.0 235.7L89.0 235.7L94.0 235.7L99.0 235.7L104.0 235.7L109.0 235.7L114.0 235.6L119.0 235.6L124.0 235.6L129.0 235.6L134.0 235.6L139.0 235.5L144.0 235.5L149.0 235.5L154.0 235.4L159.0 235.4L164.0 235.4L169.0 235.3L174.0 235.3L179.0 235.2L184.0 235.2L189.0 235.2L194.0 235.1L199.0 235.1L204.0 235.0L209.0 234.9L214.0 234.9L219.0 234.8L224.0 234.7L229.0 234.7L234.0 234.6L239.0 234.5L244.0 234.4L249.0 234.3L254.0 234.2L259.0 234.1L264.0 234.0L269.0 233.9L274.0 233.8L279.0 233.6L284.0 233.5L289.0 233.4L294.0 233.2L299.0 233.0L304.0 232.9L309.0 232.7L314.0 232.5L319.0 232.3L324.0 232.0L329.0 231.8L334.0 231.6L339.0 231.3L344.0 231.0L349.0 230.7L354.0 230.4L359.0 230.1L364.0 229.8L369.0 229.4L374.0 229.0L379.0 228.6L384.0 228.2L389.0 227.7L394.0 227.3L399.0 226.8L404.0 226.2L409.0 225.7L414.0 225.1L419.0 224.4L424.0 223.8L429.0 223.1L434.0 222.3L439.0 221.5L444.0 220.7L449.0 219.9L454.0 218.9L459.0 218.0L464.0 217.0L469.0 215.9L474.0 214.8L479.0 213.6L484.0 212.3L489.0 211.0L494.0 209.7L499.0 208.2L504.0 206.7L509.0 205.1L514.0 203.4L519.0 201.7L524.0 199.8L529.0 197.9L534.0 195.9L539.0 193.8L544.0 191.6L549.0 189.3L554.0 186.9L559.0 184.4L564.0 181.8L569.0 179.1L574.0 176.3L579.0 173.3L584.0 170.3L589.0 167.2L594.0 163.9L599.0 160.6L604.0 157.2L609.0 153.6L614.0 150.0L619.0 146.2L624.0 142.4L629.0 138.5L634.0 134.5L639.0 130.5L644.0 126.4L649.0 122.2L654.0 118.0L659.0 113.8L664.0 109.6"/>
<text class="th" x="578.65" y="159.407" text-anchor="end">1 in 10,000</text>
<path class="s3" d="M64.0 236.0L69.0 236.0L74.0 236.0L79.0 236.0L84.0 236.0L89.0 236.0L94.0 236.0L99.0 236.0L104.0 236.0L109.0 236.0L114.0 236.0L119.0 236.0L124.0 236.0L129.0 236.0L134.0 236.0L139.0 236.0L144.0 235.9L149.0 235.9L154.0 235.9L159.0 235.9L164.0 235.9L169.0 235.9L174.0 235.9L179.0 235.9L184.0 235.9L189.0 235.9L194.0 235.9L199.0 235.9L204.0 235.9L209.0 235.9L214.0 235.9L219.0 235.9L224.0 235.9L229.0 235.9L234.0 235.9L239.0 235.9L244.0 235.8L249.0 235.8L254.0 235.8L259.0 235.8L264.0 235.8L269.0 235.8L274.0 235.8L279.0 235.8L284.0 235.7L289.0 235.7L294.0 235.7L299.0 235.7L304.0 235.7L309.0 235.7L314.0 235.6L319.0 235.6L324.0 235.6L329.0 235.6L334.0 235.6L339.0 235.5L344.0 235.5L349.0 235.5L354.0 235.4L359.0 235.4L364.0 235.4L369.0 235.3L374.0 235.3L379.0 235.2L384.0 235.2L389.0 235.2L394.0 235.1L399.0 235.1L404.0 235.0L409.0 234.9L414.0 234.9L419.0 234.8L424.0 234.7L429.0 234.7L434.0 234.6L439.0 234.5L444.0 234.4L449.0 234.3L454.0 234.2L459.0 234.1L464.0 234.0L469.0 233.9L474.0 233.8L479.0 233.6L484.0 233.5L489.0 233.4L494.0 233.2L499.0 233.0L504.0 232.9L509.0 232.7L514.0 232.5L519.0 232.3L524.0 232.0L529.0 231.8L534.0 231.6L539.0 231.3L544.0 231.0L549.0 230.7L554.0 230.4L559.0 230.1L564.0 229.8L569.0 229.4L574.0 229.0L579.0 228.6L584.0 228.2L589.0 227.7L594.0 227.3L599.0 226.8L604.0 226.2L609.0 225.7L614.0 225.1L619.0 224.4L624.0 223.8L629.0 223.1L634.0 222.3L639.0 221.6L644.0 220.7L649.0 219.9L654.0 218.9L659.0 218.0L664.0 217.0"/>
<text class="th" x="642.849" y="210.786" text-anchor="end">1 in 100,000</text>
<circle class="f2" cx="524.206" cy="199.745" r="5"/>
<text class="t2" x="512.206" y="193.745" text-anchor="end">2,000 tests: 18%</text>
</svg>
<figcaption>Each curve is one per-test flake rate. A rate too small to notice on any single test still makes a large suite unreliable, which is why flakiness has to be measured on the suite rather than excused test by test.</figcaption>
</figure>

### Root Causes

| Cause | Symptom | Fix |
|-------|---------|-----|
| **Async waits by sleeping** | `sleep(0.1)` then assert; fails on a loaded CI machine | Await an explicit condition (poll with timeout, await the future, auto-retrying assertions) |
| **Order dependence / shared state** | Passes alone, fails in the suite (or the reverse) | Fresh fixtures, per-test transactions, no mutable globals; randomize order to expose it |
| **Ambient nondeterminism** | Fails at midnight, month end, DST change, or in another timezone | Inject clock, RNG, UUID source; pin timezone and locale |
| **Uncontrolled external services** | Fails when a shared staging database or live API changes or is slow | Hermetic per-run dependencies (containers, local stubs) |
| **Resource leaks** | Later tests fail on "port in use" or "too many open files" | Teardown that runs on failure; allocate ephemeral ports |
| **Real concurrency bugs** | Rare failures in code with threads or async tasks | Fix the production code: the test is right |

The last row matters: a "flaky" test is often a correct test catching a real, rare race in the product.

### Detect, Quarantine, Fix

Large organizations, Google and Microsoft among them, have published on managing flakiness at scale with the same basic loop:

```mermaid
stateDiagram-v2
    direction LR
    Healthy --> Suspected: fails, then passes on retry
    Suspected --> Quarantined: flakiness confirmed by reruns
    Quarantined --> Fixing: owner assigned, ticket filed
    Fixing --> Healthy: root cause fixed, passes N consecutive runs
    Quarantined --> Deleted: test no longer worth keeping
    note right of Quarantined
        still runs and reports,
        but does not block merges
    end note
```

Detection comes from rerunning failures and comparing (Playwright, for example, reports a test that fails and then passes on retry as "flaky"). To confirm a suspect, rerun it enough times to see its rate. A test that flakes 1% of the time passes 100 consecutive runs with probability $0.99^{100} \approx 37\%$, so showing with 95% confidence that a fix worked takes about 300 clean runs. Quarantine keeps the build trustworthy while the test is fixed; it must have an owner and a deadline, or it becomes a place where tests go to be forgotten. Blanket automatic retries without reporting are the anti-pattern: they hide flakiness exactly when it should be diagnosed.

## See Also

- [Advanced Testing](advanced-testing.html): contract, property-based, fuzz, mutation, end-to-end, load and chaos testing
- [Testing overview](./): the shape of the whole suite
- [Testing Distributed Systems](../distributed-systems/testing-distributed-systems.html): deterministic simulation and consistency checking
- [Database Design](../technology/database-design/): the constraints and isolation levels that integration tests exercise
