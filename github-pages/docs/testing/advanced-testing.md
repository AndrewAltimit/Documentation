---
layout: docs
title: "Testing: Advanced Strategies"
description: "Finding the bugs that examples miss: contracts, properties, fuzzing, mutation, load, chaos, and controlled exposure in production."
permalink: /docs/testing/advanced-testing.html
---

Once a codebase has solid example-based [unit and integration tests](unit-and-integration.html), the remaining bugs are harder to reach. They live in inputs nobody thought to write down, between two services that each pass their own tests, in the tail of the latency distribution, in failures that never occur in CI, or in the tests themselves. Each technique here is aimed at one of those places.

## Where These Techniques Fit

| Axis | Question | Techniques |
|------|----------|------------|
| Input space | Which inputs break the code? | Property-based testing, fuzzing |
| Test quality | Would the suite notice a bug? | Mutation testing |
| Service boundaries | Do independently deployed services still agree? | Contract testing |
| Whole system | Does the assembled product work, and did its output change? | End-to-end, snapshot, visual regression |
| Stress | What happens at peak load and in the tail? | Load, stress, spike, soak testing |
| Failure | What happens when infrastructure breaks? | Chaos engineering |
| Reality | Does it work on real traffic and data? | Feature flags, canaries, shadow traffic |

## Contract Testing

When services are deployed independently, a test that runs the real consumer against the real provider is slow, flaky, and pushes teams toward lock-step releases. **Contract testing** replaces it with two fast, independent checks against a shared artifact, the **contract**. The consumer verifies that it relies only on what the contract describes, and the provider verifies that it satisfies the contract. If both pass, the pair is compatible without ever being deployed together in a test.

### Consumer-Driven Contracts (Pact)

**Pact** is the most widely used implementation. In the consumer-driven style, the consumer defines the contract from what it actually uses:

```mermaid
sequenceDiagram
    participant C as Consumer CI (web-app)
    participant M as Pact mock provider
    participant B as Pact Broker
    participant P as Provider CI (user-service)
    C->>M: run consumer tests against mock
    M-->>C: record interactions
    C->>B: publish pact (consumer version, branch)
    B->>P: webhook: new pact to verify
    P->>P: set provider state, replay each request against real service
    P->>B: publish verification result (provider version)
    C->>B: can-i-deploy web-app to production?
    B-->>C: yes, if every relevant pact is verified
```

The consumer test uses the `Pact` class, which has meant the V4 specification API since Pact JS 16:

```javascript
// Consumer side (Pact JS): the contract is derived from what the consumer uses
import { Pact, MatchersV3 } from '@pact-foundation/pact';
const { like, eachLike } = MatchersV3;

const provider = new Pact({ consumer: 'web-app', provider: 'user-service' });

it('fetches a user', () =>
  provider
    .addInteraction()
    .given('a user with id 42 exists')              // provider state
    .uponReceiving('a request for user 42')
    .withRequest('GET', '/users/42')
    .willRespondWith(200, (b) => {
      b.headers({ 'Content-Type': 'application/json' });
      // Matchers assert type and shape, not literal values
      b.jsonBody({ id: like(42), name: like('Ada Lovelace'), roles: eachLike('admin') });
    })
    .executeTest(async (mockServer) => {
      const user = await getUser(mockServer.url, 42); // real client code
      expect(user.name).toBe('Ada Lovelace');
    }));
// Produces a pact file: web-app-user-service.json
```

The provider replays the pacts against its running implementation, using **state handlers** to set up each interaction's preconditions:

```javascript
// Provider side (Pact JS)
import { Verifier } from '@pact-foundation/pact';

await new Verifier({
  provider: 'user-service',
  providerBaseUrl: 'http://localhost:8080',
  pactBrokerUrl: 'https://broker.example.com',
  consumerVersionSelectors: [{ mainBranch: true }, { deployedOrReleased: true }],
  stateHandlers: {
    'a user with id 42 exists': () => db.users.insert({ id: 42, name: 'Ada Lovelace', roles: ['admin'] }),
  },
  publishVerificationResult: process.env.CI === 'true',
  providerVersion: process.env.GIT_SHA,
  providerVersionBranch: process.env.GIT_BRANCH,
}).verifyProvider();
```

Key properties:

- **Contracts contain only what consumers use.** The provider can add fields and endpoints freely; only removing or changing something a consumer depends on breaks verification.
- **Matchers, not literals.** `like`, `eachLike`, `regex`, `integer`, and `datetime` assert type and structure. A contract pinned to literal seed data would break on every data change.
- **Consumer version selectors** choose which pacts the provider verifies, typically the consumer's main branch plus whatever is currently deployed or released.

### The Deployment Gate: `can-i-deploy`

The broker records which versions of each application have verified which contracts, and which versions are deployed in each environment. Before deploying, a pipeline asks whether the new version is compatible with everything already there:

```bash
pact-broker can-i-deploy \
  --pacticipant user-service --version "$GIT_SHA" \
  --to-environment production
# non-zero exit blocks the deploy if any contract with a deployed consumer is unverified or failing
pact-broker record-deployment \
  --pacticipant user-service --version "$GIT_SHA" --environment production
```

### Provider-Driven and Schema-Based Contracts

In **bi-directional** (schema-based) contract testing, supported by PactFlow, the provider publishes its OpenAPI document along with evidence that its implementation conforms to it, consumers publish their pacts, and the broker checks that each pact is a compatible subset of the schema. This scales to providers with many consumers and an existing spec, at the cost of verifying the *documented* surface rather than behavior in specific provider states. For gRPC and GraphQL, schema-compatibility checkers (such as `buf breaking` for Protobuf) cover much of the same ground. Contract testing complements the [API design](../api-design/) discipline of versioning and additive change; it does not replace it.

## Property-Based Testing

An example-based test asserts that one input produces one output. A **property-based test** (PBT) states a property that must hold for *all* inputs in a domain, and a framework generates hundreds of inputs trying to falsify it. Instead of "sorting `[3, 1]` gives `[1, 3]`" you write "for every list, sorting preserves the elements and yields ascending order."

### Finding Properties

The hard part is stating properties. Reusable patterns:

| Pattern | Form | Examples |
|---------|------|----------|
| Round trip | `decode(encode(x)) == x` | Serialization, compression, parsers and printers |
| Invariant | Some fact about the output holds for any input | Sorting preserves length and multiset of elements; a balanced tree stays balanced |
| Idempotence | `f(f(x)) == f(x)` | Normalization, deduplication, formatting, `PUT` handlers |
| Oracle / model | `fast(x) == reference(x)` | Optimized implementation vs. a simple, obviously correct one |
| Metamorphic | A relation between outputs for related inputs | Adding a filter never *adds* search results; permuting rows doesn't change an aggregate |
| Algebraic | Commutativity, associativity, identity | Merge functions, CRDTs, set operations |

Metamorphic properties are especially useful when no oracle exists, as in numerical code, search ranking and ML models, because they relate outputs to each other instead of to a known right answer.

### Hypothesis (Python)

```python
import json
from hypothesis import given, strategies as st

@given(st.lists(st.integers()))
def test_json_roundtrip(xs):
    assert json.loads(json.dumps(xs)) == xs

@given(st.lists(st.integers()))
def test_sort_properties(xs):
    s = sorted(xs)
    assert len(s) == len(xs)                       # invariant
    assert all(a <= b for a, b in zip(s, s[1:]))   # ordered
    assert sorted(s) == s                          # idempotent

@st.composite
def users(draw):
    return User(id=draw(st.integers(min_value=1)),
                name=draw(st.text(min_size=1)),
                age=draw(st.integers(min_value=0, max_value=130)))

@given(users())
def test_user_serialization_roundtrip(u):
    assert User.from_dict(u.to_dict()) == u
```

Hypothesis stores every failing example in a local database and replays it first on the next run, so a found bug stays reproduced until fixed.

### Shrinking

A counterexample found at random is usually large and noisy. **Shrinking** repeatedly simplifies it (dropping elements, moving numbers toward zero, shortening strings) for as long as the property still fails, then reports the smallest case. Take a run-length codec with a subtle bug:

```python
import re
from itertools import groupby
from hypothesis import given, strategies as st

def encode(s):
    return "".join(f"{len(list(g))}{c}" for c, g in groupby(s))

def decode(t):
    return "".join(c * int(n) for n, c in re.findall(r"(\d)(\D)", t))

runs = st.lists(st.tuples(st.sampled_from("abc"), st.integers(1, 30)))
strings = runs.map(lambda rs: "".join(c * n for c, n in rs))

@given(strings)
def test_roundtrip(s):
    assert decode(encode(s)) == s
```

<figure class="fig">
<svg viewBox="0 0 720 256" role="img" aria-label="Eight successively smaller failing strings, from 27 letters down to ten letters a">
<text class="t2" x="20" y="24">run</text>
<text class="t2" x="70" y="24">smallest failing input so far</text>
<text class="t2" x="700" y="24" text-anchor="end">encodes to</text>
<text class="th" x="40" y="51" text-anchor="middle">3</text>
<rect class="w1" x="70" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="89" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="108" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="127" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="146" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="165" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="184" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="203" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="222" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="241" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="260" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="279" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="287.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="298" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="306.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="317" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="325.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="336" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="344.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="355" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="363.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="374" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="382.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="393" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="401.5" y="50.5" text-anchor="middle">b</text>
<rect class="w1" x="412" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="420.5" y="50.5" text-anchor="middle">b</text>
<rect class="w2" x="431" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="439.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="450" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="458.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="469" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="477.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="488" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="496.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="507" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="515.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="526" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="534.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="545" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="553.5" y="50.5" text-anchor="middle">c</text>
<rect class="w2" x="564" y="36" width="17" height="20" rx="2"/>
<text class="t2" x="572.5" y="50.5" text-anchor="middle">c</text>
<text class="tm" x="700" y="51" text-anchor="end">19b8c</text>
<text class="th" x="40" y="78" text-anchor="middle">6</text>
<rect class="w1" x="70" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="89" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="108" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="127" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="146" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="165" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="184" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="203" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="222" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="241" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="260" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="279" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="287.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="298" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="306.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="317" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="325.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="336" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="344.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="355" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="363.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="374" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="382.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="393" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="401.5" y="77.5" text-anchor="middle">b</text>
<rect class="w1" x="412" y="63" width="17" height="20" rx="2"/>
<text class="t2" x="420.5" y="77.5" text-anchor="middle">b</text>
<text class="tm" x="700" y="78" text-anchor="end">19b</text>
<text class="th" x="40" y="105" text-anchor="middle">11</text>
<rect class="w3" x="70" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="89" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="108" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="127" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="146" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="165" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="184" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="203" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="222" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="241" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="260" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="279" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="287.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="298" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="306.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="317" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="325.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="336" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="344.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="355" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="363.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="374" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="382.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="393" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="401.5" y="104.5" text-anchor="middle">a</text>
<rect class="w3" x="412" y="90" width="17" height="20" rx="2"/>
<text class="t2" x="420.5" y="104.5" text-anchor="middle">a</text>
<text class="tm" x="700" y="105" text-anchor="end">19a</text>
<text class="th" x="40" y="132" text-anchor="middle">14</text>
<rect class="w3" x="70" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="89" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="108" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="127" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="146" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="165" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="184" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="203" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="222" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="241" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="260" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="279" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="287.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="298" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="306.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="317" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="325.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="336" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="344.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="355" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="363.5" y="131.5" text-anchor="middle">a</text>
<rect class="w3" x="374" y="117" width="17" height="20" rx="2"/>
<text class="t2" x="382.5" y="131.5" text-anchor="middle">a</text>
<text class="tm" x="700" y="132" text-anchor="end">17a</text>
<text class="th" x="40" y="159" text-anchor="middle">16</text>
<rect class="w3" x="70" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="89" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="108" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="127" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="146" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="165" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="184" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="203" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="222" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="241" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="260" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="279" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="287.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="298" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="306.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="317" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="325.5" y="158.5" text-anchor="middle">a</text>
<rect class="w3" x="336" y="144" width="17" height="20" rx="2"/>
<text class="t2" x="344.5" y="158.5" text-anchor="middle">a</text>
<text class="tm" x="700" y="159" text-anchor="end">15a</text>
<text class="th" x="40" y="186" text-anchor="middle">17</text>
<rect class="w3" x="70" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="89" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="108" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="127" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="146" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="165" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="184" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="203" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="222" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="241" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="260" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="279" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="287.5" y="185.5" text-anchor="middle">a</text>
<rect class="w3" x="298" y="171" width="17" height="20" rx="2"/>
<text class="t2" x="306.5" y="185.5" text-anchor="middle">a</text>
<text class="tm" x="700" y="186" text-anchor="end">13a</text>
<text class="th" x="40" y="213" text-anchor="middle">18</text>
<rect class="w3" x="70" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="89" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="108" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="127" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="146" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="165" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="184" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="203" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="222" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="241" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="212.5" text-anchor="middle">a</text>
<rect class="w3" x="260" y="198" width="17" height="20" rx="2"/>
<text class="t2" x="268.5" y="212.5" text-anchor="middle">a</text>
<text class="tm" x="700" y="213" text-anchor="end">11a</text>
<text class="th" x="40" y="240" text-anchor="middle">19</text>
<rect class="w3" x="70" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="78.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="89" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="97.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="108" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="116.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="127" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="135.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="146" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="154.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="165" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="173.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="184" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="192.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="203" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="211.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="222" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="230.5" y="239.5" text-anchor="middle">a</text>
<rect class="w3" x="241" y="225" width="17" height="20" rx="2"/>
<text class="t2" x="249.5" y="239.5" text-anchor="middle">a</text>
<text class="tm" x="700" y="240" text-anchor="end">10a</text>
<text class="th" x="290" y="240">nine letters pass, ten fail</text>
</svg>
<figcaption>A real run (Hypothesis 6.177, seed 3). The third generated input fails; sixteen more runs reduce 27 letters of two kinds to ten of one. The minimal case points straight at the bug: a two-digit count.</figcaption>
</figure>

The generator matters as much as the property. With the obvious strategy, `st.text(alphabet="abc")`, the same test passed in all 200 seeded runs of 100 examples we tried, because strings of independent letters almost never contain ten in a row. If a property never fails, check that the generator reaches the interesting region: `hypothesis.event()` and `target()` exist for this.

### Stateful (Model-Based) Testing

Stateful PBT generates *sequences of operations* against a system and an executable model, and checks they agree after every step. It finds bugs that need a specific history, such as a storage engine that misbehaves only after a particular sequence of writes, deletes and compactions.

```python
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant
from hypothesis import strategies as st

class KVStoreMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.real = KVStore()     # system under test
        self.model = {}           # obviously correct model

    @rule(k=st.text(), v=st.integers())
    def put(self, k, v):
        self.real.put(k, v)
        self.model[k] = v

    @rule(k=st.text())
    def delete(self, k):
        self.real.delete(k)
        self.model.pop(k, None)

    @invariant()
    def agrees_with_model(self):
        assert dict(self.real.items()) == self.model

TestKVStore = KVStoreMachine.TestCase
```

### Frameworks

PBT began with **QuickCheck** for Haskell (Claessen and Hughes, 2000), where types derive generators almost for free:

```haskell
prop_reverseInvolution :: [Int] -> Bool
prop_reverseInvolution xs = reverse (reverse xs) == xs
-- quickCheck prop_reverseInvolution  ==>  +++ OK, passed 100 tests.
```

| Language | Libraries |
|----------|-----------|
| Python | Hypothesis |
| JavaScript / TypeScript | fast-check |
| Java / Kotlin | jqwik, Kotest property testing |
| Rust | proptest, quickcheck |
| Go | `rapid`, gopter |
| Scala / .NET / Erlang | ScalaCheck, FsCheck / CsCheck, PropEr |

Stateful PBT applied to distributed systems, with simulated networks and injected faults, is covered in [Testing Distributed Systems](../distributed-systems/testing-distributed-systems.html#property-based-testing).

## Fuzzing

**Fuzzing** feeds a program large volumes of generated, often malformed input and watches for crashes, hangs, memory-safety violations, and failed assertions. Where property-based tests usually target logical properties with hand-written generators, fuzzers target *robustness* and generate inputs largely automatically, evolving them toward unexplored code.

### Coverage-Guided Fuzzing

Modern fuzzers instrument the target to record which branches each input reaches, and keep inputs that reach new code as seeds for further mutation:

```mermaid
flowchart LR
    Corpus[("Corpus<br/>seed inputs")] --> Pick["Pick input"]
    Pick --> Mutate["Mutate<br/>bit flips, splices,<br/>dictionary tokens"]
    Mutate --> Run["Run instrumented target<br/>(with sanitizers)"]
    Run -->|"crash, hang,<br/>sanitizer report"| Crash["Save reproducer,<br/>minimize"]
    Run -->|"new coverage"| Corpus
    Run -->|"nothing new"| Pick
```

The feedback is what makes this work. Suppose a parser rejects anything that does not start with the four bytes `FUZZ`, checked one byte at a time. Blind random input gets past the check once in $2^{32} \approx 4.3$ billion tries. A coverage-guided fuzzer that changes one random byte at a time needs about $4 \times 256 = 1{,}024$ tries to get the next byte right, sees a new branch, saves that input and continues from it. All four bytes take about 4,096 tries. (A single 32-bit comparison gives no such staircase, which is why fuzzers also split comparisons and record their operands.)

Go has coverage-guided fuzzing built into its toolchain:

```go
// go test -fuzz=FuzzParseConfig -fuzztime=60s
func FuzzParseConfig(f *testing.F) {
    f.Add([]byte("key = value\n"))   // seed corpus
    f.Add([]byte("[section]\n"))
    f.Fuzz(func(t *testing.T, data []byte) {
        cfg, err := ParseConfig(data)
        if err != nil {
            return // rejecting bad input is fine; panicking is the bug
        }
        // Property: anything that parses must survive a round trip
        again, err := ParseConfig(cfg.Marshal())
        if err != nil || !again.Equal(cfg) {
            t.Errorf("round trip failed for %q", data)
        }
    })
}
```

Failing inputs are written to `testdata/fuzz/FuzzParseConfig/` and replayed by plain `go test` as regression tests from then on.

### Sanitizers

Without instrumentation, a fuzzer only notices bugs that crash outright. Compiling the target with **sanitizers** turns silent corruption into immediate, diagnosable failures: **AddressSanitizer** (out-of-bounds access, use-after-free), **UndefinedBehaviorSanitizer** (integer overflow, invalid shifts, misaligned pointers), and **MemorySanitizer** (reads of uninitialized memory). This combination is why fuzzing is a primary technique for finding exploitable bugs in C and C++ code.

### Structure-Aware Fuzzing

Byte-level mutation wastes most executions on inputs that fail the first validity check. **Structure-aware** fuzzers generate inputs that are already syntactically valid (protobuf messages via `libprotobuf-mutator`, typed values via Rust's `arbitrary` crate or libFuzzer's `FuzzedDataProvider`, grammar-based generators for languages), so that effort goes into semantic logic. At that point a fuzzer is effectively a coverage-guided property-based tester.

### Tooling

| Tool | Targets | Notes |
|------|---------|-------|
| AFL++ | C/C++, binaries (QEMU / Frida modes) | Actively developed community successor to AFL |
| libFuzzer | C/C++ (in-process, LLVM) | In maintenance mode: bug fixes only; its authors moved to Centipede, now part of Google's FuzzTest |
| FuzzTest | C++ | Google's property-style fuzzing framework integrated with GoogleTest |
| Go native fuzzing | Go | `testing.F`, since Go 1.18 |
| cargo-fuzz | Rust | libFuzzer-based; pairs with `arbitrary` |
| Atheris | Python (and native extensions) | Coverage-guided, libFuzzer-based |
| Jazzer | JVM | Coverage-guided; also detects injection-style bugs |
| OSS-Fuzz / ClusterFuzzLite | Open-source projects / your own CI | Continuous fuzzing infrastructure from Google; ClusterFuzzLite runs in CI |

**OSS-Fuzz** has run continuous fuzzing for over a thousand open-source projects and found many thousands of bugs, a large share of them security vulnerabilities in parsers, codecs, and network stacks. Since 2023 Google has also used LLMs to write fuzz harnesses for OSS-Fuzz projects, and in November 2024 reported 26 new vulnerabilities found this way, one of them in OpenSSL (CVE-2024-9143).

## Mutation Testing

Coverage says whether a test *executed* a line; it cannot say whether a test would *notice a bug* on that line. **Mutation testing** measures that directly: it grades the test suite itself.

### How It Works

The tool creates **mutants**, copies of the program with one small fault each, and runs the relevant tests against every mutant:

```mermaid
flowchart LR
    Src["Source"] --> Gen["Generate mutants<br/>swap operators,<br/>negate condition,<br/>delete statement,<br/>return constant"]
    Gen --> Run["Run tests covering<br/>each mutant"]
    Run -->|"some test fails"| Killed["Killed<br/>fault detected"]
    Run -->|"all tests pass"| Survived["Survived<br/>coverage without verification"]
    Run -->|"no test covers it"| NoCov["No coverage"]
    Survived --> Review{"Review"}
    Review -->|"real gap"| Add["Add or strengthen assertion"]
    Review -->|"behavior identical"| Equiv["Equivalent mutant, ignore"]
```

$$
\text{mutation score} = \frac{\text{killed mutants}}{\text{total mutants} - \text{equivalent mutants}}
$$

A surviving mutant is a precise, actionable finding: this exact change to this exact line went unnoticed.

```python
def apply_discount(price, pct):
    if pct > 50:
        pct = 50
    return price * (1 - pct / 100)
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 310" role="img" aria-label="Seven mutants of apply_discount against three test suites, showing which are killed and which survive">
<text class="th" x="14" y="42">Mutant</text>
<text class="th" x="366" y="24" text-anchor="middle">Suite 1</text>
<text class="t2" x="366" y="42" text-anchor="middle">(100, 10) == 90</text>
<text class="th" x="498" y="24" text-anchor="middle">Suite 2</text>
<text class="t2" x="498" y="42" text-anchor="middle">+ (100, 50) == 50</text>
<text class="th" x="630" y="24" text-anchor="middle">Suite 3</text>
<text class="t2" x="630" y="42" text-anchor="middle">+ (100, 51) == 50</text>
<text class="tm" x="14" y="72">pct &gt;= 50</text>
<text class="t2" x="142" y="72">replace &gt; with &gt;=</text>
<rect class="box" x="302" y="54" width="128" height="27" rx="3"/>
<text class="t2" x="366" y="72" text-anchor="middle">equivalent</text>
<rect class="box" x="434" y="54" width="128" height="27" rx="3"/>
<text class="t2" x="498" y="72" text-anchor="middle">equivalent</text>
<rect class="box" x="566" y="54" width="128" height="27" rx="3"/>
<text class="t2" x="630" y="72" text-anchor="middle">equivalent</text>
<text class="tm" x="14" y="104">pct &lt; 50</text>
<text class="t2" x="142" y="104">replace &gt; with &lt;</text>
<rect class="w2" x="302" y="86" width="128" height="27" rx="3"/>
<text class="th" x="366" y="104" text-anchor="middle">killed</text>
<rect class="w2" x="434" y="86" width="128" height="27" rx="3"/>
<text class="th" x="498" y="104" text-anchor="middle">killed</text>
<rect class="w2" x="566" y="86" width="128" height="27" rx="3"/>
<text class="th" x="630" y="104" text-anchor="middle">killed</text>
<text class="tm" x="14" y="136">pct &gt; 51</text>
<text class="t2" x="142" y="136">50 to 51 in the test</text>
<rect class="box" x="302" y="118" width="128" height="27" rx="3"/>
<text class="t2" x="366" y="136" text-anchor="middle">survived</text>
<rect class="box" x="434" y="118" width="128" height="27" rx="3"/>
<text class="t2" x="498" y="136" text-anchor="middle">survived</text>
<rect class="w2" x="566" y="118" width="128" height="27" rx="3"/>
<text class="th" x="630" y="136" text-anchor="middle">killed</text>
<text class="tm" x="14" y="168">pct = 51</text>
<text class="t2" x="142" y="168">50 to 51 in the clamp</text>
<rect class="box" x="302" y="150" width="128" height="27" rx="3"/>
<text class="t2" x="366" y="168" text-anchor="middle">survived</text>
<rect class="box" x="434" y="150" width="128" height="27" rx="3"/>
<text class="t2" x="498" y="168" text-anchor="middle">survived</text>
<rect class="w2" x="566" y="150" width="128" height="27" rx="3"/>
<text class="th" x="630" y="168" text-anchor="middle">killed</text>
<text class="tm" x="14" y="200">delete clamp</text>
<text class="t2" x="142" y="200">remove pct = 50</text>
<rect class="box" x="302" y="182" width="128" height="27" rx="3"/>
<text class="t2" x="366" y="200" text-anchor="middle">survived</text>
<rect class="box" x="434" y="182" width="128" height="27" rx="3"/>
<text class="t2" x="498" y="200" text-anchor="middle">survived</text>
<rect class="w2" x="566" y="182" width="128" height="27" rx="3"/>
<text class="th" x="630" y="200" text-anchor="middle">killed</text>
<text class="tm" x="14" y="232">1 + pct/100</text>
<text class="t2" x="142" y="232">- to +</text>
<rect class="w2" x="302" y="214" width="128" height="27" rx="3"/>
<text class="th" x="366" y="232" text-anchor="middle">killed</text>
<rect class="w2" x="434" y="214" width="128" height="27" rx="3"/>
<text class="th" x="498" y="232" text-anchor="middle">killed</text>
<rect class="w2" x="566" y="214" width="128" height="27" rx="3"/>
<text class="th" x="630" y="232" text-anchor="middle">killed</text>
<text class="tm" x="14" y="264">price / (...)</text>
<text class="t2" x="142" y="264">* to /</text>
<rect class="w2" x="302" y="246" width="128" height="27" rx="3"/>
<text class="th" x="366" y="264" text-anchor="middle">killed</text>
<rect class="w2" x="434" y="246" width="128" height="27" rx="3"/>
<text class="th" x="498" y="264" text-anchor="middle">killed</text>
<rect class="w2" x="566" y="246" width="128" height="27" rx="3"/>
<text class="th" x="630" y="264" text-anchor="middle">killed</text>
<text class="th" x="14" y="298">Score (one equivalent)</text>
<text class="th" x="366" y="298" text-anchor="middle">3 of 6 = 50%</text>
<text class="th" x="498" y="298" text-anchor="middle">3 of 6 = 50%</text>
<text class="th" x="630" y="298" text-anchor="middle">6 of 6 = 100%</text>
</svg>
<figcaption>Every cell was computed by running the mutant. The first suite already executes the comparison and the return line, and the second adds the boundary value that looks most careful, but neither notices the clamp being deleted. One test just past the boundary kills everything that can be killed.</figcaption>
</figure>

### Cost and the Equivalent-Mutant Problem

Mutation testing is expensive, roughly one test run per mutant, so tools restrict each mutant to the tests that cover it, run in parallel, and support **incremental** mode that only mutates changed code. A common CI pattern is mutation testing on the diff of each pull request, with a full run nightly or weekly on critical modules.

Some mutants are **equivalent**: they change the code without changing behavior. `pct >= 50` above is one, because clamping 50 to 50 does nothing. No test can kill them, and detecting them is undecidable in general. Treat the score as a guide rather than a target, and review survivors instead of chasing 100%.

| Language | Tools |
|----------|-------|
| Java / JVM | PIT (Pitest) |
| JavaScript / TypeScript, C#, Scala | Stryker (StrykerJS, Stryker.NET, Stryker4s) |
| Python | mutmut, cosmic-ray |
| Rust | cargo-mutants |
| C / C++ | Mull |
| Go | go-mutesting, Gremlins |

## End-to-End and Snapshot Testing

### End-to-End Tests

**End-to-end (E2E) tests** drive the assembled system as a user would, through a real browser or the public API, against real backends. They catch integration gaps that lower levels structurally miss: a broken redirect, a CORS misconfiguration, a front-end/back-end field mismatch, a missing environment variable in the deployed build.

```javascript
// Playwright
import { test, expect } from '@playwright/test';

test('user can sign in and reach the dashboard', async ({ page }) => {
  await page.goto('/login');
  await page.getByLabel('Email').fill('ada@example.com');
  await page.getByLabel('Password').fill('correct-horse');
  await page.getByRole('button', { name: 'Sign in' }).click();
  // Web-first assertions retry until they pass or time out
  await expect(page).toHaveURL('/dashboard');
  await expect(page.getByRole('heading', { name: 'Welcome, Ada' })).toBeVisible();
});
```

Keeping E2E suites reliable:

- Use **auto-waiting, auto-retrying assertions** (Playwright, Cypress) instead of fixed sleeps.
- Select elements by **role or label**, which is what users and assistive technology see, or by a test ID, rather than by CSS paths that change with styling.
- Give each test its own data (create a fresh account via the API in setup) so parallel runs don't collide; log in once and reuse the authenticated storage state.
- Keep the suite **small**: critical user journeys only. Use traces (Playwright's trace viewer) to debug failures instead of re-running blind.

### Snapshot Testing

**Snapshot testing** stores a serialized output on first run and fails when later output differs. It gives broad, cheap coverage for anything serializable: rendered component markup, API responses, generated code, CLI output, compiler IR.

```javascript
import { render } from '@testing-library/react';

test('renders the invoice', () => {
  const { asFragment } = render(<Invoice amount={42} customer="Ada" />);
  expect(asFragment()).toMatchSnapshot();   // stored in __snapshots__/
});

test('formats a currency amount', () => {
  // Inline snapshots live in the test file and are easier to review
  expect(formatAmount(1234.5, 'EUR')).toMatchInlineSnapshot(`"€1,234.50"`);
});
```

(React's own `react-test-renderer` is deprecated as of React 19; the React team recommends React Testing Library for rendering in tests.)

The weakness is **rubber-stamping**: when a snapshot fails, the easy path is to re-record it without reading the diff, silently accepting a regression. Keep snapshots small and focused, review snapshot diffs in code review like any other change, scrub volatile values (timestamps, IDs), and prefer explicit assertions for anything with a precise expected value. Language-agnostic equivalents include `insta` (Rust), `syrupy` (Python), and golden-file tests (common in Go).

**Visual regression testing** (Playwright's `toHaveScreenshot`, Chromatic, Percy) compares rendered pixels instead, catching CSS and layout regressions that markup snapshots miss. Run it in a pinned browser and OS image; font rendering differences between machines are the main source of false positives.

## Load and Performance Testing

Functional tests ask whether the system is correct; **performance tests** ask whether it stays correct, fast, and available under realistic and extreme load.

| Test type | Question | Method |
|-----------|----------|--------|
| Load | Does it meet SLOs at expected peak? | Hold expected peak traffic; check latency and error SLOs |
| Stress | Where and how does it break? | Ramp beyond capacity; observe the failure mode and recovery |
| Spike | Does it survive sudden surges? | Step load up sharply, then down |
| Soak / endurance | Does it degrade over time? | Moderate load for hours; look for leaks, growing queues, disk fill |
| Scalability | Does adding capacity add throughput? | Measure throughput as instances are added |

### Measure the Tail, and Avoid Coordinated Omission

Report **percentiles**, not averages: the mean hides the slow requests that users complain about. Fan-out makes this worse, because a request that waits for 100 backends, each slow 1% of the time, is slow with probability $1 - 0.99^{100} \approx 63\%$ (try it in [Reading percentiles](../observability/metrics.html#reading-percentiles)).

**Coordinated omission** (the name is Gil Tene's) is the classic measurement bug. A *closed-loop* generator has a fixed number of virtual users, each of which waits for a response before sending again. When the system stalls, the generator politely stops sending, so the requests that real users would have made during the stall are never recorded as slow. An *open-loop* generator schedules requests at a fixed arrival rate regardless of responses, and measures each one from the moment it was due.

{% include lab.html id="coordinated-omission" title="One freeze, two verdicts" caption="Both generators test the same server through the same three-second freeze. The closed loop records one slow request per connection and reports a p99 of 2 ms. The open loop records hundreds. Raise the number of connections and the closed loop slowly becomes honest. Then go back to four connections and shorten the freeze to half a second: the closed loop still says 2 ms, the open loop about 260 ms." %}

Closed loops are right when the real clients are a fixed pool of workers. For traffic from independent users, use an open one.

### Tools

**k6** (Grafana Labs; JavaScript scripts, Go engine, now in its 2.x release line) expresses SLOs as **thresholds** that fail the run, and therefore the CI job, when breached:

```javascript
import http from 'k6/http';
import { check } from 'k6';

export const options = {
  scenarios: {
    steady: {
      executor: 'constant-arrival-rate',   // open model
      rate: 500, timeUnit: '1s', duration: '5m',
      preAllocatedVUs: 100, maxVUs: 500,
    },
  },
  thresholds: {
    http_req_duration: ['p(95)<300', 'p(99)<800'],
    http_req_failed: ['rate<0.01'],
  },
};

export default function () {
  const res = http.get('https://api.example.com/products');
  check(res, { 'status is 200': (r) => r.status === 200 });
}
```

**Locust** defines users as Python classes, which suits stateful journeys:

```python
from locust import HttpUser, task, between

class Shopper(HttpUser):
    wait_time = between(1, 3)            # think time

    def on_start(self):
        self.client.post("/login", json={"user": "ada", "pass": "x"})

    @task(3)                             # browsing is 3x as common as checkout
    def browse(self):
        self.client.get("/products")

    @task(1)
    def checkout(self):
        self.client.post("/cart/checkout", json={"item": 42})
```

| Tool | Scripting | Load model | Notes |
|------|-----------|-----------|-------|
| k6 | JavaScript | Open and closed executors | Thresholds as CI gates; browser module for front-end metrics |
| Locust | Python | Closed (users with wait time) | Easy distributed workers; expressive user journeys |
| Gatling | Java, Kotlin, Scala, JavaScript DSLs | Open and closed injection profiles | Detailed HTML reports |
| Apache JMeter | GUI / XML test plans | Thread groups (closed); plugins for arrival rate | Broad protocol support (HTTP, JDBC, JMS); mature enterprise tooling |
| wrk2, Vegeta | CLI | Constant rate (open) | Quick HTTP benchmarks with correct latency measurement |

Whatever the tool, generate realistic, skewed traffic (real access patterns are rarely uniform), test in an environment that resembles production, and collect server-side metrics (CPU, memory, connection pools, GC, queue depth) alongside client latency, so that you find the bottleneck and not just the symptom. See [Performance Optimization](../optimization/) for analyzing the results.

## Chaos Engineering

**Chaos engineering** deliberately injects failures into a system, often in production, to verify that it tolerates them before they happen for real. Many severe outages are failures of *recovery* paths (a failover that was never exercised, retries that amplify load, a timeout that cascades), and the only way to exercise a recovery path is to trigger the failure.

### The Experiment Loop

A chaos experiment is run like a hypothesis test, which distinguishes it from breaking things at random:

```mermaid
flowchart LR
    SS["Define steady state<br/>(e.g. checkout success ≥ 99.5%,<br/>p99 under 400 ms)"] --> H["Hypothesize it holds<br/>under a specific fault"]
    H --> I["Inject fault into smallest<br/>blast radius: one instance,<br/>one AZ, 1% of traffic"]
    I --> M{"Steady state<br/>held?"}
    M -->|yes| E["Expand blast radius,<br/>automate the experiment"]
    M -->|"no: abort"| F["Fix the weakness,<br/>update runbooks and alerts"]
    E --> H
    F --> H
```

### Faults and Tooling

| Fault | Real incident it simulates | Tools |
|-------|----------------------------|-------|
| Kill instance / pod / process | Crash, host loss, scale-in | Chaos Monkey, `kubectl delete pod`, LitmusChaos, Chaos Mesh |
| Add latency or errors to calls | Slow or failing dependency | Toxiproxy, Istio / Envoy fault injection |
| Partition or degrade the network | Switch failure, AZ isolation, packet loss | `tc netem`, Chaos Mesh, Toxiproxy |
| Exhaust CPU, memory, disk | Leak, noisy neighbor, full volume | stress-ng, Gremlin |
| Fail a zone or managed service | Cloud provider incident | AWS Fault Injection Service, Azure Chaos Studio |

Netflix's **Chaos Monkey**, which terminates production instances during business hours when engineers are present, popularized the practice. **LitmusChaos** and **Chaos Mesh** are CNCF projects for Kubernetes; **Gremlin** is a commercial platform; AWS and Azure offer managed fault-injection services with stop conditions.

### Safety and Game Days

Chaos in production is responsible only with guardrails: a minimal initial blast radius, automatic **stop conditions** tied to the steady-state metrics, a manual abort, and scheduling when responders are available. Teams often start with **game days**, supervised exercises in which a failure is injected and the team practices detection and response. Their output is frequently a fixed alert, dashboard, or runbook rather than a code change. Fault injection across many interacting nodes is covered in depth in [Testing Distributed Systems](../distributed-systems/testing-distributed-systems.html#chaos-engineering).

## Testing in Production

Some bugs only exist in production: real traffic mixes, real data skew, real third-party behavior, real scale. **Testing in production** accepts that staging is always a lower-fidelity copy, and adds the controls (incremental exposure, observability, fast rollback) that make production exposure safe.

### Feature Flags

A **feature flag** separates *deploying* code from *releasing* it. Code ships dark behind a flag and is enabled at runtime for chosen audiences without redeploying:

```python
if flags.is_enabled("new-checkout-flow", user=current_user):
    return new_checkout(cart)
return legacy_checkout(cart)
```

Flags provide **kill switches** (turn a feature off in seconds), **progressive rollout** (employees, then 1%, 10%, 100%), and support **trunk-based development** (merge unfinished work behind an off flag). **OpenFeature**, a CNCF project, defines a vendor-neutral flag-evaluation API with SDKs for most languages, so application code does not depend on a particular flag vendor. Flags multiply the number of code paths, so each needs an owner and a removal date; stale flags are technical debt.

### Canary Releases

A **canary release** sends a small share of real traffic to the new version and compares it with the stable version on the same traffic at the same time:

```mermaid
flowchart LR
    U["Production traffic"] --> R["Router / service mesh"]
    R -->|"95%"| S["Stable v1"]
    R -->|"5%"| C["Canary v2"]
    S --> A{"Automated analysis:<br/>error rate, p99,<br/>business KPIs<br/>v2 vs v1"}
    C --> A
    A -->|"healthy"| P["Promote: 25% → 50% → 100%"]
    A -->|"regressed"| RB["Roll back: 100% to v1"]
```

Tools such as **Argo Rollouts**, **Flagger**, and **Spinnaker** (with Kayenta) automate the analysis and the promote-or-rollback decision. Comparing against the concurrent baseline controls for time-of-day and traffic-mix effects that make before/after comparisons unreliable.

A canary can only see regressions large enough to stand out from noise in the traffic it receives. To detect a rise in error rate from $p_1$ to $p_2$ with 80% power at 5% significance, each side needs roughly

$$
n \approx \frac{7.85 \, (p_1 + p_2)}{(p_2 - p_1)^2}
$$

requests. Going from 0.1% to 0.2% needs about 23,500. A 5% canary of a service that handles 100 requests per second receives 5 per second and takes about 78 minutes to see that many. A ten-minute canary at that traffic would miss it more often than not.

### Related Techniques

| Technique | How it works | Trade-off |
|-----------|--------------|-----------|
| Blue-green deployment | Two full environments; switch all traffic at once | Instant rollback, but no gradual exposure; double capacity during switch |
| Shadow (mirrored) traffic | Copy live requests to the new version and discard its responses | Zero user impact; side effects (writes, emails) must be suppressed |
| A/B testing | Split users between variants to measure a product metric | Same machinery as canaries, but the goal is a business decision, not regression detection |
| Synthetic monitoring | Scripted user journeys run continuously against production | Detects breakage between deploys; covers only scripted paths |

All of these depend on [observability](../observability/): they are only safe if the steady-state signal is visible in real time and tied to automatic rollback.

## AI-Assisted Test Generation

Large language models are increasingly used to write tests, with results that depend heavily on how their output is checked. Generated tests that are only required to *pass* tend to encode whatever the code currently does, bugs included, and add coverage without adding verification. The more robust approaches couple generation to an objective signal:

- **Mutation-guided generation.** Meta's ACH system (2025) has an LLM generate realistic faults of a kind engineers are concerned about, then generate tests and keep only those that pass on the real code and fail on the mutant, so every kept test catches at least one plausible bug. In a privacy-testing trial at Meta in late 2024, engineers accepted 73% of the generated tests ([Foster et al., 2025](https://arxiv.org/abs/2501.12862)).
- **Fuzz-harness generation.** LLM-written fuzz targets (as in the OSS-Fuzz work described [above](#tooling)) are validated by whether they compile, run, and reach new coverage, and their findings are crashes that can be verified independently.
- **Property suggestion.** Models can propose candidate properties or metamorphic relations from code and documentation; a human decides whether each is a real requirement.

The common rule: treat generated tests as proposals, keep them only when a mechanical check (a killed mutant, new coverage, a reproducible crash) shows they detect something, and review their assertions as you would a colleague's.

## Putting It Together

| Technique | Catches | Misses | When to run |
|-----------|---------|--------|-------------|
| Property-based | Logic bugs across the input space, edge cases | Cross-service mismatches, infrastructure faults | Every CI run |
| Fuzzing | Crashes, memory-safety and robustness bugs | High-level logical correctness | Continuously, plus short CI runs |
| Mutation | Weak or missing assertions | Bugs in code with no tests at all (shown as no coverage) | Changed code per PR; full sweep nightly |
| Contract | Incompatible service boundaries | Behavior inside a service | Every CI run; `can-i-deploy` gates deploys |
| E2E / snapshot / visual | Integration gaps, unintended output changes | Rare interleavings, scale | Critical journeys per PR; broader suite nightly |
| Load / performance | Saturation, tail amplification, leaks | Functional correctness | Before releases and capacity changes |
| Chaos | Unhandled failures, recovery and runbook gaps | Faults nobody thought to inject | Continuously at low blast radius, plus game days |
| Production (flags, canaries) | Bugs that only real traffic and data reveal | What metrics cannot see | Every release |

Few teams need all of these. Pick by the bugs that have actually reached production: input edge cases point to properties and fuzzing, incompatible deploys to contracts, regressions in tested code to mutation testing, and incidents under load or failure to load tests and chaos experiments.

## See Also

- [Unit & Integration Testing](unit-and-integration.html): the example-based foundation that these techniques build on
- [Testing Distributed Systems](../distributed-systems/testing-distributed-systems.html): deterministic simulation, Jepsen-style checking, and chaos across many nodes
- [Metrics &amp; Monitoring](../observability/metrics.html): latency percentiles and error budgets, which load tests and canaries are judged by
- [API Design](../api-design/): the versioning discipline that contract testing enforces
- [CI/CD Deployment](../technology/ci-cd/deployment.html): how canaries and blue-green releases are run
- [Performance Optimization](../optimization/): what to do about a load test's results
