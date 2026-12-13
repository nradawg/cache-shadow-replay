# cache-shadow-replay

Shadow-mode replay for semantic caches, with no future leakage.

```ts
import { replay, similarityPolicy } from 'cache-shadow-replay';

const { live, candidate } = await replay({
  log,
  live:      similarityPolicy({ name: 'live', threshold: 0.92 }),
  candidate: similarityPolicy({ name: 'looser', threshold: 0.85 }),
  resolve:   async (request) => (await model.complete(request.key)).text,
  responses: paidCalls,
  experiment: `${tenant}/${model.id}/v3`,
});

live.hitRate      // must reproduce the log, or the whole thing throws
candidate.hitRate // what the looser threshold would actually have got
```

## A cache's decisions shape its own contents

Every replay of a cache policy has one bug, and it is not in the policy.

A hit means no live call. No live call means **no admission**. So the entries production's cache accumulated are the entries production's *policy* let it accumulate — and replaying a candidate against the observed admissions builds a cache the candidate would never have had.

Concretely: a looser candidate hits where production missed. Production's miss deposited an entry; the candidate's hit deposits nothing. Every subsequent request sees a **thinner** cache. Score it against the log's admissions and you have measured a policy that hits more *and* holds more, which is not a policy that exists.

```ts
naiveReplay({ log, candidate })   // 0.60 — replays the observed admissions
replay({ log, live, candidate })  // 0.40 — builds only what the candidate would have built
```

`naiveReplay` is exported so the gap can be measured rather than argued about. It is not always optimistic, either: under a capacity bound the phantom admissions evict entries the candidate needed, and the shortcut *understates*. Wrong in whichever direction the divergence happens to run.

## Refusing to score is the feature

A request production served from cache has **no logged response body** — there was no live call to log. A candidate that misses that request is asking what the model would have said, and the answer decides what enters the cache and therefore every decision after it.

Guessing a body, reusing the cached one, or admitting nothing all produce a number. None of them produce the right one. So the replay refuses:

```
ReplayError [undeterminable]: Request q5 was served from cache in production, so no live
call was made and the log holds no response for it. ... Scoring it either way would be a
guess reported as a measurement.
```

`resolve` is the way through — that is what shadow mode *is*, and it is why this costs money. It is async because the thing it wraps is a model client, and calls are awaited strictly in order: request n+1's cache state depends on what n's call returned, so a concurrent resolver would be answering about a cache that does not exist yet.

## The live policy has to reproduce the log first

Every counterfactual is a claim of the form *given that this machinery reproduces what happened, here is what would have happened instead*. The first half is checkable and cheap, so it is checked before anything is predicted.

A threshold off by 0.01, a ttl in seconds where the log is in milliseconds, a capacity that changed with a deploy halfway through the window — all of them produce a plausible candidate number, and all of them are caught here. Including the subtle one: the same hit *rate* from a different entry, which means the replayed cache has already drifted from the real one and the divergence compounds from there.

## Paid calls are remembered, and namespaced by hand

A run that dies on request 800 must not re-bill the 799 calls that already succeeded — and a retry that gets *different* bodies builds a different cache and reports a different number for the same experiment.

```ts
const paidCalls: ReplayResponses = new Map();
```

The map is the caller's and is mutated in place, so it survives the throw. Values may be **in-flight promises**: a replay stores its promise before awaiting, so two runs sharing a map coalesce onto one paid call instead of each making their own. That promise can only ever resolve to a validated string — the refusal is raised *inside* it, so a concurrent replay awaiting the same call is refused too rather than reading the absence of a response as a response. A rejected call is removed, so a retry is a retry.

`experiment` is **required** whenever `responses` is shared, and no default is offered. Request ids are unique within one log and nowhere else, and no fingerprint this module could compute would separate the runs that actually matter: a digest over the log cannot see tenant or model identity, and the same log against a different model is exactly the case a caller shares a memo for. Guessing there hands one tenant's paid response to another's policy, silently, in the single place the caller is trusting to save money.

## What a policy returns is checked before the replay acts on it

Undefined is not null. A function that falls off the end without returning is the most common bug a policy adapter can have, and reading it as "miss" or as "declined" produces a **complete, plausible, entirely false** hit rate rather than an error. Same for a `Promise` from `admit`: it is an object, so it passes an object check, arrives with an undefined ttl, and reads as an immediate unexpiring admission whatever it eventually resolves to.

Similarity scores must be **finite** in both directions — NaN is below every threshold and reports a broken comparison as a miss; Infinity is above every threshold and serves that entry ahead of every genuine match. And `cosineSimilarity` scales by the largest magnitude before squaring, because two identical vectors of `Number.MAX_VALUE` otherwise give `Infinity / Infinity` from an input where every component was finite and the answer was 1.

## Recency is replay position, not the clock

The log clock is a logical tick, and a real cache serves many requests inside one. Two entries touched at tick 5 tie on `lastUsedAt`, the tie gets decided by array position, and a genuine LRU evicts the other one — so the replay rejects a correct live log, or simulates a candidate that never existed. Entries carry a strictly increasing `usedAt` and eviction reads that.

## Everything is snapshotted at the door

Both passes iterate the log across `await` boundaries. A producer appending while a shadow call is pending would have the candidate pass score a different request set than the live pass verified — two reports that disagree about how many requests there were, presented as one replay of one log. So `replay` and `verifyLive` deep-copy and freeze the log before validating it, and the values checked are the values used.

## Feeding it real provider logs

`fromProviderRecords` builds the log from what an agent setup already has: one record per request, holding the provider request body and, on a miss, the provider response body.

```ts
import { readFileSync } from 'node:fs';
import { fromProviderRecords, parseJsonl, type ProviderRecord } from 'cache-shadow-replay';

// each line: { "request": {...}, "response": {...} }  or  { "request": {...}, "servedBy": "r0" }
const records = parseJsonl(readFileSync('calls.jsonl', 'utf8')) as ProviderRecord[];
const log = fromProviderRecords(records, { ignoreRequestFields: ['stream', 'metadata'] });
```

- The key is the canonical JSON of the request body (object keys sorted), minus the top-level fields you name. Nothing is ignored by default.
- A record with `servedBy` is a hit of *your* cache. Anything else is a miss, and its response text is read from an Anthropic Messages, OpenAI Chat Completions or OpenAI Responses body, or a plain string. A miss with no readable text (tool calls only, another provider) is refused; pass `responseText` to handle it.
- `id` defaults to `r<index>`, `at` to the record's position, `admitted` to `true`. If your cache does not admit every miss, say so per record; the live verification will catch a wrong default.
- The response shapes were written from memory of the public APIs, not checked against current documentation. Provider-side prompt caching (the `usage` cache token counts) is a different cache and is not read.

## Known limitations

**No checkpointing beyond the response memo.** A failed run replays the policy decisions from the start; only the paid calls are skipped. Policy evaluation is cheap and deterministic, so this is the part worth not rebuilding.

**Resolver idempotency is assumed, not enforced.** The memo makes a retry consistent for calls that succeeded. A resolver that returns different bodies for the same request across an uncached retry produces a different cache, and nothing here can detect that.

**One log, one policy configuration.** A cache reconfigured inside the log window makes the live verification fail, which is correct but unhelpful. Split the log at the deploy boundary.

**`at` is supplied, never read from a clock.** A replay that consults `Date.now()` gives a different answer every run, and a policy comparison that moves between runs cannot be acted on. The cost is that the caller has to produce a non-decreasing logical clock.

## What the adversarial review caught

Five rounds, thirteen findings:

- The resolver could not perform the advertised live call at all — it only accepted a synchronous string, and every real model client returns a promise.
- `undefined` from `lookup` and from `admit` was read as a valid miss and a valid decline.
- An infinite similarity score was accepted as a certain hit.
- Both passes iterated the caller's mutable log across awaits.
- A partial failure re-billed every shadow call that had already succeeded.
- A `false`-y admit callback result was read as a decline instead of an error.
- Identical finite vectors produced a NaN cosine through overflow while squaring.
- An `async admit` passed the object check and read as an immediate unexpiring admission.
- `verifyLive` validated one array and asynchronously walked another.
- A concurrent replay could take the memoized promise path and read `undefined` as a response body.
- The memo key concatenated with a separator neither input forbade, so `a` + `b\0c` collided with `a\0b` + `c`.
- LRU eviction tied on the log clock and broke the tie by array position.
- The default memo namespace hashed the log, which cannot see tenant or model — so the same log against two models shared responses.

## Test

```bash
npm install
npm test   # 107 tests: counterfactual admission, refusals, live verification, memo isolation, eviction order, provider adapters
```

## License

MIT
