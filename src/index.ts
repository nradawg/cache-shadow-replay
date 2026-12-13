/**
 * cache-shadow-replay — what a candidate cache policy would really have hit.
 *
 * A semantic cache is measured by replaying production traffic against a
 * new policy. The obvious replay walks the log, asks the candidate whether
 * each request would have hit, and builds the cache out of the admissions
 * the log records. It is fast, it never needs a live call, and it is wrong.
 *
 * A cache's decisions make its own contents. A hit means no live call, and
 * no live call means no admission — so the entries a policy holds are
 * exactly the ones its own misses created. Replay the OBSERVED admissions
 * and you build a denser cache than the candidate would ever have reached,
 * and every later decision is taken against entries that would not exist.
 *
 *     naive       q1 miss (admit E1) · q2 HIT E1, admit E2 anyway ·
 *                 q3 miss (admit E3) · q4 HIT E2 · q5 HIT E3   → 3/5
 *     honest      q1 miss (admit E1) · q2 HIT E1, nothing admitted ·
 *                 q3 miss (admit E3) · q4 miss  · q5 HIT E3    → 2/5
 *
 * E2 is the whole error. It exists in the naive run because production
 * missed q2, and the candidate would have hit q2 — so no call, no body, no
 * entry. The naive run's own numbers give it away: four admissions from two
 * live calls, which is not a thing a cache can do.
 *
 * So `replay` builds the cache the candidate would actually have produced,
 * from cold, entry by entry, and never seeds it from the log. Two things
 * follow.
 *
 * IT VERIFIES BEFORE IT PREDICTS. The live policy is replayed against its
 * own log first and has to reproduce every outcome, every served entry, and
 * every admission. A policy that cannot predict the past is not the one
 * that produced the log.
 *
 * IT REFUSES WHEN IT CANNOT KNOW. A candidate that misses a request
 * production served from cache would have made a live call, and the log
 * holds no body for it. What that call returned decides the cache from
 * there on, so there is no honest number past that request. Supply the body
 * through `resolve` — a real shadow call — or shorten the log.
 *
 * `naiveReplay` is exported alongside, doing the wrong thing on purpose, so
 * the gap between the two can be measured rather than argued about.
 */

export * from './log.js';
export * from './policy.js';
export * from './replay.js';
export * from './adapters.js';
