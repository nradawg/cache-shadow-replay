/**
 * The counterfactual, and the shortcut it exists to refuse.
 *
 * THE MISTAKE. You have a production log and a candidate policy, and you
 * want the candidate's hit rate. The obvious replay walks the log, asks the
 * candidate whether each request would have hit, and builds the cache out
 * of the admissions the log records. It is obvious because it always
 * terminates and never needs a live call.
 *
 * WHY IT IS WRONG. A cache's decisions make its own contents. A hit means
 * no live call, and no live call means no admission — so the entries a
 * policy holds are the ones its own misses created. Replaying the OBSERVED
 * admissions builds a cache the candidate would never have had.
 *
 * Concretely. Production runs a threshold of 0.9. Requests q1, q2, q3, q4,
 * q5 arrive; q1 through q4 all miss and admit entries E1 through E4, and q5
 * hits E3. Now score a candidate at 0.6, where q2 is 0.7 from q1 and q4 is
 * 0.8 from q2:
 *
 *     naive       q1 miss (admit E1) · q2 HIT E1, admit E2 anyway ·
 *                 q3 miss (admit E3) · q4 HIT E2 · q5 HIT E3   → 3/5
 *     honest      q1 miss (admit E1) · q2 HIT E1, nothing admitted ·
 *                 q3 miss (admit E3) · q4 miss  · q5 HIT E3    → 2/5
 *
 * The naive run reports 0.6 against the truth of 0.4, and it does so by
 * holding an entry — E2 — that only exists because production missed q2
 * and the candidate would not have. The tell is arithmetic the naive run
 * cannot explain: four admissions from two live calls. Caches do not do
 * that.
 *
 * WHAT THIS DOES INSTEAD. It builds the cache the candidate would actually
 * have produced, entry by entry, from cold, admitting only what the
 * candidate's own misses would have fetched.
 *
 * WHERE THAT RUNS OUT. A candidate that misses a request production HIT
 * would have made a live call, and the log holds no response for it — the
 * call never happened. What that call returned decides what enters the
 * cache, and therefore every decision after it. There is no honest number
 * on the far side of that request, so the replay refuses to produce one.
 * Supply the response through `resolve` — a real shadow call — or shorten
 * the log.
 *
 * AND BEFORE ANY OF IT. The live policy is replayed against its own log
 * first, and has to reproduce every observed outcome exactly. A live policy
 * that cannot predict the past is not the policy that produced the log, and
 * a counterfactual built on it is fiction with error bars.
 */

import {
  ReplayError,
  toReplayRequest,
  validateLog,
  type CacheEntry,
  type LoggedRequest,
  type ReplayRequest,
} from './log.js';
import { guardPolicy, type EvictionOrder, type Policy } from './policy.js';

/** How a report's cache was built. Only one of the two is honest. */
export type ReplayBasis = 'counterfactual' | 'observedAdmissions';

export interface Decision {
  readonly id: string;
  readonly outcome: 'hit' | 'miss';
  readonly servedBy: string | null;
  /** Whether this request's live call put an entry in the cache. */
  readonly admitted: boolean;
  /** Entries visible to the policy when the decision was taken. */
  readonly cacheSize: number;
}

export type DivergenceKind = 'missBecameHit' | 'hitBecameMiss' | 'servedByDifferentEntry';

export interface Divergence {
  readonly id: string;
  readonly kind: DivergenceKind;
  /** The entry production served, or null where production missed. */
  readonly observed: string | null;
  /** The entry the replayed policy served, or null where it missed. */
  readonly candidate: string | null;
}

export interface ReplayReport {
  readonly policy: string;
  readonly basis: ReplayBasis;
  readonly requests: number;
  readonly hits: number;
  readonly misses: number;
  readonly hitRate: number;
  /** Requests that would have reached the model. */
  readonly liveCalls: number;
  /** Entries the run put in the cache. */
  readonly admissions: number;
  readonly finalCacheSize: number;
  readonly decisions: readonly Decision[];
  readonly divergences: readonly Divergence[];
}

/**
 * Fetches the response for a request production never sent live.
 *
 * This is the shadow call, and it is injected because it is the one part of
 * a replay that costs money and cannot be deterministic. A resolver that
 * returns undefined leaves the replay exactly where it was — unable to
 * continue — and the refusal stands.
 *
 * Async, because the thing it actually wraps is a model client, and those
 * return promises. A synchronous-only resolver would force the caller to
 * precompute the responses — which cannot be done, because WHICH requests
 * need a shadow call depends on decisions the replay has not made yet.
 *
 * The replay awaits each one in order and never overlaps them: request
 * n+1's cache state depends on what request n's call returned, so a
 * concurrent resolver would be answering about a cache that does not
 * exist yet.
 */
export type ResponseResolver = (
  request: ReplayRequest,
) => string | undefined | Promise<string | undefined>;

export interface ReplayOptions {
  readonly log: readonly LoggedRequest[];
  /** The policy that produced the log. Checked against it before anything else. */
  readonly live: Policy;
  readonly candidate: Policy;
  readonly resolve?: ResponseResolver;
  /**
   * Shadow responses already paid for, keyed by request id.
   *
   * Read before the resolver is called and written to after, so a replay
   * that fails halfway — a 429, a policy that throws on request 800 —
   * does not bill the caller a second time for the 799 calls that already
   * succeeded. The map is the caller's and is mutated in place, so it
   * survives the throw.
   *
   * It is also the only way a retry produces the SAME simulated cache:
   * model calls are not deterministic, and a second run that gets
   * different bodies builds a different cache and reports a different
   * number for the same experiment.
   */
  readonly responses?: ReplayResponses;
  /**
   * Names this experiment, and namespaces `responses` with it.
   *
   * Request ids are unique within one log and nowhere else. A memo shared
   * across tenants, models, or a changed log would otherwise hand the new
   * candidate the old experiment's body for a colliding id — silently,
   * and in the one place the caller is trusting to save money.
   *
   * Defaults to a fingerprint of the log itself, so two different logs
   * never share entries even when the caller names neither.
   */
  readonly experiment?: string;
}

/**
 * Shadow responses already paid for.
 *
 * Values may be in-flight promises: a replay stores its promise BEFORE
 * awaiting it, so two runs sharing a map coalesce onto one paid call
 * rather than each making their own and building different caches from
 * nondeterministic bodies. A rejected call is removed, so a retry is a
 * retry rather than a permanently poisoned entry.
 */
export type ReplayResponses = Map<string, string | Promise<string>>;

export interface ReplayResult {
  /** The live policy replayed against its own log. Its hit rate is the baseline. */
  readonly live: ReplayReport;
  readonly candidate: ReplayReport;
}

/**
 * Entries still visible at `now`.
 *
 * Pruning eagerly, before the lookup, and keeping the pruned array. A cache
 * that leaves expired entries in place until something asks for them holds
 * them against its capacity, so the two models evict different things — and
 * a production cache that prunes lazily will surface here as a live-policy
 * mismatch rather than as a wrong number, which is the point.
 */
function prune(entries: readonly CacheEntry[], now: number): CacheEntry[] {
  return entries.filter((entry) => entry.expiresAt === null || entry.expiresAt > now);
}

/**
 * Record that an entry served a request.
 *
 * Replaces the entry rather than mutating it, so the objects handed to a
 * policy stay frozen and a policy holding a reference from an earlier
 * lookup cannot watch the cache change under it.
 */
function touch(
  entries: readonly CacheEntry[],
  id: string,
  now: number,
  recency: number,
): CacheEntry[] {
  return entries.map((entry) =>
    entry.id === id ? Object.freeze({ ...entry, lastUsedAt: now, usedAt: recency }) : entry,
  );
}

function chooseVictim(entries: readonly CacheEntry[], order: EvictionOrder): CacheEntry {
  const first = entries[0];
  if (first === undefined) {
    throw new ReplayError('Cannot evict from an empty cache.', 'badArgs');
  }
  // `insertion` is the array order itself, not a comparison on admittedAt —
  // two entries admitted on the same tick would otherwise tie, and the
  // tie-break would decide which one survives.
  if (order === 'insertion') return first;
  // `usedAt`, not `lastUsedAt`. The log clock is a logical tick and a real
  // cache serves many requests inside one: two entries touched at tick 5
  // tie, the tie-break keeps whichever the array happened to hold first,
  // and a genuine LRU evicts the other one. The replay then rejects a
  // correct live log, or simulates a candidate that never existed.
  let victim = first;
  for (const entry of entries) {
    if (entry.usedAt < victim.usedAt) victim = entry;
  }
  return victim;
}

function admitInto(
  entries: readonly CacheEntry[],
  entry: CacheEntry,
  policy: Policy,
): CacheEntry[] {
  const next = [...entries, entry];
  const capacity = policy.capacity;
  if (capacity === undefined) return next;
  while (next.length > capacity) {
    const victim = chooseVictim(next, policy.evict ?? 'insertion');
    next.splice(next.indexOf(victim), 1);
  }
  return next;
}

function makeEntry(
  request: ReplayRequest,
  response: string,
  ttl: number | undefined,
  recency: number,
): CacheEntry {
  const entry: CacheEntry = {
    id: request.id,
    key: request.key,
    embedding: request.embedding === undefined ? undefined : Object.freeze([...request.embedding]),
    response,
    admittedAt: request.at,
    expiresAt: ttl === undefined ? null : request.at + ttl,
    lastUsedAt: request.at,
    usedAt: recency,
  };
  return Object.freeze(entry);
}

function divergencesOf(
  log: readonly LoggedRequest[],
  decisions: readonly Decision[],
): Divergence[] {
  const found: Divergence[] = [];
  for (const [index, logged] of log.entries()) {
    const decision = decisions[index];
    if (decision === undefined) continue;
    const observed = logged.observed;
    if (observed.outcome === 'miss' && decision.outcome === 'hit') {
      found.push({
        id: logged.id,
        kind: 'missBecameHit',
        observed: null,
        candidate: decision.servedBy,
      });
    } else if (observed.outcome === 'hit' && decision.outcome === 'miss') {
      found.push({
        id: logged.id,
        kind: 'hitBecameMiss',
        observed: observed.servedBy,
        candidate: null,
      });
    } else if (observed.outcome === 'hit' && observed.servedBy !== decision.servedBy) {
      // Not a hit-rate change, and still worth naming. The candidate served
      // a different answer to the same question, so a run that looks like a
      // pure win on rate may have changed what users were told.
      found.push({
        id: logged.id,
        kind: 'servedByDifferentEntry',
        observed: observed.servedBy,
        candidate: decision.servedBy,
      });
    }
  }
  return found;
}

function summarise(
  policy: Policy,
  basis: ReplayBasis,
  log: readonly LoggedRequest[],
  decisions: readonly Decision[],
  finalCacheSize: number,
): ReplayReport {
  const hits = decisions.filter((decision) => decision.outcome === 'hit').length;
  const misses = decisions.length - hits;
  return Object.freeze({
    policy: policy.name,
    basis,
    requests: decisions.length,
    hits,
    misses,
    hitRate: hits / decisions.length,
    // A miss is a live call by definition — that is what a miss costs. The
    // naive basis reports the same number and admits more entries than it,
    // which is the arithmetic that gives it away.
    liveCalls: misses,
    admissions: decisions.filter((decision) => decision.admitted).length,
    finalCacheSize,
    decisions: Object.freeze([...decisions]),
    divergences: Object.freeze(divergencesOf(log, decisions)),
  });
}

/**
 * A frozen copy of the log, deep enough that nothing the caller holds can
 * change what was scored.
 *
 * Validation happens against the copy, so the values checked are the
 * values used — checking the caller's array and then reading it again
 * later validates one thing and replays another.
 */
function snapshotLog(log: readonly LoggedRequest[]): readonly LoggedRequest[] {
  if (!Array.isArray(log)) {
    throw new ReplayError('The log has to be an array of logged requests.', 'badArgs');
  }
  return Object.freeze(
    log.map((logged) => {
      if (logged === null || typeof logged !== 'object') {
        throw new ReplayError('Every entry in the log has to be a logged request object.', 'badArgs');
      }
      const observed = logged.observed;
      if (observed === null || typeof observed !== 'object') {
        throw new ReplayError(
          `Logged request ${String(logged.id)} has no observed outcome.`,
          'badArgs',
        );
      }
      return Object.freeze({
        ...logged,
        // The embedding too: a policy comparing vectors across an await
        // must compare the ones that were validated, not whatever the
        // producer has since written into the same array.
        embedding:
          logged.embedding === undefined ? undefined : Object.freeze([...logged.embedding]),
        observed: Object.freeze({ ...observed }),
      }) as LoggedRequest;
    }),
  );
}

/**
 * The namespace a memo entry is stored under.
 *
 * A caller who names the experiment gets that name. A caller who does not
 * gets a fingerprint of the log, which is the same across a retry of the
 * same run and different across every other one — so the default is safe
 * rather than merely convenient.
 */
function experimentOf(named: string | undefined, log: readonly LoggedRequest[]): string {
  if (named !== undefined) return named;
  // FNV-1a over the identity fields. Not a security hash; a collision here
  // costs a wasted shadow call, not a wrong answer, because the id is
  // still part of the key.
  let hash = 0x811c9dc5;
  for (const logged of log) {
    const line = `${logged.id}\u0001${logged.key}\u0001${logged.at}\u0001${logged.observed.outcome}`;
    for (let index = 0; index < line.length; index += 1) {
      hash ^= line.charCodeAt(index);
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
  }
  return `log:${hash.toString(16)}:${log.length}`;
}

interface Hooks {
  /** Runs as soon as the outcome is known, before any response is needed. */
  readonly onOutcome?: (
    logged: LoggedRequest,
    outcome: 'hit' | 'miss',
    servedBy: string | null,
  ) => void;
  readonly onAdmission?: (logged: LoggedRequest, admitted: boolean) => void;
}

/**
 * The honest walk: from cold, admitting only what this policy's own misses
 * would have fetched.
 *
 * The cache never sees an entry the policy did not create. That is the one
 * rule the whole module exists to keep, and it is why the walk can run out
 * of information — a policy that misses where production hit needs a
 * response nobody ever asked for.
 */
async function walkCounterfactual(
  log: readonly LoggedRequest[],
  policy: Policy,
  resolve: ResponseResolver | undefined,
  hooks: Hooks = {},
  responses?: ReplayResponses,
  namespace?: string,
): Promise<ReplayReport> {
  let entries: CacheEntry[] = [];
  const decisions: Decision[] = [];
  let recency = 0;

  for (const logged of log) {
    recency += 1;
    const request = toReplayRequest(logged);
    entries = prune(entries, request.at);
    const visible = entries.length;

    const servedBy = policy.lookup(request, entries);
    const outcome: 'hit' | 'miss' = servedBy === null ? 'miss' : 'hit';
    // Before the response is needed. A live policy that misses where the
    // log says it hit is a mismatch, and the caller should hear that rather
    // than "cannot determine" — the second is true but the first is why.
    hooks.onOutcome?.(logged, outcome, servedBy);

    let admitted = false;
    if (servedBy !== null) {
      entries = touch(entries, servedBy, request.at, recency);
    } else {
      const response = await liveResponse(logged, request, resolve, responses, namespace);
      const decision = policy.admit(request, response);
      if (decision !== null) {
        entries = admitInto(entries, makeEntry(request, response, decision.ttl, recency), policy);
        admitted = true;
      }
    }
    hooks.onAdmission?.(logged, admitted);

    decisions.push({ id: logged.id, outcome, servedBy, admitted, cacheSize: visible });
  }

  return summarise(policy, 'counterfactual', log, decisions, entries.length);
}

/**
 * The response a live call would have returned, or a refusal.
 *
 * The refusal is the load-bearing part. A request production served from
 * cache has no logged body, so a candidate that misses it is asking what
 * the model would have said — and every entry, eviction, and hit after that
 * point depends on the answer. Guessing a body, reusing the cached one, or
 * admitting nothing all produce a number, and none of them produce the
 * right one.
 */
async function liveResponse(
  logged: LoggedRequest,
  request: ReplayRequest,
  resolve: ResponseResolver | undefined,
  responses: ReplayResponses | undefined,
  namespace: string | undefined,
): Promise<string> {
  if (logged.observed.outcome === 'miss') return logged.observed.response;

  const memoKey = memoKeyFor(namespace, logged.id);
  const remembered = responses?.get(memoKey);
  if (typeof remembered === 'string') return remembered;
  // Someone else is already paying for this one. Awaiting their call is
  // both cheaper and the only way both runs see the same body — and it is
  // safe to return directly BECAUSE the stored promise can only ever
  // resolve to a validated string. A promise that resolves to undefined
  // would let this run report a score for a response nobody has, which is
  // the one thing the refusal below exists to prevent.
  if (remembered !== undefined) return remembered;

  if (resolve !== undefined) {
    const pending = (async () => {
      const supplied = await resolve(request);
      if (typeof supplied === 'string') return supplied;
      if (supplied !== undefined) {
        throw new ReplayError(
          `The resolver returned ${typeof supplied} for request ${logged.id}; it has to return ` +
            'the response body as a string, or undefined to say it cannot supply one.',
          'badArgs',
          logged.id,
        );
      }
      // The refusal, raised INSIDE the promise, so a concurrent replay
      // awaiting the same call is refused too rather than reading the
      // absence of a response as a response.
      throw undeterminable(logged.id);
    })();
    if (responses !== undefined) {
      responses.set(memoKey, pending);
      pending.then(
        (value) => {
          responses.set(memoKey, value);
        },
        () => {
          // A failed call, or a declined one, is not a remembered one.
          responses.delete(memoKey);
        },
      );
    }
    return pending;
  }

  throw undeterminable(logged.id);
}

/**
 * An unambiguous memo key.
 *
 * Concatenating with a separator is not enough: nothing forbids that
 * separator inside an experiment name or a request id, so experiment `a`
 * with request `b\u0000c` would land on the same key as experiment
 * `a\u0000b` with request `c` — one tenant’s paid response handed to
 * another, silently, and every cache decision after it corrupted. The
 * length prefix makes the split unique.
 */
function memoKeyFor(namespace: string | undefined, id: string): string {
  const experiment = namespace ?? '';
  return `${experiment.length}:${experiment}:${id}`;
}

function undeterminable(id: string): ReplayError {
  return new ReplayError(
    `Request ${id} was served from cache in production, so no live call was made and the ` +
      'log holds no response for it. The candidate policy misses it, which means a live call ' +
      'WOULD have happened, and what that call returned decides what enters the cache and ' +
      'therefore every decision after this point. Supply the body through the resolve option — ' +
      'that is what shadow mode is for — or replay only the prefix of the log before this ' +
      'request. Scoring it either way would be a guess reported as a measurement.',
    'undeterminable',
    id,
  );
}

/**
 * The wrong walk, kept so the difference can be measured rather than argued.
 *
 * Admissions come from the log, not from the decisions this policy takes:
 * an entry exists because production's miss created it, whatever the
 * candidate would have done. This is the charitable version of the mistake —
 * it still uses the candidate's own ttl and capacity — and it still holds
 * entries the candidate would never have had.
 *
 * It cannot refuse, because it never needs a response it does not have.
 * That is exactly its appeal and exactly the problem: the requests it
 * cannot honestly score are the ones it scores most confidently.
 */
export function naiveReplay(options: { log: readonly LoggedRequest[]; candidate: Policy }): ReplayReport {
  validateLog(options.log);
  const policy = guardPolicy(options.candidate);

  let entries: CacheEntry[] = [];
  const decisions: Decision[] = [];
  let recency = 0;

  for (const logged of options.log) {
    recency += 1;
    const request = toReplayRequest(logged);
    entries = prune(entries, request.at);
    const visible = entries.length;

    const servedBy = policy.lookup(request, entries);
    const outcome: 'hit' | 'miss' = servedBy === null ? 'miss' : 'hit';
    if (servedBy !== null) entries = touch(entries, servedBy, request.at, recency);

    // The line that makes it wrong: admission is read off the log rather
    // than taken from the decision above. A request the candidate just
    // called a hit still deposits an entry, because production missed it.
    let admitted = false;
    if (logged.observed.outcome === 'miss' && logged.observed.admitted) {
      const decision = policy.admit(request, logged.observed.response);
      if (decision !== null) {
        entries = admitInto(
          entries,
          makeEntry(request, logged.observed.response, decision.ttl, recency),
          policy,
        );
        admitted = true;
      }
    }

    decisions.push({ id: logged.id, outcome, servedBy, admitted, cacheSize: visible });
  }

  return summarise(policy, 'observedAdmissions', options.log, decisions, entries.length);
}

/**
 * Replay the live policy against its own log and insist it agrees.
 *
 * Every counterfactual is a claim of the form "given that this machinery
 * reproduces what happened, here is what would have happened instead". The
 * first half is checkable and cheap, so it is checked. A threshold off by
 * 0.01, a ttl in seconds where the log is in milliseconds, a capacity that
 * changed with a deploy halfway through the window: all of them produce a
 * plausible candidate number and all of them are caught here.
 */
export async function verifyLive(
  log: readonly LoggedRequest[],
  live: Policy,
): Promise<ReplayReport> {
  // Snapshot at the public entry, for the same reason `replay` does: an
  // observed miss is an await boundary, and a producer writing to the
  // array during one would have this verify a log it never validated.
  return verifySnapshot(snapshotLog(log), live);
}

async function verifySnapshot(
  log: readonly LoggedRequest[],
  live: Policy,
): Promise<ReplayReport> {
  validateLog(log);
  const policy = guardPolicy(live);

  return walkCounterfactual(log, policy, undefined, {
    onOutcome(logged, outcome, servedBy) {
      const observed = logged.observed;
      if (observed.outcome !== outcome) {
        throw new ReplayError(
          `The log says request ${logged.id} was a ${observed.outcome} and the live policy ` +
            `${JSON.stringify(policy.name)} makes it a ${outcome}. The policy you described is ` +
            'not the policy that produced this log, so anything it predicts about a candidate is ' +
            'invented. Check the threshold, the time-to-live units, and whether the cache was ' +
            'reconfigured inside the log window.',
          'policyMismatch',
          logged.id,
        );
      }
      if (observed.outcome === 'hit' && observed.servedBy !== servedBy) {
        // Same outcome, different entry — so the hit rate would have
        // matched and the served answers would not. Left as a mismatch
        // because it means the cache holds different contents than the
        // replay believes, and the divergence compounds from here.
        throw new ReplayError(
          `The log says request ${logged.id} was served by entry ` +
            `${JSON.stringify(observed.servedBy)} and the live policy serves it from ` +
            `${JSON.stringify(String(servedBy))}. Both are hits, so the rate agrees and the ` +
            'contents do not — which means the replayed cache has already drifted from the real ' +
            'one. Check the tie-breaking and the similarity function.',
          'policyMismatch',
          logged.id,
        );
      }
    },
    onAdmission(logged, admitted) {
      const observed = logged.observed;
      if (observed.outcome === 'miss' && observed.admitted !== admitted) {
        throw new ReplayError(
          `The log says request ${logged.id} ${observed.admitted ? 'was' : 'was not'} admitted ` +
            `after its live call, and the live policy ${JSON.stringify(policy.name)} ` +
            `${admitted ? 'admits' : 'declines'} it. Admission decides what the cache holds, so ` +
            'a policy that disagrees here builds a different cache from the first divergence ' +
            'onward. Check the admission filter.',
          'policyMismatch',
          logged.id,
        );
      }
    },
  });
}

/**
 * Score a candidate policy against a production log, honestly or not at all.
 *
 * Order matters. The live policy is verified first, so a mismatch is
 * reported as a mismatch rather than surfacing later as an odd candidate
 * number. Then the candidate is replayed from cold, and it either completes
 * or it refuses — there is no partial score, because a hit rate over the
 * prefix before the first undeterminable request is a number the caller
 * will read as a hit rate over the log.
 */
export async function replay(options: ReplayOptions): Promise<ReplayResult> {
  if (options === null || typeof options !== 'object') {
    throw new ReplayError('replay needs an options object with log, live, and candidate.', 'badArgs');
  }
  if (options.resolve !== undefined && typeof options.resolve !== 'function') {
    throw new ReplayError(
      `The resolve option has to be a function returning a response body, and got ` +
        `${typeof options.resolve}.`,
      'badArgs',
    );
  }

  if (options.experiment !== undefined && typeof options.experiment !== 'string') {
    throw new ReplayError(
      `The experiment option has to be a string naming this run, and got ` +
        `${typeof options.experiment}.`,
      'badArgs',
    );
  }
  if (options.responses !== undefined && !(options.responses instanceof Map)) {
    throw new ReplayError(
      `The responses option has to be a Map of request id to response body, and got ` +
        `${typeof options.responses}.`,
      'badArgs',
    );
  }

  // A snapshot, taken once, before anything is validated.
  //
  // Both passes iterate this array across `await` boundaries now, and the
  // caller still holds the original. A producer appending to it while a
  // shadow call is pending would have the candidate pass score a
  // different set of requests than the live pass verified — two reports
  // that disagree about how many requests there were, presented as one
  // replay of one log.
  const log = snapshotLog(options.log);

  const namespace = experimentOf(options.experiment, log);
  const liveReport = await verifySnapshot(log, options.live);
  const candidate = guardPolicy(options.candidate);
  const candidateReport = await walkCounterfactual(
    log,
    candidate,
    options.resolve,
    {},
    options.responses,
    namespace,
  );
  return Object.freeze({ live: liveReport, candidate: candidateReport });
}
