/**
 * The policy, and why nothing it returns is taken at face value.
 *
 * A policy is caller-supplied code that runs once per logged request and
 * decides the shape of every cache the replay builds. Three of its possible
 * misbehaviours are silent rather than loud, so each is checked.
 *
 * AN ENTRY THAT IS NOT THERE. `lookup` returns an entry id, and a policy
 * that computes that id — from the request, from a stale closure, from a
 * cache of its own — can return one for an entry that expired or was
 * evicted three requests ago. The replay would count a hit against nothing
 * and, worse, would serve a response it does not hold. So the id has to be
 * one of the entries the replay just handed over.
 *
 * A SIMILARITY OF NaN. `NaN >= 0.9` is false, so a policy whose scoring
 * quietly produces NaN misses every request and reports a hit rate of zero.
 * That number is indistinguishable from a genuinely useless policy, and the
 * conclusion drawn from it — this candidate is worse — is the opposite of
 * what the evidence supports.
 *
 * MUTATION OF THE CACHE. `readonly` is a compile-time word. A policy that
 * sorts or splices the array it was handed rewrites the replay's own state
 * mid-decision, and every number after that describes a cache no run ever
 * produced. The array and the entries in it are frozen before the policy
 * sees them.
 *
 * Eviction and expiry are NOT policy methods. They are declared — a
 * capacity, an order — and carried out by the replayer, because a policy
 * that evicts for itself can evict differently on the second pass and the
 * counterfactual stops being reproducible.
 */

import { ReplayError, type CacheEntry, type ReplayRequest } from './log.js';

/**
 * Which entry leaves when the cache is full.
 *
 * `insertion` drops the oldest admission. `leastRecentlyUsed` drops the
 * entry that served longest ago — which is where the counterfactual bites
 * twice, because a hit is what refreshes recency, and a candidate policy
 * that hits somewhere else leaves a different entry looking stale.
 */
export type EvictionOrder = 'insertion' | 'leastRecentlyUsed';

export interface AdmissionDecision {
  /**
   * Ticks of log clock the entry stays visible for. Omit for no expiry.
   *
   * An entry admitted at `t` with a ttl of `k` is gone from `t + k`
   * onwards — visible to a request stamped `t + k - 1`, invisible to one
   * stamped `t + k`.
   */
  readonly ttl?: number;
}

export interface Policy {
  readonly name: string;
  /** Maximum entries held at once. Omit for unbounded. */
  readonly capacity?: number;
  /** Defaults to `insertion`. Only consulted when `capacity` is set. */
  readonly evict?: EvictionOrder;
  /** The id of the entry that answers this request, or null for a miss. */
  lookup(request: ReplayRequest, entries: readonly CacheEntry[]): string | null;
  /** Whether the live response is cached, and for how long. Null declines. */
  admit(request: ReplayRequest, response: string): AdmissionDecision | null;
}

/**
 * A policy whose returns cannot poison the replay.
 *
 * Wraps rather than validates in place, so the checks run on every call
 * instead of once at construction — a policy that behaves for the first
 * hundred requests and returns a stale id on the hundred-and-first is
 * exactly the case a constructor-time check misses.
 */
export function guardPolicy(policy: Policy): Policy {
  if (policy === null || typeof policy !== 'object') {
    throw new ReplayError(
      `A policy has to be an object with lookup and admit methods, and got ${typeof policy}.`,
      'badPolicy',
    );
  }
  if (typeof policy.name !== 'string' || policy.name.length === 0) {
    // The name is not decoration. It is what the report says when two
    // candidates are compared, and an unnamed policy makes a pair of
    // reports indistinguishable.
    throw new ReplayError('A policy needs a non-empty name to report against.', 'badPolicy');
  }
  if (typeof policy.lookup !== 'function' || typeof policy.admit !== 'function') {
    throw new ReplayError(
      `Policy ${JSON.stringify(policy.name)} needs both a lookup and an admit method; a policy ` +
        'that only decides hits cannot say what enters the cache, and a replay cannot guess it.',
      'badPolicy',
    );
  }
  if (
    policy.capacity !== undefined &&
    (!Number.isSafeInteger(policy.capacity) || policy.capacity < 1)
  ) {
    throw new ReplayError(
      `Policy ${JSON.stringify(policy.name)} declares a capacity of ${String(policy.capacity)}; a ` +
        'capacity has to be a whole number of at least one, or omitted for an unbounded cache.',
      'badPolicy',
    );
  }
  if (
    policy.evict !== undefined &&
    policy.evict !== 'insertion' &&
    policy.evict !== 'leastRecentlyUsed'
  ) {
    throw new ReplayError(
      `Policy ${JSON.stringify(policy.name)} declares an eviction order of ` +
        `${JSON.stringify(String(policy.evict))}; it has to be "insertion" or ` +
        '"leastRecentlyUsed".',
      'badPolicy',
    );
  }

  const guarded: Policy = {
    name: policy.name,
    capacity: policy.capacity,
    evict: policy.evict,

    lookup(request, entries) {
      // A frozen copy, not the live array. A policy that pops during
      // lookup would otherwise delete an entry the replay still believes
      // it holds, and the divergence surfaces requests later as an
      // unexplained miss.
      const chosen = policy.lookup(request, Object.freeze([...entries]));
      // `null` only. `undefined` is what a function returns when it falls
      // off the end without returning anything, and reading that as a miss
      // turns the most common bug a policy can have into a complete,
      // plausible, entirely false hit rate.
      if (chosen === null) return null;
      if (typeof chosen !== 'string') {
        throw new ReplayError(
          `Policy ${JSON.stringify(policy.name)} returned ${typeof chosen} from lookup for ` +
            `request ${request.id}; it has to return an entry id or null. Returning null for a ` +
            'miss is the whole of the miss case, and undefined is not null — a policy that ' +
            'forgets to return is a policy whose every request is scored as a miss.',
          'badPolicy',
          request.id,
        );
      }
      if (!entries.some((entry) => entry.id === chosen)) {
        throw new ReplayError(
          `Policy ${JSON.stringify(policy.name)} says request ${request.id} is served by entry ` +
            `${JSON.stringify(chosen)}, which is not in the cache it was shown. The replay would ` +
            'count a hit against an entry it does not hold and could not say what response was ' +
            'served. Return an id taken from the entries argument, or null.',
          'badPolicy',
          request.id,
        );
      }
      return chosen;
    },

    admit(request, response) {
      const decision = policy.admit(request, response);
      // Same rule, same reason: `undefined` here builds a cache that
      // admits nothing and reports a hit rate of zero as a measurement.
      if (decision === null) return null;
      if (typeof decision !== 'object') {
        throw new ReplayError(
          `Policy ${JSON.stringify(policy.name)} returned ${typeof decision} from admit for ` +
            `request ${request.id}; it has to return an admission decision object or null. ` +
            'Undefined is not null, and a policy that forgets to return admits nothing.',
          'badPolicy',
          request.id,
        );
      }
      // A Promise is an object, so an `async admit` passes the check
      // above, arrives with an undefined ttl, and is read as an immediate
      // unexpiring admission — even when it eventually resolves to null.
      // The candidate cache is then built from admissions the policy
      // never made, and the hit rate is a measurement of nothing.
      if (typeof (decision as { then?: unknown }).then === 'function') {
        throw new ReplayError(
          `Policy ${JSON.stringify(policy.name)} returned a thenable from admit for request ` +
            `${request.id}. Admission is synchronous: the replay has to know what entered the ` +
            'cache before it can decide the next request, and an object with a `then` reads as ' +
            'an immediate admission with no expiry whatever it later resolves to.',
          'badPolicy',
          request.id,
        );
      }
      const ttl = decision.ttl;
      if (ttl !== undefined && (!Number.isSafeInteger(ttl) || ttl < 1)) {
        throw new ReplayError(
          `Policy ${JSON.stringify(policy.name)} admitted request ${request.id} with a ttl of ` +
            `${String(ttl)}. A time-to-live is a whole number of log ticks, at least one — a ` +
            'zero or a fraction expires the entry at a clock value the log never reaches exactly, ' +
            'so it either lives forever or dies on admission depending on the stamps. Omit ttl ' +
            'for an entry that does not expire.',
          'badPolicy',
          request.id,
        );
      }
      return decision;
    },
  };
  return guarded;
}

/**
 * Cosine similarity, with the degenerate cases refused rather than returned.
 *
 * Both refusals matter more here than in a scoring pipeline. A NaN score
 * clears no threshold, so it turns into a miss; a miss turns into a live
 * call and an admission; and the replay reports a policy that never hits
 * and a cache full of entries nobody wanted. The failure looks like a
 * finding.
 */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (!Array.isArray(a) || !Array.isArray(b)) {
    throw new ReplayError('Cosine similarity needs two arrays of numbers.', 'badArgs');
  }
  if (a.length !== b.length) {
    throw new ReplayError(
      `Cannot compare a ${a.length}-dimension embedding with a ${b.length}-dimension one. Two ` +
        'embedding models in one log is not a similarity problem, it is a log problem — replay ' +
        'each model window separately.',
      'badArgs',
    );
  }
  if (a.length === 0) {
    throw new ReplayError('Cannot take a cosine of two empty embeddings.', 'badArgs');
  }

  let dot = 0;
  let scale = 0;
  let normA = 0;
  let normB = 0;
  for (let index = 0; index < a.length; index++) {
    const left = a[index];
    const right = b[index];
    if (
      typeof left !== 'number' ||
      typeof right !== 'number' ||
      !Number.isFinite(left) ||
      !Number.isFinite(right)
    ) {
      throw new ReplayError(
        `Position ${index} of the embeddings holds ${String(left)} and ${String(right)}. A cosine ` +
          'over a hole or an infinity is NaN, and NaN clears no threshold, so the request would ' +
          'miss for a reason that has nothing to do with the policy under test.',
        'badArgs',
      );
    }
    if (Math.abs(left) > scale) scale = Math.abs(left);
    if (Math.abs(right) > scale) scale = Math.abs(right);
  }

  // Scaled, because squaring is where a perfectly finite vector stops
  // being finite. Two identical arrays of Number.MAX_VALUE give
  // Infinity / Infinity — NaN, from an input that passed every check
  // above, on a pair that is exactly similar.
  if (scale === 0) {
    throw new ReplayError(
      'A zero vector has no direction, so its cosine against anything is zero over zero. An ' +
        'embedder that returned all zeros failed, and treating that as "similar to nothing" ' +
        'hides the failure inside a hit rate. Drop the request from the log or key it exactly.',
      'badArgs',
    );
  }
  for (let index = 0; index < a.length; index += 1) {
    const left = (a[index] as number) / scale;
    const right = (b[index] as number) / scale;
    dot += left * right;
    normA += left * left;
    normB += right * right;
  }

  if (normA === 0 || normB === 0) {
    throw new ReplayError(
      'A zero vector has no direction, so its cosine against anything is zero over zero. An ' +
        'embedder that returned all zeros failed, and treating that as "similar to nothing" ' +
        'hides the failure inside a hit rate. Drop the request from the log or key it exactly.',
      'badArgs',
    );
  }
  const cosine = dot / Math.sqrt(normA * normB);
  if (!Number.isFinite(cosine)) {
    throw new ReplayError(
      `The cosine of these embeddings is ${String(cosine)}. Every component is finite, so the ` +
        'loss happened in the arithmetic, and a score that is not a number cannot be compared ' +
        'against a threshold in either direction.',
      'badArgs',
    );
  }
  return cosine;
}

export interface SimilarityPolicyOptions {
  /** Shown in reports. Defaults to a description of the threshold. */
  readonly name?: string;
  /** An entry answers the request when its similarity is at least this. */
  readonly threshold: number;
  /** Ticks each admitted entry stays visible for. Omit for no expiry. */
  readonly ttl?: number;
  readonly capacity?: number;
  readonly evict?: EvictionOrder;
  /**
   * How close an entry is to a request.
   *
   * Injected, because the embedder is the caller's and its geometry is not
   * this module's business. Defaults to a cosine over the embeddings,
   * falling back to key equality when either side has no vector.
   */
  readonly similarity?: (request: ReplayRequest, entry: CacheEntry) => number;
  /** Whether a live response is worth caching. Defaults to always. */
  readonly admit?: (request: ReplayRequest, response: string) => boolean;
}

function defaultSimilarity(request: ReplayRequest, entry: CacheEntry): number {
  if (request.embedding === undefined || entry.embedding === undefined) {
    // Without vectors the only defensible answer is exact identity. A
    // string-distance guess here would make the replay's hit rate a
    // property of this module rather than of the policy being evaluated.
    return request.key === entry.key ? 1 : 0;
  }
  return cosineSimilarity(request.embedding, entry.embedding);
}

/**
 * The ordinary semantic cache: nearest entry above a threshold.
 *
 * Ties are broken by the later admission and then by entry id, in that
 * order, because a replay whose result depends on the iteration order of a
 * map is a replay that cannot be compared against itself. There is no
 * randomness and no clock anywhere in the decision.
 */
export function similarityPolicy(options: SimilarityPolicyOptions): Policy {
  const { threshold } = options;
  if (typeof threshold !== 'number' || !Number.isFinite(threshold)) {
    throw new ReplayError(
      `A similarity policy needs a finite threshold, and got ${String(threshold)}. A threshold ` +
        'of NaN compares false against every score, so the policy would never hit.',
      'badPolicy',
    );
  }
  if (options.ttl !== undefined && (!Number.isSafeInteger(options.ttl) || options.ttl < 1)) {
    throw new ReplayError(
      `A similarity policy ttl has to be a whole number of at least one tick, and got ` +
        `${String(options.ttl)}.`,
      'badPolicy',
    );
  }
  const similarity = options.similarity ?? defaultSimilarity;
  const shouldAdmit = options.admit;
  const ttl = options.ttl;

  return guardPolicy({
    name: options.name ?? `similarity>=${threshold}`,
    capacity: options.capacity,
    evict: options.evict,

    lookup(request, entries) {
      let best: CacheEntry | undefined;
      let bestScore = -Infinity;
      for (const entry of entries) {
        const score = similarity(request, entry);
        if (typeof score !== 'number' || !Number.isFinite(score)) {
          throw new ReplayError(
            `The similarity function returned ${String(score)} comparing request ${request.id} ` +
              `with entry ${entry.id}. A NaN score is below every threshold, so the request would ` +
              'be recorded as a miss and the policy blamed for a broken comparison; an infinite ' +
              'one is above every threshold, so an overflowing scorer would serve that entry ' +
              'ahead of every real match and report the inflated hit rate as a finding.',
            'badPolicy',
            request.id,
          );
        }
        if (score < threshold) continue;
        if (best === undefined || score > bestScore) {
          best = entry;
          bestScore = score;
          continue;
        }
        if (score === bestScore) {
          // Deterministic tie-break. Freshest first, then id. Leaving this
          // to insertion order means the same log and the same policy give
          // different answers once eviction reorders the array.
          if (
            entry.admittedAt > best.admittedAt ||
            (entry.admittedAt === best.admittedAt && entry.id < best.id)
          ) {
            best = entry;
          }
        }
      }
      return best === undefined ? null : best.id;
    },

    admit(request, response) {
      if (shouldAdmit !== undefined) {
        const wanted = shouldAdmit(request, response);
        // Not truthiness. A callback that falls off the end returns
        // undefined, which reads as "do not admit" — a report with
        // missing admissions, understated hits, and no error anywhere to
        // say the adapter is broken.
        if (typeof wanted !== 'boolean') {
          throw new ReplayError(
            `The admit callback returned ${String(wanted)} for request ${request.id}; it has to ` +
              'return true or false. Undefined is what a function returns when it forgets to, ' +
              'and reading that as a decline builds a cache that admits nothing.',
            'badPolicy',
            request.id,
          );
        }
        if (!wanted) return null;
      }
      return ttl === undefined ? {} : { ttl };
    },
  });
}
