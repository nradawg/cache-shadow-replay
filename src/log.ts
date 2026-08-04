/**
 * The log, and the checks that decide whether it is a log of THIS cache.
 *
 * A shadow replay is a claim about a cache that never ran. The only
 * evidence for it is the log, so a log that quietly disagrees with the
 * cache it came from produces a confident number about nothing. Three
 * disagreements are common enough to refuse outright.
 *
 * A HIT WITH NO ENTRY BEHIND IT. The log says request 41 was served by
 * entry 12, and nothing earlier in the log ever admitted entry 12. Either
 * the cache was warm when logging started or entries arrive from somewhere
 * the log does not record. A replay from a cold cache then counts request
 * 41 as a miss, and the candidate policy takes the blame for a warm-up
 * artefact.
 *
 * A CLOCK THAT GOES BACKWARDS. Time-to-live arithmetic on an unordered log
 * expires entries before they were admitted, so the replayed cache is
 * emptier than any real one and every candidate looks worse than it is.
 *
 * A MISS WITH NO RESPONSE. A miss means a live call happened, and what that
 * call returned is the only thing that can enter the cache. A log that
 * records the miss and drops the body cannot be replayed at all — not
 * because the arithmetic is hard, but because the entry's contents are
 * simply not known.
 *
 * The request handed to a policy during replay is deliberately narrower
 * than the logged one: it carries the identity and the clock and nothing
 * about what production decided. A policy that can see the observed outcome
 * can reproduce it, and a replay that reproduces the log by construction
 * measures nothing.
 */

export type ReplayErrorCode =
  | 'badArgs'
  | 'badLog'
  | 'badPolicy'
  | 'policyMismatch'
  | 'undeterminable';

export class ReplayError extends Error {
  constructor(
    message: string,
    readonly code: ReplayErrorCode,
    /** The logged request the failure is about, when the failure has one. */
    readonly requestId?: string,
  ) {
    super(message);
    this.name = 'ReplayError';
  }
}

/**
 * What production did with a request.
 *
 * A miss carries the response because the live call really happened and the
 * body is the only thing a replay can admit. A hit carries no response, and
 * that absence is the whole difficulty this library exists for — see
 * `replay`.
 */
export type ObservedOutcome =
  | { readonly outcome: 'hit'; readonly servedBy: string }
  | {
      readonly outcome: 'miss';
      readonly response: string;
      /** Whether the live policy put the response in the cache. */
      readonly admitted: boolean;
    };

export interface LoggedRequest {
  readonly id: string;
  /** Canonical request identity — what an exact-match cache would key on. */
  readonly key: string;
  /** The vector a similarity policy compares. Optional; absent means key equality. */
  readonly embedding?: readonly number[];
  /**
   * A logical clock, non-decreasing across the log.
   *
   * Deliberately supplied rather than read from a wall clock: a replay that
   * consults `Date.now()` gives a different answer every time it runs, and
   * a policy comparison that moves between runs cannot be acted on.
   */
  readonly at: number;
  readonly observed: ObservedOutcome;
}

/**
 * The request as a policy sees it during replay.
 *
 * `observed` is stripped. Handing a policy the production outcome lets it
 * echo that outcome back, and a replay that agrees with the log because the
 * policy read the log has measured nothing at all.
 */
export interface ReplayRequest {
  readonly id: string;
  readonly key: string;
  readonly embedding?: readonly number[];
  readonly at: number;
}

export interface CacheEntry {
  /** The id of the logged request whose live call produced this entry. */
  readonly id: string;
  readonly key: string;
  readonly embedding?: readonly number[];
  /** Verbatim from the live call. Never synthesised. */
  readonly response: string;
  readonly admittedAt: number;
  /** Clock value at which the entry stops being visible, or null for never. */
  readonly expiresAt: number | null;
  /** Clock value of the last request this entry served, or its admission. */
  readonly lastUsedAt: number;
  /**
   * Replay position of that last use — a strictly increasing counter, not
   * a clock value.
   *
   * The log clock is a logical tick and a real cache serves many requests
   * inside one, so recency ordering cannot come from it: two entries
   * touched at the same tick tie, and a tie decided by array position is
   * not least-recently-used.
   */
  readonly usedAt: number;
}

export function toReplayRequest(logged: LoggedRequest): ReplayRequest {
  const request: ReplayRequest = {
    id: logged.id,
    key: logged.key,
    embedding: logged.embedding === undefined ? undefined : Object.freeze([...logged.embedding]),
    at: logged.at,
  };
  return Object.freeze(request);
}

function badLog(message: string, requestId?: string): ReplayError {
  return new ReplayError(message, 'badLog', requestId);
}

/**
 * Everything that has to hold before a replay means anything.
 *
 * Run eagerly, over the whole log, before a single decision is taken. A
 * validator that checks each request as the replay reaches it reports the
 * fourth problem after three thousand requests have already been scored,
 * and the caller has to decide whether to trust a partial number.
 */
export function validateLog(log: readonly LoggedRequest[]): void {
  if (!Array.isArray(log)) {
    throw badLog(
      `A replay needs an array of logged requests, and got ${typeof log}. Read the production ` +
        'log into an array before replaying it.',
    );
  }
  if (log.length === 0) {
    throw badLog(
      'A log with no requests establishes nothing: there is no hit rate to compare and no cache ' +
        'to build. Replay a log with at least one request.',
    );
  }

  const seen = new Set<string>();
  const admitted = new Set<string>();
  let previousAt: number | undefined;

  for (const [index, logged] of log.entries()) {
    if (logged === null || typeof logged !== 'object') {
      throw badLog(`Entry ${index} of the log is ${String(logged)}, not a logged request.`);
    }
    if (typeof logged.id !== 'string' || logged.id.length === 0) {
      throw badLog(`Entry ${index} of the log has no id; every request needs a non-empty id.`);
    }
    if (seen.has(logged.id)) {
      // Entry identity is request identity. Two requests sharing an id make
      // "served by 12" ambiguous, and a replay that picks the wrong 12 is
      // wrong about the response it served with no way to notice.
      throw badLog(
        `Two requests in the log share the id ${JSON.stringify(logged.id)}. Cache entries are ` +
          'named after the request whose live call produced them, so duplicate ids make it ' +
          'impossible to say which entry a later hit was served by. Give every request a ' +
          'distinct id.',
        logged.id,
      );
    }
    seen.add(logged.id);

    if (typeof logged.key !== 'string' || logged.key.length === 0) {
      throw badLog(
        `Request ${logged.id} has no key. The key is what an exact-match policy compares, and a ` +
          'replay cannot fall back to anything else.',
        logged.id,
      );
    }
    if (!Number.isSafeInteger(logged.at)) {
      throw badLog(
        `Request ${logged.id} is stamped ${String(logged.at)}; the log clock has to be a safe ` +
          'integer so that time-to-live arithmetic stays exact.',
        logged.id,
      );
    }
    if (previousAt !== undefined && logged.at < previousAt) {
      throw badLog(
        `Request ${logged.id} is stamped ${logged.at}, which is earlier than the ${previousAt} on ` +
          'the request before it. A replay walks the log in order and expires entries against ' +
          'that clock, so a clock that goes backwards expires entries before they were admitted ' +
          'and reports a cache colder than any that ran. Sort the log by time before replaying it.',
        logged.id,
      );
    }
    previousAt = logged.at;

    if (logged.embedding !== undefined) {
      if (!Array.isArray(logged.embedding) || logged.embedding.length === 0) {
        throw badLog(
          `Request ${logged.id} has an embedding that is not a non-empty array. Omit the field ` +
            'entirely for a request with no vector rather than passing an empty one.',
          logged.id,
        );
      }
      for (const [position, value] of logged.embedding.entries()) {
        if (typeof value !== 'number' || !Number.isFinite(value)) {
          throw badLog(
            `Request ${logged.id} has ${String(value)} at position ${position} of its embedding. ` +
              'A cosine over a hole or an infinity is NaN, and a NaN similarity clears no ' +
              'threshold, so the request would miss for a reason that has nothing to do with ' +
              'the policy under test.',
            logged.id,
          );
        }
      }
    }

    const observed: unknown = logged.observed;
    if (observed === null || typeof observed !== 'object') {
      throw badLog(
        `Request ${logged.id} records no observed outcome. A replay is scored against what ` +
          'production did, so every logged request needs one.',
        logged.id,
      );
    }
    const outcome = (observed as { outcome?: unknown }).outcome;
    if (outcome === 'hit') {
      const servedBy = (observed as { servedBy?: unknown }).servedBy;
      if (typeof servedBy !== 'string' || servedBy.length === 0) {
        throw badLog(
          `Request ${logged.id} is logged as a hit with no servedBy. Which entry answered it ` +
            'decides whether a candidate policy serving a different entry is an improvement or a ' +
            'regression, so the replay will not proceed without it.',
          logged.id,
        );
      }
      if (!admitted.has(servedBy)) {
        throw badLog(
          `Request ${logged.id} says it was served by entry ${JSON.stringify(servedBy)}, and ` +
            'nothing earlier in the log admitted that entry. Either the cache was already warm ' +
            'when logging started, or entries reach it from somewhere the log does not record. ' +
            'A replay starts from a cold cache, so it would count this request as a miss and ' +
            'charge the candidate policy for a warm-up artefact. Log from a cold cache, or drop ' +
            'the prefix whose entries the log does not contain.',
          logged.id,
        );
      }
    } else if (outcome === 'miss') {
      const response = (observed as { response?: unknown }).response;
      const wasAdmitted = (observed as { admitted?: unknown }).admitted;
      if (typeof response !== 'string') {
        throw badLog(
          `Request ${logged.id} is logged as a miss with no response body. A miss means a live ` +
            'call happened, and what it returned is the only thing a replay can put in the ' +
            'cache. Log the response body for misses, or the counterfactual cache cannot be ' +
            'built at all.',
          logged.id,
        );
      }
      if (typeof wasAdmitted !== 'boolean') {
        throw badLog(
          `Request ${logged.id} does not say whether its live response was admitted. Whether ` +
            'production cached the answer is a policy decision, and the replay checks the live ' +
            'policy against it before trusting the live policy with a counterfactual.',
          logged.id,
        );
      }
      if (wasAdmitted) admitted.add(logged.id);
    } else {
      throw badLog(
        `Request ${logged.id} has an observed outcome of ${JSON.stringify(String(outcome))}; it ` +
          'has to be exactly "hit" or "miss".',
        logged.id,
      );
    }
  }
}
