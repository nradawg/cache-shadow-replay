import { describe, expect, it } from 'vitest';
import {
  naiveReplay,
  replay,
  similarityPolicy,
  validateLog,
  verifyLive,
  ReplayError,
  type CacheEntry,
  type LoggedRequest,
  type ReplayResponses,
  type ObservedOutcome,
  type Policy,
  type ReplayRequest,
} from '../src/index.js';

const miss = (response: string, admitted = true): ObservedOutcome => ({
  outcome: 'miss',
  response,
  admitted,
});

const hit = (servedBy: string): ObservedOutcome => ({ outcome: 'hit', servedBy });

const req = (
  id: string,
  at: number,
  observed: ObservedOutcome,
  key: string = id,
): LoggedRequest => ({ id, key, at, observed });

/**
 * A pairwise similarity table rather than embeddings, so the numbers in
 * these tests are the numbers the policy sees — a cosine over hand-written
 * vectors would put arithmetic between the fixture and the assertion.
 */
function tableOf(pairs: Readonly<Record<string, number>>) {
  return (request: ReplayRequest, entry: CacheEntry): number => {
    if (request.key === entry.key) return 1;
    const pair = [request.key, entry.key].sort().join('|');
    return pairs[pair] ?? 0;
  };
}

// q2 is 0.7 from q1; q4 is 0.8 from q2; q5 is 0.95 from q3. At a threshold
// of 0.9 none of the first four hits anything, so production makes four
// live calls and admits four entries.
const nearness = tableOf({
  'q1|q2': 0.7,
  'q1|q3': 0.2,
  'q1|q4': 0.1,
  'q1|q5': 0.1,
  'q2|q3': 0.5,
  'q2|q4': 0.8,
  'q2|q5': 0.1,
  'q3|q4': 0.1,
  'q3|q5': 0.95,
  'q4|q5': 0.1,
});

const productionLog = (): LoggedRequest[] => [
  req('q1', 1, miss('R1')),
  req('q2', 2, miss('R2')),
  req('q3', 3, miss('R3')),
  req('q4', 4, miss('R4')),
  req('q5', 5, hit('q3')),
];

const live = () => similarityPolicy({ name: 'live@0.9', threshold: 0.9, similarity: nearness });
const looser = () =>
  similarityPolicy({ name: 'candidate@0.6', threshold: 0.6, similarity: nearness });
const stricter = () =>
  similarityPolicy({ name: 'candidate@0.99', threshold: 0.99, similarity: nearness });

async function catchReplayError(run: () => unknown): Promise<ReplayError> {
  try {
    await run();
  } catch (error) {
    if (error instanceof ReplayError) return error;
    throw error;
  }
  throw new Error('Expected a ReplayError and nothing was thrown');
}

// ---------------------------------------------------------------------------
// The log has to be a log of this cache
// ---------------------------------------------------------------------------

describe('a log that disagrees with the cache it came from is refused', () => {
  it('will not replay a hit served by an entry nothing admitted', async () => {
    // The warm-cache trap. A replay starts cold, so this request would be
    // scored as a miss and the candidate charged for a warm-up artefact.
    const log = [req('a', 1, miss('A')), req('b', 2, hit('ghost'))];
    expect(() => validateLog(log)).toThrow(/nothing earlier in the log admitted/);
  });

  it('will not replay a hit served by an entry the live policy declined to admit', async () => {
    const log = [req('a', 1, miss('A', false)), req('b', 2, hit('a'))];
    expect(() => validateLog(log)).toThrow(/nothing earlier in the log admitted/);
  });

  it('will not replay a clock that goes backwards', async () => {
    // Time-to-live arithmetic on an unsorted log expires entries before
    // they were admitted, so every candidate looks worse than it is.
    const log = [req('a', 5, miss('A')), req('b', 2, miss('B'))];
    expect(() => validateLog(log)).toThrow(/earlier than the 5 on the request before it/);
  });

  it('accepts two requests stamped at the same tick', async () => {
    // Non-decreasing, not strictly increasing. Batched traffic shares a
    // millisecond, and refusing it would reject most real logs.
    expect(() => validateLog([req('a', 3, miss('A')), req('b', 3, miss('B'))])).not.toThrow();
  });

  it('will not replay a miss with no response body', async () => {
    const log = [{ id: 'a', key: 'a', at: 1, observed: { outcome: 'miss', admitted: true } }];
    expect(() => validateLog(log as unknown as LoggedRequest[])).toThrow(/no response body/);
  });

  it('rejects duplicate request ids, because entries are named after requests', async () => {
    const log = [req('a', 1, miss('A')), req('a', 2, miss('A2'))];
    expect(() => validateLog(log)).toThrow(/share the id/);
  });

  it('rejects a non-integer clock', async () => {
    expect(() => validateLog([req('a', 1.5, miss('A'))])).toThrow(/safe integer/);
  });

  it('rejects an embedding holding a hole or an infinity', async () => {
    const log = [{ id: 'a', key: 'a', at: 1, embedding: [1, NaN], observed: miss('A') }];
    expect(() => validateLog(log as unknown as LoggedRequest[])).toThrow(/clears no threshold/);
  });

  it('refuses an empty log rather than reporting a hit rate of zero over nothing', async () => {
    expect(() => validateLog([])).toThrow(/establishes nothing/);
    expect(() => naiveReplay({ log: [], candidate: looser() })).toThrow(ReplayError);
  });
});

// ---------------------------------------------------------------------------
// Verify before predicting
// ---------------------------------------------------------------------------

describe('the live policy has to reproduce the log before anything is predicted', () => {
  it('reproduces the observed hit rate exactly, with no divergences', async () => {
    const report = await verifyLive(productionLog(), live());
    expect(report.hits).toBe(1);
    expect(report.misses).toBe(4);
    expect(report.hitRate).toBeCloseTo(0.2, 12);
    expect(report.admissions).toBe(4);
    expect(report.finalCacheSize).toBe(4);
    expect(report.divergences).toEqual([]);
  });

  it('rejects a live policy whose threshold turns a logged hit into a miss', async () => {
    // Reported as a mismatch, not as undeterminable. Both are true; only
    // the first tells the caller which input was wrong.
    const error = await catchReplayError(async () => await verifyLive(productionLog(), stricter()));
    expect(error.code).toBe('policyMismatch');
    expect(error.requestId).toBe('q5');
    expect(error.message).toMatch(/not the policy that produced this log/);
  });

  it('rejects a live policy that hits the right rate from the wrong entry', async () => {
    // Same outcome, different contents. The rate agrees and the cache has
    // already drifted, so everything after this point is fiction.
    const log = [req('s1', 1, miss('S1')), req('s2', 2, miss('S2')), req('s3', 3, hit('s1'))];
    const confused = similarityPolicy({
      name: 'confused',
      threshold: 0.9,
      similarity: tableOf({ 's1|s3': 0.91, 's2|s3': 0.95 }),
    });
    const error = await catchReplayError(async () => await verifyLive(log, confused));
    expect(error.code).toBe('policyMismatch');
    expect(error.message).toMatch(/rate agrees and the contents do not/);
  });

  it('rejects a live policy that disagrees about admission alone', async () => {
    const log = [req('a', 1, miss('A', false))];
    const error = await catchReplayError(async () =>
      await verifyLive(log, similarityPolicy({ name: 'admits', threshold: 1 })),
    );
    expect(error.code).toBe('policyMismatch');
    expect(error.message).toMatch(/Admission decides what the cache holds/);
  });

  it('runs before the candidate, so a bad live policy is never blamed on the candidate', async () => {
    const error = await catchReplayError(async () =>
      await replay({ log: productionLog(), live: stricter(), candidate: looser() }),
    );
    expect(error.code).toBe('policyMismatch');
  });
});

// ---------------------------------------------------------------------------
// The counterfactual
// ---------------------------------------------------------------------------

describe('the counterfactual builds only the cache the candidate would have had', () => {
  it('never admits an entry for a request the candidate would have hit', async () => {
    const { candidate } = await replay({ log: productionLog(), live: live(), candidate: looser() });
    const q2 = candidate.decisions.find((decision) => decision.id === 'q2');
    expect(q2?.outcome).toBe('hit');
    expect(q2?.admitted).toBe(false);
    expect(candidate.decisions.some((each) => each.outcome === 'hit' && each.admitted)).toBe(false);
  });

  it('misses a later request because the entry it needed was never created', async () => {
    // q4 sits 0.8 from q2, comfortably over the candidate's threshold — and
    // the candidate hit q2, so no live call, so no entry for q4 to find.
    const { candidate } = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(candidate.decisions.find((decision) => decision.id === 'q4')?.outcome).toBe('miss');
  });

  it('ends with a smaller cache than production reached', async () => {
    const result = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(result.candidate.finalCacheSize).toBe(3);
    expect(result.live.finalCacheSize).toBe(4);
  });

  it('reports the honest hit rate', async () => {
    const { candidate } = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(candidate.hits).toBe(2);
    expect(candidate.hitRate).toBeCloseTo(0.4, 12);
    expect(candidate.basis).toBe('counterfactual');
    expect(candidate.admissions).toBeLessThanOrEqual(candidate.liveCalls);
  });

  it('hands the policy a request with no trace of what production decided', async () => {
    // A policy that can read the observed outcome can echo it, and a replay
    // that reproduces the log because the policy read the log measures
    // nothing at all.
    const seen: ReplayRequest[] = [];
    const spy: Policy = {
      name: 'spy',
      lookup(request) {
        seen.push(request);
        return null;
      },
      admit: () => ({}),
    };
    await replay({ log: productionLog(), live: live(), candidate: spy, resolve: () => 'shadow' });
    expect(seen).toHaveLength(5);
    for (const request of seen) {
      expect(Object.keys(request).sort()).toEqual(['at', 'embedding', 'id', 'key']);
    }
  });

  it('gives the same report twice for the same inputs', async () => {
    const first = await replay({ log: productionLog(), live: live(), candidate: looser() });
    const second = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(second).toEqual(first);
  });
});

// ---------------------------------------------------------------------------
// The density inflation, measured
// ---------------------------------------------------------------------------

describe('replaying the observed admissions inflates the cache and the hit rate with it', () => {
  it('reports a higher hit rate than the honest counterfactual', async () => {
    const honest = (await replay({ log: productionLog(), live: live(), candidate: looser() }))
      .candidate;
    const naive = naiveReplay({ log: productionLog(), candidate: looser() });
    expect(naive.hitRate).toBeCloseTo(0.6, 12);
    expect(honest.hitRate).toBeCloseTo(0.4, 12);
    expect(naive.hitRate).toBeGreaterThan(honest.hitRate);
  });

  it('holds an entry the candidate would never have created', async () => {
    const naive = naiveReplay({ log: productionLog(), candidate: looser() });
    // q4 hits, and the only thing near enough to serve it is the entry q2's
    // live call left behind — a call the candidate would not have made.
    expect(naive.decisions.find((decision) => decision.id === 'q4')?.servedBy).toBe('q2');
    expect(naive.decisions.find((decision) => decision.id === 'q2')?.outcome).toBe('hit');
    expect(naive.decisions.find((decision) => decision.id === 'q2')?.admitted).toBe(true);
  });

  it('admits more entries than it made live calls, which no cache can do', async () => {
    const naive = naiveReplay({ log: productionLog(), candidate: looser() });
    expect(naive.admissions).toBe(4);
    expect(naive.liveCalls).toBe(2);
    expect(naive.admissions).toBeGreaterThan(naive.liveCalls);
  });

  it('ends denser than the honest replay', async () => {
    const honest = (await replay({ log: productionLog(), live: live(), candidate: looser() }))
      .candidate;
    const naive = naiveReplay({ log: productionLog(), candidate: looser() });
    expect(naive.finalCacheSize).toBeGreaterThan(honest.finalCacheSize);
  });

  it('labels its own basis so a report cannot be mistaken for an honest one', async () => {
    expect(naiveReplay({ log: productionLog(), candidate: looser() }).basis).toBe(
      'observedAdmissions',
    );
  });

  it('is wrong in whichever direction the divergence runs, not merely optimistic', async () => {
    // A two-slot cache with recency eviction. The candidate hits a1 at a2,
    // which refreshes that entry and keeps it alive to answer a4. The naive
    // run admits an entry for a2 anyway, which pushes the entry a4 needed
    // out of the cache — so here the shortcut UNDERSTATES the candidate.
    const closeness = tableOf({ 'a1|a2': 0.7, 'a1|a4': 0.95 });
    const log = [
      req('a1', 1, miss('A1')),
      req('a2', 2, miss('A2')),
      req('a3', 3, miss('A3')),
      req('a4', 4, miss('A4')),
    ];
    const bounded = (name: string, threshold: number) =>
      similarityPolicy({
        name,
        threshold,
        capacity: 2,
        evict: 'leastRecentlyUsed',
        similarity: closeness,
      });

    const honest = (
      await replay({
        log,
        live: bounded('live', 0.9),
        candidate: bounded('candidate', 0.6),
      })
    ).candidate;
    const naive = naiveReplay({ log, candidate: bounded('candidate', 0.6) });

    expect(honest.hitRate).toBeCloseTo(0.5, 12);
    expect(naive.hitRate).toBeCloseTo(0.25, 12);
    expect(naive.hitRate).toBeLessThan(honest.hitRate);
    expect(honest.decisions.find((decision) => decision.id === 'a4')?.servedBy).toBe('a1');
  });
});

// ---------------------------------------------------------------------------
// Fail closed
// ---------------------------------------------------------------------------

describe('a replay refuses to score what it cannot determine without a live call', () => {
  it('refuses when the candidate misses a request production served from cache', async () => {
    const error = await catchReplayError(async () =>
      await replay({ log: productionLog(), live: live(), candidate: stricter() }),
    );
    expect(error.code).toBe('undeterminable');
    expect(error.requestId).toBe('q5');
    expect(error.message).toMatch(/no live call was made and the log holds no response/);
    expect(error.message).toMatch(/Supply the body through the resolve option/);
  });

  it('continues when a resolver supplies the missing body', async () => {
    const result = await replay({
      log: productionLog(),
      live: live(),
      candidate: stricter(),
      resolve: (request) => (request.id === 'q5' ? 'R5' : undefined),
    });
    expect(result.candidate.hits).toBe(0);
    expect(result.candidate.admissions).toBe(5);
    expect(result.candidate.divergences).toEqual([
      { id: 'q5', kind: 'hitBecameMiss', observed: 'q3', candidate: null },
    ]);
  });

  it('still refuses when the resolver declines to supply one', async () => {
    const error = await catchReplayError(async () =>
      await replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        resolve: () => undefined,
      }),
    );
    expect(error.code).toBe('undeterminable');
  });

  it('rejects a resolver that returns something other than a response body', async () => {
    const error = await catchReplayError(async () =>
      await replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        resolve: () => 42 as unknown as string,
      }),
    );
    expect(error.code).toBe('badArgs');
    expect(error.message).toMatch(/has to return the response body as a string/);
  });

  it('takes a promise from the resolver, because a model client returns one', async () => {
    // The shadow call is a network call. A synchronous-only resolver would
    // force the caller to precompute every response, which cannot be done:
    // WHICH requests need one depends on decisions the replay has not made.
    const asked: string[] = [];
    const result = await replay({
      log: productionLog(),
      live: live(),
      candidate: stricter(),
      resolve: async (request) => {
        asked.push(request.id);
        await Promise.resolve();
        return `shadow:${request.id}`;
      },
    });
    expect(result.candidate.decisions).toHaveLength(productionLog().length);
    expect(asked.length).toBeGreaterThan(0);
  });

  it('awaits each shadow call before deciding the next request', async () => {
    // Request n+1's cache state depends on what n's call returned, so
    // overlapping them would be answering about a cache that does not
    // exist yet.
    let inFlight = 0;
    let overlapped = false;
    const order: string[] = [];
    await replay({
      log: productionLog(),
      live: live(),
      candidate: stricter(),
      resolve: async (request) => {
        inFlight += 1;
        if (inFlight > 1) overlapped = true;
        await Promise.resolve();
        order.push(request.id);
        inFlight -= 1;
        return 'shadow';
      },
    });
    expect(overlapped).toBe(false);
    expect(order).toEqual([...order].sort());
  });

  it('rejects a promise that resolves to something other than a string', async () => {
    await expect(
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        resolve: async () => 42 as unknown as string,
      }),
    ).rejects.toThrow(/has to return the response body as a string/);
  });

  it('lets a rejected shadow call surface as itself', async () => {
    // A model client that 500s is not an undeterminable request; it is a
    // failed call, and flattening the two would have the caller raise
    // retainWrites at a network problem.
    await expect(
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        resolve: async () => {
          throw new Error('429 from the model');
        },
      }),
    ).rejects.toThrow(/429 from the model/);
  });

  it('scores the log it validated, not the one the caller keeps writing to', async () => {
    // Both passes iterate across awaits now. A producer appending while a
    // shadow call is pending would have the candidate pass score a
    // different set of requests than the live pass verified — two reports
    // that disagree about how many requests there were, presented as one
    // replay of one log.
    const log = productionLog();
    const size = log.length;
    const result = await replay({
      log,
      live: live(),
      candidate: stricter(),
      resolve: async () => {
        log.push(req('injected', 99, miss('X')));
        return 'shadow';
      },
    });
    expect(log.length).toBeGreaterThan(size);
    expect(result.live.requests).toBe(size);
    expect(result.candidate.requests).toBe(size);
    expect(result.candidate.decisions.some((each) => each.id === 'injected')).toBe(false);
  });

  it('does not pay for the same shadow call twice across a retry', async () => {
    // Model calls cost money and are not deterministic. A run that dies on
    // request 800 must not re-bill the 799 that succeeded — and a retry
    // that gets different bodies builds a different cache and reports a
    // different number for the same experiment.
    const responses = new Map<string, string>();
    let calls = 0;
    const attempt = () =>
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment: 'retry',
        resolve: async (request) => {
          calls += 1;
          if (calls === 1) throw new Error('429 from the model');
          return `shadow:${request.id}`;
        },
      });

    await expect(attempt()).rejects.toThrow(/429/);
    const first = calls;
    const result = await attempt();
    expect(result.candidate.decisions).toHaveLength(productionLog().length);
    const paid = calls - first;
    // The retry paid only for what the failed run never got an answer for.
    expect(paid).toBeLessThan(calls);
    expect(responses.size).toBe(paid);
  });

  it('prefers a remembered response over calling the resolver again', async () => {
    const responses = new Map<string, string>();
    let calls = 0;
    const run = () =>
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment: 'memo',
        resolve: async () => {
          calls += 1;
          return 'shadow';
        },
      });
    const first = await run();
    const paid = calls;
    const second = await run();
    expect(calls).toBe(paid);
    expect(second.candidate.hitRate).toBe(first.candidate.hitRate);
  });

  it('does not hand one experiment’s response to another', async () => {
    // Request ids are unique within one log and nowhere else. A memo
    // shared across tenants, models, or a changed log would otherwise
    // supply the old body for a colliding id — silently, in the one place
    // the caller is trusting to save money.
    const responses: ReplayResponses = new Map();
    const bodies: string[] = [];
    const run = (experiment: string, body: string) =>
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment,
        resolve: async () => {
          bodies.push(body);
          return body;
        },
      });
    await run('tenant-a', 'A');
    await run('tenant-b', 'B');
    expect(bodies).toContain('A');
    expect(bodies).toContain('B');
  });

  it('will not share a responses map without being told what it belongs to', async () => {
    // No fingerprint this module could compute would separate the runs
    // that matter: the case you share a memo for is the SAME log against
    // a different model or tenant, and a digest over the log cannot see
    // either. So it is asked for rather than guessed.
    await expect(
      replay({
        log: productionLog(),
        live: live(),
        candidate: looser(),
        responses: new Map(),
      }),
    ).rejects.toThrow(/needs a non-empty experiment name/);
    await expect(
      replay({
        log: productionLog(),
        live: live(),
        candidate: looser(),
        responses: new Map(),
        experiment: '',
      }),
    ).rejects.toThrow(/needs a non-empty experiment name/);
  });

  it('keeps the same log against two models apart', async () => {
    // The exact case a log fingerprint would have collided on.
    const responses: ReplayResponses = new Map();
    const bodies: string[] = [];
    const run = (model: string) =>
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment: `acme/${model}/v1`,
        resolve: async () => {
          bodies.push(model);
          return `body-from-${model}`;
        },
      });
    await run('sonnet');
    await run('opus');
    expect(bodies).toContain('sonnet');
    expect(bodies).toContain('opus');
  });

  it('coalesces two concurrent replays onto one paid call', async () => {
    // Two runs each making their own call would build different caches
    // from nondeterministic bodies and report different numbers for the
    // same experiment.
    const responses: ReplayResponses = new Map();
    let calls = 0;
    const run = () =>
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment: 'shared',
        resolve: async () => {
          calls += 1;
          await new Promise((resolve) => setTimeout(resolve, 5));
          return `body-${calls}`;
        },
      });
    const [left, right] = await Promise.all([run(), run()]);
    expect(left.candidate.hitRate).toBe(right.candidate.hitRate);
    expect(calls).toBeLessThan(4);
  });

  it('refuses both of two concurrent replays when the resolver declines', async () => {
    // The stored promise must never resolve to "no response". A second
    // replay awaiting it would otherwise read the absence of a body as a
    // body and report a complete score for a request nobody answered.
    const responses: ReplayResponses = new Map();
    const run = () =>
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment: 'shared',
        resolve: async () => {
          await new Promise((resolve) => setTimeout(resolve, 5));
          return undefined;
        },
      });
    const results = await Promise.allSettled([run(), run()]);
    for (const result of results) {
      expect(result.status).toBe('rejected');
      expect((result as PromiseRejectedResult).reason).toBeInstanceOf(ReplayError);
      expect(((result as PromiseRejectedResult).reason as ReplayError).code).toBe('undeterminable');
    }
    expect(responses.size).toBe(0);
  });

  it('cannot confuse two memo keys that share a separator', async () => {
    // experiment "a" with request "b\u0000c" must not land where
    // experiment "a\u0000b" with request "c" lands.
    const responses: ReplayResponses = new Map();
    const bodies: string[] = [];
    const logFor = (id: string): LoggedRequest[] => [
      req('seed', 1, miss('S'), 'seed'),
      req(id, 2, { outcome: 'hit', servedBy: 'seed' }, 'seed'),
    ];
    const run = async (experiment: string, id: string, body: string) => {
      const result = await replay({
        log: logFor(id),
        live: similarityPolicy({ name: 'exact', threshold: 1 }),
        candidate: similarityPolicy({ name: 'never', threshold: 2 }),
        responses,
        experiment,
        resolve: async () => {
          bodies.push(body);
          return body;
        },
      });
      return result.candidate.decisions;
    };
    await run('a', 'b\u0000c', 'FIRST');
    await run('a\u0000b', 'c', 'SECOND');
    expect(bodies).toEqual(['FIRST', 'SECOND']);
  });

  it('does not remember a call that failed', async () => {
    const responses: ReplayResponses = new Map();
    await expect(
      replay({
        log: productionLog(),
        live: live(),
        candidate: stricter(),
        responses,
        experiment: 'failed',
        resolve: async () => {
          throw new Error('429');
        },
      }),
    ).rejects.toThrow(/429/);
    expect(responses.size).toBe(0);
  });

  it('rejects a responses option that is not a Map', async () => {
    await expect(
      replay({
        log: productionLog(),
        live: live(),
        candidate: looser(),
        responses: {} as unknown as Map<string, string>,
      }),
    ).rejects.toThrow(/has to be a Map/);
  });

  it('rejects a resolve option that is not a function', async () => {
    await expect(replay({
        log: productionLog(),
        live: live(),
        candidate: looser(),
        resolve: 'yes' as unknown as () => string,
      })).rejects.toThrow(/has to be a function/);
  });

  it('never calls the resolver for a request the log already has a body for', async () => {
    let calls = 0;
    await replay({
      log: productionLog(),
      live: live(),
      candidate: looser(),
      resolve: () => {
        calls++;
        return 'unused';
      },
    });
    expect(calls).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// What the report says
// ---------------------------------------------------------------------------

describe('the report describes the replay it actually ran', () => {
  it('names the divergences by kind', async () => {
    const { candidate } = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(candidate.divergences).toEqual([
      { id: 'q2', kind: 'missBecameHit', observed: null, candidate: 'q1' },
    ]);
  });

  it('flags a hit that came from a different entry than production served', async () => {
    // Not a rate change, and worth naming: the same question got a
    // different answer, so a run that looks like a pure win on rate may
    // have changed what users were told.
    const log = [
      req('r1', 1, miss('P1'), 'p'),
      req('r2', 5, hit('r1'), 'p'),
      req('r3', 12, miss('P3'), 'p'),
      req('r4', 13, hit('r3'), 'p'),
    ];
    const result = await replay({
      log,
      live: similarityPolicy({ name: 'live-ttl10', threshold: 1, ttl: 10 }),
      candidate: similarityPolicy({ name: 'candidate-ttl20', threshold: 1, ttl: 20 }),
    });
    expect(result.live.hitRate).toBeCloseTo(0.5, 12);
    expect(result.candidate.hitRate).toBeCloseTo(0.75, 12);
    expect(result.candidate.divergences).toEqual([
      { id: 'r3', kind: 'missBecameHit', observed: null, candidate: 'r1' },
      { id: 'r4', kind: 'servedByDifferentEntry', observed: 'r3', candidate: 'r1' },
    ]);
  });

  it('records the cache size the policy actually saw at each decision', async () => {
    const { candidate } = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(candidate.decisions.map((decision) => decision.cacheSize)).toEqual([0, 1, 1, 2, 3]);
  });

  it('is frozen, so a caller cannot edit a hit rate into it', async () => {
    const { candidate } = await replay({ log: productionLog(), live: live(), candidate: looser() });
    expect(() => {
      (candidate as { hitRate: number }).hitRate = 1;
    }).toThrow(TypeError);
  });
});
