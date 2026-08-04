import { describe, expect, it } from 'vitest';
import {
  cosineSimilarity,
  guardPolicy,
  naiveReplay,
  replay,
  similarityPolicy,
  verifyLive,
  ReplayError,
  type CacheEntry,
  type LoggedRequest,
  type ObservedOutcome,
  type Policy,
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
  embedding?: readonly number[],
): LoggedRequest => ({ id, key, at, observed, ...(embedding ? { embedding } : {}) });

const stub = (over: Partial<Policy> = {}): Policy => ({
  name: 'stub',
  lookup: () => null,
  admit: () => ({}),
  ...over,
});

// ---------------------------------------------------------------------------
// Nothing a caller-supplied policy returns is taken on trust
// ---------------------------------------------------------------------------

describe('what a policy returns is checked before the replay acts on it', () => {
  it('rejects a hit against an entry the cache does not hold', async () => {
    // The replay would count a hit and be unable to say what response was
    // served — a hit rate against nothing.
    const inventing = stub({ lookup: () => 'never-admitted' });
    const log = [req('a', 1, miss('A'))];
    expect(() => naiveReplay({ log, candidate: inventing })).toThrow(/is not in the cache it was shown/);
  });

  it('rejects a hit against an entry that has already expired', async () => {
    // The same failure with a plausible cause: a policy holding an id from
    // an earlier lookup, after the entry timed out.
    let remembered: string | null = null;
    const stale = stub({
      name: 'stale',
      lookup(_request, entries) {
        // Hold the first id ever seen and keep answering with it. The
        // entry behind it times out; the policy does not notice.
        if (remembered !== null) return remembered;
        const first = entries[0];
        if (first === undefined) return null;
        remembered = first.id;
        return first.id;
      },
      admit: () => ({ ttl: 2 }),
    });
    const log = [
      req('a', 1, miss('A')),
      req('b', 2, miss('B')),
      // Far enough past the ttl that the remembered entry is gone.
      req('c', 9, miss('C')),
    ];
    expect(() => naiveReplay({ log, candidate: stale })).toThrow(ReplayError);
  });

  it('rejects a lookup that returns something other than an id or null', async () => {
    const wrong = stub({ lookup: () => 0 as unknown as string });
    expect(() => naiveReplay({ log: [req('a', 1, miss('A'))], candidate: wrong })).toThrow(
      /has to return an entry id or null/,
    );
  });

  it('refuses undefined from lookup rather than reading it as a miss', async () => {
    // A function that falls off the end returns undefined. Reading that as
    // "no entry served this" is the most common bug a policy can have,
    // scored as a complete and entirely plausible hit rate of zero.
    const sloppy = stub({ lookup: () => undefined as unknown as null });
    expect(() => naiveReplay({ log: [req('a', 1, miss('A'))], candidate: sloppy })).toThrow(
      /undefined is not null/,
    );
  });

  it('refuses undefined from admit rather than reading it as a decline', async () => {
    const sloppy = stub({ admit: () => undefined as unknown as null });
    expect(() => naiveReplay({ log: [req('a', 1, miss('A'))], candidate: sloppy })).toThrow(
      /Undefined is not null/,
    );
  });

  it('evicts by replay order, not by a clock two requests can share', async () => {
    // Both entries are touched at tick 3. A real LRU evicts the one
    // touched FIRST; a tie decided by array position evicts whichever the
    // array happened to hold first, which is the other one.
    const log = [
      req('a', 1, miss('A'), 'one'),
      req('b', 2, miss('B'), 'two'),
      req('c', 3, { outcome: 'hit', servedBy: 'b' }, 'two'),
      req('d', 3, { outcome: 'hit', servedBy: 'a' }, 'one'),
      req('e', 4, miss('E'), 'three'),
      req('f', 5, { outcome: 'hit', servedBy: 'a' }, 'one'),
    ];
    // Capacity 2: admitting 'e' at tick 4 evicts the least recently used,
    // which is 'b' (touched at position 3) and not 'a' (position 4) —
    // even though both were last used at clock 3.
    await expect(
      verifyLive(
        log,
        similarityPolicy({ name: 'lru', threshold: 1, capacity: 2, evict: 'leastRecentlyUsed' }),
      ),
    ).resolves.toBeDefined();
  });

  it('refuses an async admit, because a Promise is an object', async () => {
    // It passes the object check, arrives with an undefined ttl, and is
    // read as an immediate unexpiring admission whatever it resolves to.
    const log = [req('a', 1, miss('A'))];
    const asyncAdmit = stub({ admit: (async () => null) as unknown as () => null });
    expect(() => naiveReplay({ log, candidate: asyncAdmit })).toThrow(/thenable from admit/);
  });

  it('refuses an admit callback that forgets to return', async () => {
    const log = [req('a', 1, miss('A'))];
    const policy = similarityPolicy({
      name: 'sloppy',
      threshold: 1,
      admit: (() => undefined) as unknown as () => boolean,
    });
    await expect(verifyLive(log, policy)).rejects.toThrow(/has to return true or false/);
  });

  it('keeps the cosine finite for vectors that overflow when squared', async () => {
    // Every component is finite and the two vectors are identical, so the
    // answer is 1. Squaring first gives Infinity / Infinity — NaN, which
    // clears no threshold, from an input that passed every check.
    const huge = [Number.MAX_VALUE, Number.MAX_VALUE];
    expect(cosineSimilarity(huge, huge)).toBeCloseTo(1, 12);
    expect(cosineSimilarity(huge, [Number.MAX_VALUE, -Number.MAX_VALUE])).toBeCloseTo(0, 12);
    // And the tiny end, where squaring underflows to zero instead.
    const tiny = [Number.MIN_VALUE, Number.MIN_VALUE];
    expect(cosineSimilarity(tiny, tiny)).toBeCloseTo(1, 12);
  });

  it('refuses an infinite similarity score', async () => {
    // Above every threshold, so an overflowing scorer serves that entry
    // ahead of every genuine match and reports the number as a finding.
    const log = [req('a', 1, miss('A')), req('b', 2, miss('B'))];
    const policy = similarityPolicy({
      name: 'overflow',
      threshold: 1,
      similarity: () => Infinity,
    });
    await expect(verifyLive(log, policy)).rejects.toThrow(/infinite one is above every threshold/);
    const negative = similarityPolicy({
      name: 'underflow',
      threshold: 1,
      similarity: () => -Infinity,
    });
    await expect(verifyLive(log, negative)).rejects.toThrow(/below every threshold/);
  });

  it('rejects a time-to-live of zero', async () => {
    // A ttl of zero expires the entry at the tick it was admitted, so it
    // never serves anything and the policy looks like it never hits.
    const instant = stub({ admit: () => ({ ttl: 0 }) });
    expect(() => naiveReplay({ log: [req('a', 1, miss('A'))], candidate: instant })).toThrow(
      /whole number of log ticks/,
    );
  });

  it('rejects a fractional time-to-live', async () => {
    const fractional = stub({ admit: () => ({ ttl: 2.5 }) });
    expect(() => naiveReplay({ log: [req('a', 1, miss('A'))], candidate: fractional })).toThrow(
      ReplayError,
    );
  });

  it('rejects an admit that returns something other than a decision or null', async () => {
    const wrong = stub({ admit: () => true as unknown as null });
    expect(() => naiveReplay({ log: [req('a', 1, miss('A'))], candidate: wrong })).toThrow(
      /admission decision object or null/,
    );
  });

  it('accepts null from admit as a live call that was not cached', async () => {
    const declining = stub({ admit: () => null });
    const report = naiveReplay({ log: [req('a', 1, miss('A'))], candidate: declining });
    expect(report.admissions).toBe(0);
    expect(report.finalCacheSize).toBe(0);
  });

  it('rejects a nameless policy, because two reports would be indistinguishable', async () => {
    expect(() => guardPolicy(stub({ name: '' }))).toThrow(/non-empty name/);
  });

  it('rejects a policy missing either half of the decision', async () => {
    expect(() => guardPolicy({ name: 'half', lookup: () => null } as unknown as Policy)).toThrow(
      /both a lookup and an admit/,
    );
  });

  it('rejects a capacity below one', async () => {
    expect(() => guardPolicy(stub({ capacity: 0 }))).toThrow(/at least one/);
  });

  it('rejects an eviction order it does not implement', async () => {
    expect(() => guardPolicy(stub({ evict: 'random' as unknown as 'insertion' }))).toThrow(
      /"insertion" or "leastRecentlyUsed"/,
    );
  });

  it('does not let a policy mutate the cache it was handed', async () => {
    // `readonly` is a compile-time word. A splice inside lookup would
    // delete an entry the replay still believes it holds.
    const hostile = stub({
      lookup(_request, entries) {
        (entries as CacheEntry[]).pop();
        return null;
      },
    });
    const log = [req('a', 1, miss('A')), req('b', 2, miss('B'))];
    expect(() => naiveReplay({ log, candidate: hostile })).toThrow(TypeError);
  });
});

// ---------------------------------------------------------------------------
// Similarity that cannot be computed is an error, not a zero
// ---------------------------------------------------------------------------

describe('a similarity that cannot be computed is refused rather than scored', () => {
  it('gives one for identical vectors and zero for orthogonal ones', async () => {
    expect(cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1, 12);
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 12);
  });

  it('is unaffected by magnitude', async () => {
    expect(cosineSimilarity([3, 4], [30, 40])).toBeCloseTo(1, 12);
  });

  it('refuses two embeddings of different width', async () => {
    expect(() => cosineSimilarity([1, 0], [1, 0, 0])).toThrow(/2-dimension embedding with a 3/);
  });

  it('refuses a zero vector rather than calling it dissimilar to everything', async () => {
    // An embedder that returned all zeros failed. Scoring it as zero hides
    // the failure inside a hit rate.
    expect(() => cosineSimilarity([0, 0], [1, 1])).toThrow(/zero vector has no direction/);
  });

  it('refuses an infinity in an embedding', async () => {
    expect(() => cosineSimilarity([1, Infinity], [1, 1])).toThrow(/clears no threshold/);
  });

  it('refuses a hole in a sparse embedding', async () => {
    const sparse: number[] = [1];
    sparse[2] = 1;
    expect(() => cosineSimilarity(sparse, [1, 1, 1])).toThrow(ReplayError);
  });

  it('turns a NaN from an injected similarity into an error, not a miss', async () => {
    // NaN is below every threshold, so the request would be recorded as a
    // miss and the policy blamed for a broken comparison.
    const broken = similarityPolicy({
      name: 'broken',
      threshold: 0.5,
      similarity: () => Number.NaN,
    });
    const log = [req('a', 1, miss('A')), req('b', 2, miss('B'))];
    expect(() => naiveReplay({ log, candidate: broken })).toThrow(/A NaN score is below every threshold/);
  });

  it('refuses a threshold that is not a finite number', async () => {
    expect(() => similarityPolicy({ threshold: Number.NaN })).toThrow(/never hit/);
  });
});

// ---------------------------------------------------------------------------
// The default policy's decisions
// ---------------------------------------------------------------------------

describe('the similarity policy decides the same way every run', () => {
  it('falls back to key equality when either side has no embedding', async () => {
    const log = [req('a', 1, miss('A'), 'shared'), req('b', 2, hit('a'), 'shared')];
    const report = await verifyLive(log, similarityPolicy({ name: 'exact', threshold: 1 }));
    expect(report.hits).toBe(1);
  });

  it('does not treat two different keys as the same question', async () => {
    const log = [req('a', 1, miss('A'), 'one'), req('b', 2, miss('B'), 'two')];
    await expect(verifyLive(log, similarityPolicy({ name: 'exact', threshold: 1 }))).resolves.toBeDefined();
  });

  it('serves the closest entry, not the first one over the threshold', async () => {
    const log = [
      req('a', 1, miss('A'), 'a', [1, 0]),
      req('b', 2, miss('B'), 'b', [0.9, 0.436]),
      req('c', 3, hit('b'), 'c', [0.87, 0.493]),
    ];
    // c sits nearer b than a, and a was admitted first — a policy that
    // returned the first match would serve a and the check would fail.
    await expect(verifyLive(log, similarityPolicy({ name: 'cosine', threshold: 0.9 }))).resolves.toBeDefined();
  });

  it('breaks a tie towards the newer entry, deterministically', async () => {
    // A real tie needs two DISTINCT entries that both score 1. Exact
    // matching cannot produce one: an identical key would have hit rather
    // than admitted, so there would only ever be a single entry to tie
    // against. The similarity function is injected for exactly this.
    const log = [
      req('a', 1, miss('A'), 'x'),
      req('b', 2, miss('B'), 'y'),
      req('c', 3, hit('b'), 'query'),
    ];
    const bothMatch = similarityPolicy({
      name: 'tie',
      threshold: 1,
      similarity: (request, entry) => (request.key === 'query' ? 1 : request.key === entry.key ? 1 : 0),
    });
    // Without a stated tie-break the answer depends on array order, which
    // eviction reorders — so the same log would verify one day and not the
    // next. The later admission wins, which is `b`.
    await expect(verifyLive(log, bothMatch)).resolves.toBeDefined();
  });

  it('respects an admission filter that declines some live responses', async () => {
    const log = [
      req('a', 1, miss('ERROR: upstream', false), 'same'),
      req('b', 2, miss('B'), 'same'),
    ];
    const filtered = similarityPolicy({
      name: 'no-errors',
      threshold: 1,
      admit: (_request, response) => !response.startsWith('ERROR'),
    });
    const report = await verifyLive(log, filtered);
    expect(report.admissions).toBe(1);
    expect(report.hits).toBe(0);
  });

  it('refuses a ttl that is not a whole number of ticks', async () => {
    expect(() => similarityPolicy({ threshold: 1, ttl: 0 })).toThrow(/at least one tick/);
  });
});

// ---------------------------------------------------------------------------
// Expiry and capacity are part of the counterfactual
// ---------------------------------------------------------------------------

describe('expiry and capacity are simulated, not assumed away', () => {
  const ttlLog = (): LoggedRequest[] => [
    req('b1', 1, miss('B1'), 'k'),
    req('b2', 4, hit('b1'), 'k'),
    req('b3', 5, miss('B3'), 'k'),
  ];

  it('keeps an entry visible on the last tick before it expires', async () => {
    // Admitted at 1 with a ttl of 4: visible at 4, gone at 5. Getting the
    // boundary wrong by one shifts every later decision in a long log.
    await expect(verifyLive(ttlLog(), similarityPolicy({ name: 'ttl4', threshold: 1, ttl: 4 }))).resolves.toBeDefined();
  });

  it('catches a ttl that is one tick too long', async () => {
    const error = await catchReplayError(async () =>
      await verifyLive(ttlLog(), similarityPolicy({ name: 'ttl5', threshold: 1, ttl: 5 })),
    );
    expect(error.code).toBe('policyMismatch');
    expect(error.requestId).toBe('b3');
  });

  it('refuses to score a candidate whose shorter ttl turns a logged hit into a miss', async () => {
    // The shorter ttl means the entry is gone when b2 arrives, so a live
    // call would have happened and the log holds no body for it.
    const error = await catchReplayError(async () =>
      await replay({
        log: ttlLog(),
        live: similarityPolicy({ name: 'ttl4', threshold: 1, ttl: 4 }),
        candidate: similarityPolicy({ name: 'ttl2', threshold: 1, ttl: 2 }),
      }),
    );
    expect(error.code).toBe('undeterminable');
    expect(error.requestId).toBe('b2');
  });

  it('scores a longer ttl, which only ever turns misses into hits', async () => {
    const result = await replay({
      log: ttlLog(),
      live: similarityPolicy({ name: 'ttl4', threshold: 1, ttl: 4 }),
      candidate: similarityPolicy({ name: 'ttl99', threshold: 1, ttl: 99 }),
    });
    expect(result.live.hitRate).toBeCloseTo(1 / 3, 12);
    expect(result.candidate.hitRate).toBeCloseTo(2 / 3, 12);
  });

  it('evicts the oldest admission when capacity is reached', async () => {
    const log = [
      req('c1', 1, miss('C1'), 'one'),
      req('c2', 2, miss('C2'), 'two'),
      req('c3', 3, miss('C3'), 'three'),
      req('c4', 4, miss('C4'), 'one'),
    ];
    const report = await verifyLive(
      log,
      similarityPolicy({ name: 'cap2', threshold: 1, capacity: 2, evict: 'insertion' }),
    );
    // c4 repeats c1's key and still misses, because c1's entry left when
    // c3 arrived. A replay that ignored capacity would call it a hit.
    expect(report.hits).toBe(0);
    expect(report.finalCacheSize).toBe(2);
  });

  it('lets a hit refresh recency, so a different entry is the one evicted', async () => {
    const log = [
      req('d1', 1, miss('D1'), 'one'),
      req('d2', 2, miss('D2'), 'two'),
      req('d3', 3, hit('d1'), 'one'),
      req('d4', 4, miss('D4'), 'three'),
      req('d5', 5, miss('D5'), 'two'),
    ];
    // Capacity 2. The hit at d3 refreshes 'one' to be NEWER than 'two',
    // so d4 evicts 'two' and d5 misses on it. Put the hit before 'two' is
    // admitted and the refreshed entry is still the older of the pair —
    // LRU takes it instead, and the test proves the opposite of its name.
    const report = await verifyLive(
      log,
      similarityPolicy({
        name: 'lru2',
        threshold: 1,
        capacity: 2,
        evict: 'leastRecentlyUsed',
      }),
    );
    expect(report.hits).toBe(1);
    expect(report.decisions.map((decision) => decision.cacheSize)).toEqual([0, 1, 2, 2, 2]);
  });

  it('reports the mismatch when the eviction order is the wrong one', async () => {
    const log = [
      req('d1', 1, miss('D1'), 'one'),
      req('d2', 2, miss('D2'), 'two'),
      req('d3', 3, hit('d1'), 'one'),
      req('d4', 4, miss('D4'), 'three'),
      req('d5', 5, hit('d1'), 'one'),
    ];
    // Under recency the hit at d3 makes 'one' the newer of the pair, so
    // d4 takes 'two' and 'one' answers d5. Under insertion order 'one' is
    // still the oldest ADMISSION and goes first, and d5 cannot be a hit —
    // which is the whole difference the log is here to expose.
    await expect(
      verifyLive(
        log,
        similarityPolicy({ name: 'lru2', threshold: 1, capacity: 2, evict: 'leastRecentlyUsed' }),
      ),
    ).resolves.toBeDefined();
    const error = await catchReplayError(async () =>
      await verifyLive(
        log,
        similarityPolicy({ name: 'fifo2', threshold: 1, capacity: 2, evict: 'insertion' }),
      ),
    );
    expect(error.code).toBe('policyMismatch');
    expect(error.requestId).toBe('d5');
  });
});

async function catchReplayError(run: () => unknown): Promise<ReplayError> {
  try {
    await run();
  } catch (error) {
    if (error instanceof ReplayError) return error;
    throw error;
  }
  throw new Error('Expected a ReplayError and nothing was thrown');
}
