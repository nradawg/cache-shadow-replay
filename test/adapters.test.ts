import { describe, expect, it } from 'vitest';
import {
  ReplayError,
  canonicalJson,
  extractResponseText,
  fromProviderRecords,
  parseJsonl,
  replay,
  requestKey,
  similarityPolicy,
  type ProviderRecord,
} from '../src/index.js';

const anthropicReq = (text: string) => ({
  model: 'some-model',
  max_tokens: 64,
  messages: [{ role: 'user', content: text }],
});
const anthropicRes = (text: string) => ({
  type: 'message',
  role: 'assistant',
  content: [{ type: 'text', text }],
  usage: { input_tokens: 5, output_tokens: 2, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 },
});

describe('canonicalJson / requestKey', () => {
  it('is independent of object key order', () => {
    expect(canonicalJson({ b: 1, a: [{ d: 2, c: 3 }] })).toBe(canonicalJson({ a: [{ c: 3, d: 2 }], b: 1 }));
  });
  it('keeps array order and drops undefined fields', () => {
    expect(canonicalJson([2, 1])).toBe('[2,1]');
    expect(canonicalJson({ a: undefined, b: 1 })).toBe('{"b":1}');
  });
  it('ignores only the top-level fields the caller names', () => {
    const a = requestKey({ ...anthropicReq('hi'), stream: true }, ['stream']);
    expect(a).toBe(requestKey(anthropicReq('hi')));
    expect(requestKey({ ...anthropicReq('hi'), stream: true })).not.toBe(requestKey(anthropicReq('hi')));
  });
  it('passes a string request through as the key', () => {
    expect(requestKey('what is 2+2')).toBe('what is 2+2');
  });
});

describe('extractResponseText', () => {
  it('reads Anthropic Messages text blocks and skips other blocks', () => {
    expect(
      extractResponseText({
        content: [
          { type: 'thinking', thinking: 'x' },
          { type: 'text', text: 'four' },
          { type: 'tool_use', id: 't', name: 'n', input: {} },
          { type: 'text', text: '!' },
        ],
      }),
    ).toBe('four!');
  });
  it('reads OpenAI Chat Completions', () => {
    expect(extractResponseText({ choices: [{ message: { role: 'assistant', content: 'four' } }] })).toBe('four');
  });
  it('reads OpenAI Responses output items and output_text', () => {
    expect(
      extractResponseText({ output: [{ type: 'message', content: [{ type: 'output_text', text: 'four' }] }] }),
    ).toBe('four');
    expect(extractResponseText({ output_text: 'four' })).toBe('four');
  });
  it('returns undefined rather than guessing', () => {
    expect(extractResponseText({ content: [{ type: 'tool_use', id: 't', name: 'n', input: {} }] })).toBeUndefined();
    expect(extractResponseText({ choices: [{ message: { content: null } }] })).toBeUndefined();
    expect(extractResponseText(42)).toBeUndefined();
  });
});

describe('fromProviderRecords', () => {
  const records: ProviderRecord[] = [
    { request: anthropicReq('a'), response: anthropicRes('A') },
    { request: { messages: [{ role: 'user', content: 'a' }], max_tokens: 64, model: 'some-model' }, servedBy: 'r0' },
    { id: 'x', at: 7, request: anthropicReq('b'), response: 'B', admitted: false },
  ];

  it('builds a valid log with default ids, clock and admission', () => {
    const log = fromProviderRecords(records);
    expect(log.map((r) => r.id)).toEqual(['r0', 'r1', 'x']);
    expect(log.map((r) => r.at)).toEqual([0, 1, 7]);
    expect(log[0]!.key).toBe(log[1]!.key);
    expect(log[0]!.observed).toEqual({ outcome: 'miss', response: 'A', admitted: true });
    expect(log[1]!.observed).toEqual({ outcome: 'hit', servedBy: 'r0' });
    expect(log[2]!.observed).toEqual({ outcome: 'miss', response: 'B', admitted: false });
  });

  it('feeds replay end to end', async () => {
    const log = fromProviderRecords(records.slice(0, 2));
    const result = await replay({
      log,
      live: similarityPolicy({ name: 'live', threshold: 1 }),
      candidate: similarityPolicy({ name: 'candidate', threshold: 1 }),
    });
    expect(result.live.hitRate).toBe(0.5);
    expect(result.candidate.hitRate).toBe(0.5);
  });

  it('refuses a miss with no readable response, naming the record', () => {
    try {
      fromProviderRecords([{ id: 'q', request: anthropicReq('a'), response: { content: [] } }]);
      expect.unreachable();
    } catch (error) {
      expect(error).toBeInstanceOf(ReplayError);
      expect((error as ReplayError).code).toBe('badLog');
      expect((error as ReplayError).requestId).toBe('q');
    }
  });

  it('uses caller-supplied key and responseText', () => {
    const log = fromProviderRecords([{ request: { q: 'A ' }, response: { custom: 'out' } }], {
      key: (request) => (request as { q: string }).q.trim().toLowerCase(),
      responseText: (response) => (response as { custom: string }).custom,
    });
    expect(log[0]!.key).toBe('a');
    expect(log[0]!.observed).toEqual({ outcome: 'miss', response: 'out', admitted: true });
  });

  it('still runs log validation (hit with no entry behind it)', () => {
    expect(() => fromProviderRecords([{ request: 'a', servedBy: 'nope' }])).toThrow(ReplayError);
  });

  it('rejects a non-array and a record with no request', () => {
    expect(() => fromProviderRecords('x' as unknown as ProviderRecord[])).toThrow(ReplayError);
    expect(() => fromProviderRecords([{ response: 'a' } as unknown as ProviderRecord])).toThrow(/no request/);
  });
});

describe('parseJsonl', () => {
  it('parses lines, skips blanks, and round-trips into a log', () => {
    const text = [
      JSON.stringify({ request: anthropicReq('a'), response: anthropicRes('A') }),
      '',
      JSON.stringify({ request: anthropicReq('a'), servedBy: 'r0' }),
      '',
    ].join('\r\n');
    const log = fromProviderRecords(parseJsonl(text) as ProviderRecord[]);
    expect(log).toHaveLength(2);
  });
  it('names the failing line', () => {
    expect(() => parseJsonl('{"a":1}\n{oops')).toThrow(/Line 2/);
  });
});
