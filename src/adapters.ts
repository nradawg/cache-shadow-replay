/**
 * Adapters from what an agent setup already holds to the log this library replays.
 *
 * A real setup has JSONL of provider request bodies and response bodies, not
 * hand-built `LoggedRequest` objects. `fromProviderRecords` turns the former
 * into the latter: the cache key is a canonical serialisation of the request
 * body, and the response body is the text pulled out of an Anthropic Messages,
 * OpenAI Chat Completions or OpenAI Responses payload.
 *
 * ASSUMPTIONS, stated rather than hidden. The response shapes read here were
 * written from memory of the public APIs, not checked against current
 * documentation; anything unrecognised is refused, never guessed, and
 * `responseText` lets the caller supply their own extractor. Nothing here
 * knows or assumes provider-side prompt-cache rules or prices: whether a
 * request was a hit of YOUR cache is taken from `servedBy` on the record.
 */

import { ReplayError, validateLog, type LoggedRequest } from './log.js';

export interface ProviderRecord {
  /** Defaults to `r<index>`. */
  readonly id?: string;
  /** Logical clock. Defaults to the record's position. */
  readonly at?: number;
  /** The provider request body, or any JSON value identifying the request. */
  readonly request: unknown;
  /** The provider response body (or a plain string). Required on a miss. */
  readonly response?: unknown;
  /** Present when your cache served this request: the id of the record whose response was served. */
  readonly servedBy?: string;
  /** On a miss, whether the response was cached. Defaults to true. */
  readonly admitted?: boolean;
  readonly embedding?: readonly number[];
}

export interface ProviderAdapterOptions {
  /** Top-level request fields left out of the key (for example `stream` or `metadata`). Default: none. */
  readonly ignoreRequestFields?: readonly string[];
  /** Replaces the built-in key derivation. */
  readonly key?: (request: unknown) => string;
  /** Replaces the built-in response text extraction. */
  readonly responseText?: (response: unknown) => string;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/** JSON with object keys sorted, so two bodies that differ only in key order share a key. */
export function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  if (isObject(value)) {
    const keys = Object.keys(value).filter((k) => value[k] !== undefined).sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(value[k])}`).join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}

/** The cache key for a provider request body: its canonical JSON, minus ignored top-level fields. */
export function requestKey(request: unknown, ignoreRequestFields: readonly string[] = []): string {
  if (typeof request === 'string') return request;
  if (!isObject(request) || ignoreRequestFields.length === 0) return canonicalJson(request);
  const kept: Record<string, unknown> = {};
  for (const [field, value] of Object.entries(request)) {
    if (!ignoreRequestFields.includes(field)) kept[field] = value;
  }
  return canonicalJson(kept);
}

function textOfParts(parts: unknown, types: readonly string[]): string | undefined {
  if (!Array.isArray(parts)) return undefined;
  const texts: string[] = [];
  for (const part of parts) {
    if (isObject(part) && typeof part.type === 'string' && types.includes(part.type) && typeof part.text === 'string') {
      texts.push(part.text);
    }
  }
  return texts.length === 0 ? undefined : texts.join('');
}

/**
 * The text of a provider response body, or undefined when no text is found.
 *
 * Reads, in order: a plain string; OpenAI Chat `choices[0].message.content`;
 * OpenAI Responses `output_text` or `output[].content[]` text parts;
 * Anthropic Messages `content[]` text blocks.
 */
export function extractResponseText(response: unknown): string | undefined {
  if (typeof response === 'string') return response;
  if (!isObject(response)) return undefined;
  if (Array.isArray(response.choices)) {
    const first: unknown = response.choices[0];
    const message = isObject(first) ? first.message : undefined;
    const content = isObject(message) ? message.content : undefined;
    return typeof content === 'string' ? content : textOfParts(content, ['text', 'output_text']);
  }
  if (typeof response.output_text === 'string') return response.output_text;
  if (Array.isArray(response.output)) {
    const texts: string[] = [];
    for (const item of response.output) {
      const text = isObject(item) ? textOfParts(item.content, ['output_text', 'text']) : undefined;
      if (text !== undefined) texts.push(text);
    }
    return texts.length === 0 ? undefined : texts.join('');
  }
  return textOfParts(response.content, ['text']);
}

/**
 * Build a replayable log from provider request/response records.
 *
 * A record with `servedBy` is a hit of your cache; any other record is a miss
 * and needs a response the text can be read from. The result is validated
 * with `validateLog` before it is returned.
 */
export function fromProviderRecords(
  records: readonly ProviderRecord[],
  options: ProviderAdapterOptions = {},
): LoggedRequest[] {
  if (!Array.isArray(records)) {
    throw new ReplayError(`fromProviderRecords needs an array of records, and got ${typeof records}.`, 'badLog');
  }
  const log = records.map((record: ProviderRecord, index): LoggedRequest => {
    if (!isObject(record as unknown)) {
      throw new ReplayError(`Record ${index} is ${String(record)}, not an object.`, 'badLog');
    }
    const id = record.id ?? `r${index}`;
    if (record.request === undefined || record.request === null) {
      throw new ReplayError(`Record ${id} has no request, so there is nothing to key the cache on.`, 'badLog', String(id));
    }
    const key = options.key ? options.key(record.request) : requestKey(record.request, options.ignoreRequestFields);
    const base = {
      id,
      key,
      at: record.at ?? index,
      ...(record.embedding === undefined ? {} : { embedding: record.embedding }),
    };
    if (record.servedBy !== undefined) {
      return { ...base, observed: { outcome: 'hit', servedBy: record.servedBy } };
    }
    const response = options.responseText ? options.responseText(record.response) : extractResponseText(record.response);
    if (typeof response !== 'string') {
      throw new ReplayError(
        `Record ${id} is a miss (no servedBy) and no response text could be read from it. Recognised ` +
          'shapes are a plain string, Anthropic Messages, OpenAI Chat Completions and OpenAI Responses ' +
          'bodies with text output; for anything else (tool calls only, another provider) pass ' +
          'options.responseText.',
        'badLog',
        String(id),
      );
    }
    return { ...base, observed: { outcome: 'miss', response, admitted: record.admitted ?? true } };
  });
  validateLog(log);
  return log;
}

/** Parse JSONL into values, skipping blank lines and naming the line that fails. */
export function parseJsonl(text: string): unknown[] {
  if (typeof text !== 'string') {
    throw new ReplayError(`parseJsonl needs the file contents as a string, and got ${typeof text}.`, 'badLog');
  }
  const values: unknown[] = [];
  for (const [index, line] of text.split(/\r?\n/).entries()) {
    if (line.trim().length === 0) continue;
    try {
      values.push(JSON.parse(line));
    } catch (error) {
      throw new ReplayError(`Line ${index + 1} of the JSONL is not valid JSON: ${(error as Error).message}`, 'badLog');
    }
  }
  return values;
}
