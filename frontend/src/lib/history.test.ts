import { describe, expect, it } from "vitest";
import type { PredictRequest, PredictResponse } from "../api/types";
import {
  HISTORY_KEY,
  HISTORY_LIMIT,
  addEntry,
  createEntry,
  loadHistory,
  saveHistory,
  toggleSelection,
} from "./history";
import type { HistoryEntry, KeyValueStorage } from "./history";

const request: PredictRequest = { title: "Fix login", description: "", issue_type: "Bug", priority: "High" };
const response: PredictResponse = {
  predicted_hours: 3,
  range_low: 1,
  range_high: 6,
  interval_level: 0.8,
  effort_tier: "S",
  oov_ratio: 0,
  confidence_warning: null,
  extracted_signals: { has_code_block: false, has_stack_trace: false, desc_word_count: 0, num_links: 0 },
  model_version: "test",
  inference_ms: 1,
};

function memoryStorage(initial?: string): KeyValueStorage {
  const data = new Map<string, string>();
  if (initial !== undefined) data.set(HISTORY_KEY, initial);
  return {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => void data.set(key, value),
    removeItem: (key) => void data.delete(key),
  };
}

const throwingStorage: KeyValueStorage = {
  getItem: () => {
    throw new Error("blocked");
  },
  setItem: () => {
    throw new Error("quota");
  },
  removeItem: () => {
    throw new Error("blocked");
  },
};

function entry(id: string): HistoryEntry {
  return { id, createdAt: "2026-01-01T00:00:00.000Z", request, response };
}

describe("loadHistory", () => {
  it("returns empty for null storage", () => {
    expect(loadHistory(null)).toEqual([]);
  });

  it("returns empty for invalid JSON", () => {
    expect(loadHistory(memoryStorage("{nope"))).toEqual([]);
  });

  it("returns empty when getItem throws", () => {
    expect(loadHistory(throwingStorage)).toEqual([]);
  });

  it("returns empty for a non-array value", () => {
    expect(loadHistory(memoryStorage('{"a":1}'))).toEqual([]);
  });

  it("keeps only well-formed items", () => {
    const raw = JSON.stringify([entry("ok"), { id: 1 }, { id: "x", createdAt: "t", request: {}, response }]);
    expect(loadHistory(memoryStorage(raw)).map((item) => item.id)).toEqual(["ok"]);
  });
});

describe("saveHistory", () => {
  it("does not throw when setItem throws", () => {
    expect(() => saveHistory(throwingStorage, [entry("a")])).not.toThrow();
  });

  it("round trips", () => {
    const storage = memoryStorage();
    const entries = [entry("a"), entry("b")];
    saveHistory(storage, entries);
    expect(loadHistory(storage)).toEqual(entries);
  });
});

describe("addEntry", () => {
  it("puts newest first and caps the length", () => {
    let entries: HistoryEntry[] = [];
    for (let index = 0; index < 25; index += 1) entries = addEntry(entries, entry(`e${index}`));
    expect(entries).toHaveLength(HISTORY_LIMIT);
    expect(entries[0].id).toBe("e24");
  });
});

describe("createEntry", () => {
  it("stores request, response and ISO time", () => {
    const created = createEntry(request, response, new Date("2026-01-02T03:04:05.000Z"));
    expect(created.createdAt).toBe("2026-01-02T03:04:05.000Z");
    expect(created.request).toBe(request);
    expect(created.id.length).toBeGreaterThan(0);
  });
});

describe("toggleSelection", () => {
  it("adds, keeps last two and removes", () => {
    expect(toggleSelection([], "a")).toEqual(["a"]);
    expect(toggleSelection(["a"], "b")).toEqual(["a", "b"]);
    expect(toggleSelection(["a", "b"], "c")).toEqual(["b", "c"]);
    expect(toggleSelection(["a", "b"], "a")).toEqual(["b"]);
  });
});
