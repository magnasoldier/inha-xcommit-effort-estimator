import type { PredictRequest, PredictResponse } from "../api/types";

export interface HistoryEntry {
  id: string;
  createdAt: string;
  request: PredictRequest;
  response: PredictResponse;
}

export const HISTORY_KEY = "xcommit.history.v1";
export const HISTORY_LIMIT = 20;

export interface KeyValueStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export function browserStorage(): KeyValueStorage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isHistoryEntry(value: unknown): value is HistoryEntry {
  if (!isRecord(value)) return false;
  if (typeof value.id !== "string" || typeof value.createdAt !== "string") return false;
  if (!isRecord(value.request) || typeof value.request.title !== "string") return false;
  return isRecord(value.response) && typeof value.response.predicted_hours === "number";
}

export function loadHistory(storage: KeyValueStorage | null): HistoryEntry[] {
  if (storage === null) return [];
  try {
    const raw = storage.getItem(HISTORY_KEY);
    if (raw === null) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return (parsed as unknown[]).filter(isHistoryEntry);
  } catch {
    return [];
  }
}

export function saveHistory(storage: KeyValueStorage | null, entries: HistoryEntry[]): void {
  if (storage === null) return;
  try {
    storage.setItem(HISTORY_KEY, JSON.stringify(entries));
  } catch {
    return;
  }
}

export function addEntry(entries: HistoryEntry[], entry: HistoryEntry): HistoryEntry[] {
  return [entry, ...entries].slice(0, HISTORY_LIMIT);
}

function newId(now: Date): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${now.getTime()}-${Math.random().toString(36).slice(2)}`;
}

export function createEntry(request: PredictRequest, response: PredictResponse, now: Date = new Date()): HistoryEntry {
  return { id: newId(now), createdAt: now.toISOString(), request, response };
}

export function toggleSelection(selected: string[], id: string): string[] {
  if (selected.includes(id)) return selected.filter((item) => item !== id);
  return [...selected, id].slice(-2);
}
