export function formatHours(h: number): string {
  if (h < 1) return `${Math.round(h * 60)} min`;
  if (h < 10) return `${h.toFixed(1)} h`;
  return `${Math.round(h)} h`;
}

export function formatParams(params: number | null): string {
  if (params === null) return "n/a";
  if (params >= 1_000_000) return `${(params / 1_000_000).toFixed(2)} M`;
  if (params >= 1_000) return `${(params / 1_000).toFixed(1)} k`;
  return String(params);
}

export function formatNumber(value: number | null, digits = 2): string {
  return value === null ? "n/a" : value.toFixed(digits);
}

export function formatPercent(value: number | null): string {
  return value === null ? "n/a" : `${(value * 100).toFixed(1)}%`;
}
