export const AXIS_MIN = 0.25;
export const AXIS_MAX = 80;

export function logPosition(hours: number): number {
  if (hours <= 0) return 0;
  const fraction = (Math.log(hours) - Math.log(AXIS_MIN)) / (Math.log(AXIS_MAX) - Math.log(AXIS_MIN));
  return Math.min(100, Math.max(0, fraction * 100));
}
