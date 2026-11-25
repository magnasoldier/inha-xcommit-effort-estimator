export interface FieldErrors {
  title?: string;
  description?: string;
  other: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function fieldErrorsFrom422(detail: unknown): FieldErrors {
  const errors: FieldErrors = { other: [] };
  if (!Array.isArray(detail)) {
    errors.other.push("The server rejected the input.");
    return errors;
  }
  for (const item of detail as unknown[]) {
    if (!isRecord(item) || !Array.isArray(item.loc) || typeof item.msg !== "string") continue;
    const tail = (item.loc as unknown[]).slice(1);
    const field = tail[0];
    if (field === "title") {
      errors.title ??= item.msg;
    } else if (field === "description") {
      errors.description ??= item.msg;
    } else {
      errors.other.push(`${tail.join(".") || "request"}: ${item.msg}`);
    }
  }
  return errors;
}
