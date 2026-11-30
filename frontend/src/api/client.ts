import { MOCK_EXAMPLES, MOCK_MODEL_INFO, mockPredict } from "./mock";
import type {
  ExamplePreset,
  ExamplesResponse,
  HealthResponse,
  ModelInfo,
  PredictRequest,
  PredictResponse,
} from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export const isMockMode: boolean = import.meta.env.VITE_MOCK === "1";

const MOCK_DELAY_MS = 300;

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function readDetail(response: Response): Promise<unknown> {
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && "detail" in body) {
      return (body as { detail: unknown }).detail;
    }
    return null;
  } catch {
    return null;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, null, "Cannot reach the server. Is the backend running?");
  }
  if (!response.ok) {
    throw new ApiError(response.status, await readDetail(response), `Request failed with status ${response.status}`);
  }
  return (await response.json()) as T;
}

export async function getExamples(): Promise<ExamplePreset[]> {
  if (isMockMode) return MOCK_EXAMPLES;
  const body = await request<ExamplesResponse>("/api/examples");
  return body.examples;
}

export async function predict(req: PredictRequest): Promise<PredictResponse> {
  if (isMockMode) {
    await delay(MOCK_DELAY_MS);
    return mockPredict(req);
  }
  return request<PredictResponse>("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export async function getHealth(): Promise<HealthResponse> {
  if (isMockMode) return { status: "ok", model_loaded: true, model_version: "mock" };
  return request<HealthResponse>("/api/health");
}

export async function getModelInfo(): Promise<ModelInfo> {
  if (isMockMode) {
    await delay(MOCK_DELAY_MS);
    return MOCK_MODEL_INFO;
  }
  return request<ModelInfo>("/api/model-info");
}
