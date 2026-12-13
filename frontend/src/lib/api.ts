export function resolveApiUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim().replace(/\/$/, "");
  if (configured) return configured;

  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1") {
      return "http://127.0.0.1:8000";
    }
    return "";
  }
  return "http://127.0.0.1:8000";
}

export function buildWebSocketUrl(path: string, apiOverride?: string, wsOverride?: string): string {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  const explicitWs = (wsOverride ?? process.env.NEXT_PUBLIC_WS_URL)?.trim().replace(/\/$/, "");
  if (explicitWs) return `${explicitWs}${cleanPath}`;

  const baseApi = (apiOverride ?? resolveApiUrl()).trim().replace(/\/$/, "");
  if (!baseApi) return "";
  const wsBase = baseApi.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
  return `${wsBase}${cleanPath}`;
}

export const API_URL = resolveApiUrl();
export const WS_URL = buildWebSocketUrl("").replace(/\/$/, "");

export interface ApiFetchOptions extends RequestInit {
  timeoutMs?: number;
  retriesOnColdStart?: number;
}

export async function apiFetch<T>(path: string, init?: ApiFetchOptions): Promise<T> {
  const baseUrl = resolveApiUrl();
  if (!baseUrl) {
    throw new Error(
      "NEXT_PUBLIC_API_URL is not configured for this production deployment."
    );
  }

  const timeoutMs = init?.timeoutMs ?? 35000;
  const maxRetries = init?.retriesOnColdStart ?? 1;
  let lastErr: Error | null = null;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
      });
      if (!res.ok) {
        let detail = `Request failed (${res.status})`;
        try {
          const data = await res.json();
          if (data?.detail) detail = String(data.detail);
        } catch {
          // ignore parse failure
        }
        if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < maxRetries) {
          await new Promise((r) => setTimeout(r, 2000));
          continue;
        }
        throw new Error(detail);
      }
      return (await res.json()) as T;
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        lastErr = new Error(
          "Backend request timed out (Render free tier may be waking from sleep; please retry in a moment)."
        );
      } else {
        lastErr = err instanceof Error ? err : new Error("Network request failed.");
      }
      if (attempt < maxRetries) {
        await new Promise((r) => setTimeout(r, 2000));
        continue;
      }
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr ?? new Error("Request failed.");
}
