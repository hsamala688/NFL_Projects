import type { AnalystResponse } from './types'

const API_BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

// No credentials. The backend dropped its X-API-Key check in Phase 6 (who may
// call it is Cloud Run IAM's decision), and its CORS policy now refuses the
// header, so sending it fails the browser's preflight.
export async function fetchDemoQuestions(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/demo/questions`)
  if (!res.ok) return []
  return res.json() as Promise<string[]>
}

export async function askDemo(question: string): Promise<AnalystResponse> {
  const res = await fetch(`${API_BASE}/demo/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!res.ok) {
    const data = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(data.detail ?? `HTTP ${res.status}`)
  }
  return res.json() as Promise<AnalystResponse>
}

export async function askLive(question: string): Promise<AnalystResponse> {
  const res = await fetch(`${API_BASE}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (res.status === 429) throw new Error('RATE_LIMITED')
  if (res.status === 503) throw new Error('SERVICE_UNAVAILABLE')
  if (!res.ok) {
    const data = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(data.detail ?? `HTTP ${res.status}`)
  }
  return res.json() as Promise<AnalystResponse>
}
