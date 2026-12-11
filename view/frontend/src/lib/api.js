// API client — relative URLs so the SPA works under any mount path (VD7).
// Token: ?token= on first load (VD8), then sessionStorage + Bearer header.

const urlToken = new URLSearchParams(location.search).get('token')
if (urlToken) sessionStorage.setItem('epistia-view-token', urlToken)
const token = sessionStorage.getItem('epistia-view-token')

export async function api(path, params = {}) {
  const qs = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, v)
  }
  const url = 'api/' + path + (qs.toString() ? '?' + qs.toString() : '')
  const headers = token ? { Authorization: 'Bearer ' + token } : {}
  const r = await fetch(url, { headers })
  if (!r.ok) {
    const body = await r.json().catch(() => ({}))
    throw new Error(body.error || `${r.status} ${r.statusText}`)
  }
  return r.json()
}

export async function apiPost(path, body = {}) {
  const headers = { 'Content-Type': 'application/json', ...(token ? { Authorization: 'Bearer ' + token } : {}) }
  const r = await fetch('api/' + path, { method: 'POST', headers, body: JSON.stringify(body) })
  if (!r.ok) {
    const b = await r.json().catch(() => ({}))
    throw new Error(b.error || `${r.status} ${r.statusText}`)
  }
  return r.json()
}

export async function apiDelete(path, params = {}) {
  const qs = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, v)
  }
  const url = 'api/' + path + (qs.toString() ? '?' + qs.toString() : '')
  const headers = token ? { Authorization: 'Bearer ' + token } : {}
  const r = await fetch(url, { method: 'DELETE', headers })
  if (!r.ok) {
    const b = await r.json().catch(() => ({}))
    throw new Error(b.error || `${r.status} ${r.statusText}`)
  }
  return r.json()
}

export async function apiUpload(path, formData) {
  const headers = token ? { Authorization: 'Bearer ' + token } : {}
  const r = await fetch('api/' + path, { method: 'POST', headers, body: formData })
  if (!r.ok) {
    const b = await r.json().catch(() => ({}))
    throw new Error(b.error || `${r.status} ${r.statusText}`)
  }
  return r.json()
}
