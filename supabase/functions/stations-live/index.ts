// fresh SLF measurements for the app
//
// measurement-api.slf.ch sends no CORS headers, so the browser cannot ask it;
// this asks for it. Public data (CC BY 4.0, WSL/SLF), one fixed upstream,
// kept for five minutes.
//
//   GET            manual study plots (last measurement) and the automatic
//                  stations of the last 24 h, one value per hour
//   GET ?code=XYZ  one automatic station, 7 days, one value per hour
//
// An hourly row is [hours since t0, hs, ta, tss, vw, vwmax, dw].
//
// DEPLOY: supabase functions deploy stations-live   (verify_jwt on: the app
// sends its public key)
const API = 'https://measurement-api.slf.ch/public/api';
const TTL = 5 * 60_000;
const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, apikey, content-type, x-client-info',
  'Access-Control-Allow-Methods': 'GET, OPTIONS',
};

type Row = Record<string, unknown>;
const cache = new Map<string, { at: number; body: string }>();

const num = (v: unknown, d = 0) =>
  typeof v === 'number' && isFinite(v) ? Math.round(v * 10 ** d) / 10 ** d : null;

async function get(path: string): Promise<Row[]> {
  const r = await fetch(API + path, { signal: AbortSignal.timeout(20_000) });
  if (!r.ok) throw new Error(path + ' ' + r.status);
  const j = await r.json();
  if (!Array.isArray(j)) throw new Error(path + ' no list');
  return j;
}

// 30-minute rows -> {code: rows per hour}; the last half hour of an hour wins
function hourly(rows: Row[]) {
  const by = new Map<string, Map<number, Row>>();
  let t0 = Infinity;
  for (const r of rows) {
    const code = String(r.station_code || ''), ms = Date.parse(String(r.measure_date || ''));
    if (!code || !isFinite(ms)) continue;
    const h = Math.floor(ms / 3.6e6);
    if (h < t0) t0 = h;
    let m = by.get(code);
    if (!m) by.set(code, m = new Map());
    const old = m.get(h);
    if (!old || String(r.measure_date) > String(old.measure_date)) m.set(h, r);
  }
  const v: Record<string, (number | null)[][]> = {};
  for (const [code, m] of by) {
    v[code] = [...m.keys()].sort((a, b) => a - b).map((h) => {
      const r = m.get(h)!;
      return [h - t0, num(r.HS), num(r.TA_30MIN_MEAN, 1), num(r.TSS_30MIN_MEAN, 1),
        num(r.VW_30MIN_MEAN, 1), num(r.VW_30MIN_MAX, 1), num(r.DW_30MIN_MEAN)];
    });
  }
  return { t0: isFinite(t0) ? new Date(t0 * 3.6e6).toISOString().slice(0, 13) : null, v };
}

async function all() {
  const [man, imis, stations] = await Promise.all([
    get('/study-plot/measurements'), get('/imis/measurements'), get('/imis/stations'),
  ]);
  const slf: Record<string, [string, number | null, number | null]> = {};
  for (const r of man) {
    const c = String(r.station_code || ''), d = String(r.measure_date || '');
    if (c && d && (!slf[c] || d > slf[c][0])) slf[c] = [d, num(r.HN_1D), num(r.HS)];
  }
  const st: Record<string, [string, number, number, number]> = {};
  for (const s of stations) {
    const lat = num(s.lat, 4), lon = num(s.lon, 4), z = num(s.elevation);
    if (s.code && lat != null && lon != null && z != null) st[String(s.code)] = [String(s.label || s.code), lat, lon, z];
  }
  return { at: new Date().toISOString(), slf, st, imis: hourly(imis) };
}

async function one(code: string) {
  const rows = await get(`/imis/station/${code}/measurements?period_in_days=7`);
  const h = hourly(rows);
  return { at: new Date().toISOString(), code, t0: h.t0, v: h.v[code] || [] };
}

const reply = (body: string, status: number, maxAge = 0) =>
  new Response(body, {
    status,
    headers: { ...CORS, 'Content-Type': 'application/json', 'Cache-Control': maxAge ? `public, max-age=${maxAge}` : 'no-store' },
  });

Deno.serve(async (req) => {
  if (req.method === 'OPTIONS') return new Response(null, { headers: { ...CORS, 'Access-Control-Max-Age': '86400' } });
  if (req.method !== 'GET') return reply('{"error":"method"}', 405);
  const code = new URL(req.url).searchParams.get('code') || '';
  if (code && !/^[A-Z0-9]{3,6}$/.test(code)) return reply('{"error":"code"}', 400);
  const key = code || '*';
  const hit = cache.get(key);
  if (hit && Date.now() - hit.at < TTL) return reply(hit.body, 200, 300);
  try {
    const body = JSON.stringify(code ? await one(code) : await all());
    cache.set(key, { at: Date.now(), body });
    if (cache.size > 60) cache.delete(cache.keys().next().value!);
    return reply(body, 200, 300);
  } catch (e) {
    console.warn('stations-live', String(e));
    // better the last answer than none
    if (hit) return reply(hit.body, 200, 60);
    return reply('{"error":"upstream"}', 502);
  }
});
