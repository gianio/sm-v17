// Node side of tools/test_va_engine_parity.py: runs the app's own
// vaHiEngine on the fixture's cells and compares with the Python classes.
const fs = require('fs');
const fx = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const src = fs.readFileSync(process.argv[3] || 'dist/app.js', 'utf8');
function grab(name) {
  const i = src.indexOf('function ' + name + '(');
  if (i < 0) throw new Error(name + ' not found in app.js');
  let d = 0;
  for (let k = src.indexOf('{', i); k < src.length; k++) {
    if (src[k] === '{') d++;
    else if (src[k] === '}') { d--; if (!d) return src.slice(i, k + 1); }
  }
  throw new Error(name + ' unbalanced');
}
const vaHiEngine = new Function(grab('vaHiEngine') + '\nreturn vaHiEngine;')();
let fails = [];
const check = (n, c, d = '') => { console.log((c ? '  [PASS] ' : '  [FAIL] ') + n + (d ? '  ' + d : '')); if (!c) fails.push(n); };

const E = vaHiEngine();
const sh = { w: fx.shade.w, h: fx.shade.h, data: Uint8Array.from(fx.shade.data) };
E.init(fx.pack, sh, null);
E.setFrame(Float32Array.from(fx.vals), Uint8Array.from(fx.ok));
const m = new Float64Array(E.nm), mm6 = new Float64Array(E.nm), mets6 = E.metsFor('ski6');
let nOk = 0, ski = 0, sim = 0, s6 = 0, wd = 0, wdOld = 0, drawn = 0, drawnW = 0, miss = [], miss6 = [], missW = [];
const mmW = new Float64Array(E.nm), metsW = E.metsFor('wind'), wCount = {};
const windBytes = {}; for (const k in fx.wind_tiles) windBytes[k] = Uint8Array.from(Buffer.from(fx.wind_tiles[k], 'base64'));
// what the fixed wind maps say at a place: {ex, ca} (vaPointWind does the same)
const ground = (lat, lon, slope, aspect) => {
  const n2 = 2 ** E.win.zmax, sn = Math.sin(lat * Math.PI / 180), gx = (lon + 180) / 360, gy = 0.5 - Math.log((1 + sn) / (1 - sn)) / (4 * Math.PI);
  const q = E.windQ(E.win.zmax, Math.floor(gx * n2), Math.floor(gy * n2)), t = q && E.windTile(q.wkey, windBytes[q.wkey]);
  return E.windAt({ sl: slope, as: aspect }, t, q && q.wz, q && q.wx, q && q.wy, gx, gy); };
const t0 = Date.now();
for (const s of fx.samples) {
  const [e, n, elev, slope, aspect, shade, pySki, pySim, pySk6, pyWind, pyWindOld, lat, lon] = s;
  const cand = E.candidates(e, n, 60000);
  if (!E.evalAt(e, n, elev, slope, aspect, shade, cand, m)) continue;
  nOk++;
  const a = E.clsSki(m), b = E.clsSimple(m);
  if (a === pySki) ski++; else if (miss.length < 5) miss.push(`ski ${a} vs py ${pySki}`);
  if (b === pySim) sim++;
  const sp = ground(lat, lon, slope, aspect), win = E.win;
  let c6 = E.clsSki6(m); const cw = E.clsWind(m, sp);
  E.win = null; if (E.clsWind(m) === pyWindOld) wdOld++; E.win = win;      // an export without the maps
  if (E.evalAt(e, n, elev, slope, aspect, shade, cand, mmW, metsW) && E.clsWind(mmW, sp) === cw) drawnW++;
  // a map tile evaluates only metsFor('ski6') per pixel
  if (E.evalAt(e, n, elev, slope, aspect, shade, cand, mm6, mets6) && E.clsSki6(mm6) === c6) drawn++;
  // Altpulver (11): the app keeps the class (powder colour, sparkle), the
  // pipeline writes its powder band (classify.old_powder_as_powder)
  if (c6 === 11) { const T = E.pk.thresholds, p = m[E.mi.powder_depth_cm];
    c6 = p < T.SK_P1 ? 3 : p < T.SK_P2 ? 4 : (T.SK_P3 == null || p < T.SK_P3) ? 5 : (T.SK_P4 == null || p < T.SK_P4) ? 8 : 9; }
  if (c6 === pySk6) s6++; else if (miss6.length < 5) miss6.push(`ski6 ${c6} vs py ${pySk6}`);
  if (cw === pyWind) wd++; else if (missW.length < 5) missW.push(`wind ${cw} vs py ${pyWind}`);
  wCount[pyWind] = (wCount[pyWind] || 0) + 1;
}
const N = fx.samples.length;
console.log('engine parity (' + N + ' cells, ' + (Date.now() - t0) + ' ms)');
check('every modelled cell evaluates', nOk === N, nOk + '/' + N);
check('ski18 class agrees with the pipeline', ski / N >= 0.985, (100 * ski / N).toFixed(1) + '% ' + miss.join('; '));
check('simple class agrees with the pipeline', sim / N >= 0.985, (100 * sim / N).toFixed(1) + '%');
check('ski6 (Skiqualität) agrees with the pipeline', s6 / N >= 0.985, (100 * s6 / N).toFixed(1) + '% ' + miss6.join('; '));
check('a map tile gets every metric its ski6 class needs (metsFor)', drawn === nOk, drawn + '/' + nOk);
check('wind (Triebschnee) agrees with the pipeline', wd / N >= 0.985, (100 * wd / N).toFixed(1) + '% ' + missW.join('; '));
check('every wind class occurs in the test', [0, 4, 5, 6, 7].every((k) => wCount[k] >= 20), JSON.stringify(wCount));
check('a map tile gets every metric its wind class needs (metsFor)', drawnW === nOk, drawnW + '/' + nOk);
check('without the wind maps: the plain indices, as in the pipeline', wdOld / N >= 0.985, (100 * wdOld / N).toFixed(1) + '%');
{
  let same = 0, cm = 0;
  for (const [mv, tr, ex, ca, sl, as, dx, dy, bo, st, c] of fx.spots) {
    if (E.windSpot(mv, tr, ex, ca == null ? NaN : ca, sl, as, dx, dy, bo) === st) same++;
    cm = Math.max(cm, Math.abs(E.wcm - c)); }
  check('windSpot() = wind_engine.spot, number by number', same === fx.spots.length && cm < 1e-9, same + '/' + fx.spots.length + ', cm off by ' + cm.toExponential(0));
  check('windQ(): the tile under a map tile, none where there is none', (() => {
    const [x, y] = fx.pack.wind.tiles[0], a = E.windQ(14, x * 8 + 5, y * 8 + 2), b = E.windQ(9, x >> 2, y >> 2);
    return a.wkey === `11/${x}/${y}` && b.wkey === `9/${x >> 2}/${y >> 2}` && E.windQ(11, x + 50, y) === null
      && [a, b].every((q) => windBytes[q.wkey].length === 131072); })());
}

// render(): one tile over the fixture grid, flat 2000 m terrain
{
  const G = fx.pack.grid;
  // grid centre -> WGS84 by inverting E.wgs2lv03 numerically
  const ce = G.xll + G.nc * G.cs / 2, cn = G.yll + G.nr * G.cs / 2;
  let lat = 46.5, lon = 7.5;
  for (let it = 0; it < 50; it++) {
    const [e, n] = E.wgs2lv03(lat, lon);
    lon += (ce - e) / 76000; lat += (cn - n) / 111000;
  }
  const z = 12, nn = 2 ** z;
  const x = Math.floor((lon + 180) / 360 * nn);
  const y = Math.floor((1 - Math.log(Math.tan(lat * Math.PI / 180) + 1 / Math.cos(lat * Math.PI / 180)) / Math.PI) / 2 * nn);
  const tb = new Uint8ClampedArray(256 * 256 * 4);
  const v = 2000 + 32768;
  for (let i = 0; i < 256 * 256; i++) { tb[i * 4] = v >> 8; tb[i * 4 + 1] = v & 255; tb[i * 4 + 3] = 255; }
  const t1 = Date.now();
  const px = E.render({ z, x, y, size: 256, layer: 'ski18', tkey: 'k', tz: z, tx: x, ty: y, tbytes: tb });
  const ms = Date.now() - t1;
  let painted = 0; for (let i = 3; i < px.length; i += 4) if (px[i]) painted++;
  check('render() paints a tile inside the model area', painted > 1000, painted + ' px in ' + ms + ' ms');
  // the wind layer: every pixel has the class of its spot on the wind maps
  const qw = { z, x, y, size: 256, layer: 'wind', tkey: 'k', tz: z, tx: x, ty: y, tbytes: tb, track: true }, wq = E.windQ(z, x, y);
  const pw = E.render(Object.assign({}, qw, wq, { wbytes: windBytes[wq.wkey] })), kinds = new Set(pw.trk.c);
  const again = E.render(Object.assign({}, qw, wq)), bare = E.render(qw);
  check('render() draws the wind layer from its maps', [4, 5, 6, 7].every((k) => kinds.has(k)), [...kinds].sort().join(','));
  check('render() keeps the wind tile: the next frame needs no bytes', again.every((v, i) => v === pw[i]));
  check('render() without the wind tile still draws', !bare.every((v, i) => v === pw[i]) && bare.some((v) => v));
  { let hit = 0, n0 = 0; const mw = new Float64Array(E.nm);
    for (let k = 0; k < 400; k++) {
      const px = (k * 61) % 256, py = (k * 97) % 256, gx = (x + (px + 0.5) / 256) / nn, gy = (y + (py + 0.5) / 256) / nn;
      const la = Math.atan(Math.sinh(Math.PI * (1 - 2 * gy))) * 180 / Math.PI, lo = gx * 360 - 180, [e, n] = E.wgs2lv03(la, lo);
      const sb = E.gridBil(E.shade, e, n); if (sb < 0 || E.gridAt(E.shade, e, n) === 255) continue;
      if (!E.evalAt(e, n, 2000, 0, 0, sb / 254, E.candidates(e, n, 60000), mw)) continue;
      n0++; if (E.clsWind(mw, ground(la, lo, 0, 0)) === pw.trk.c[py * 256 + px]) hit++; }
    check('render(): the class at a pixel is the class of that place', n0 > 200 && hit === n0, hit + '/' + n0); }
  const px2 = E.render({ z, x, y, size: 256, layer: 'density', tkey: 'k', tz: z, tx: x, ty: y, tbytes: tb });
  let p2 = 0; for (let i = 3; i < px2.length; i += 4) if (px2[i]) p2++;
  check('density layer renders too', p2 > 1000, p2 + ' px');
  // depth bands: "density@2" is the 40-60 cm band, the band resets afterwards
  const px3 = E.render({ z, x, y, size: 256, layer: 'density@2', tkey: 'k', tz: z, tx: x, ty: y, tbytes: tb });
  check('density band key is read and the tile has the right size', px3.length === px2.length && E.densBand === 2, 'band ' + E.densBand);
  E.render({ z, x, y, size: 16, layer: 'density', tkey: 'k', tz: z, tx: x, ty: y, tbytes: tb });
  check('plain "density" is the top band again', E.densBand === 0);
  // density steps: 150 pulvrig (class 3), 250 gesetzt (5), 320 hart (7)
  const mm = new Float64Array(E.nm), col = [0, 0, 0, 0], cls = [];
  [150, 250, 320].forEach(d => { mm.fill(0); mm[E.mi.total_hs_cm] = 80; mm[E.mi.surface_density] = d; if (E.mi.dens_0_20 != null) mm[E.mi.dens_0_20] = d; E.color('density', mm, col); cls.push(E.cls); });
  mm.fill(0); mm[E.mi.surface_density] = 150; mm[E.mi.total_hs_cm] = 3; E.color('density', mm, col);
  check('no density on a cover under 5 cm', col[3] === 0);
  check('density classes split at 180 / 300 kg/m3', cls[0] <= 3 && cls[1] >= 4 && cls[1] <= 6 && cls[2] >= 7, cls.join(','));
}
// precipitation pattern: same scaling as variant_a/precip.apply()
{
  const G = fx.pack.grid, x = E.mi;
  const e = G.xll + 10.5 * G.cs, n = G.yll + (G.nr - 10.5) * G.cs;   // centre of cell (10, 10)
  const m2 = new Float64Array(E.nm);
  m2[x.powder_depth_cm] = 20; m2[x.total_hs_cm] = 100;
  E.adjPrecip(m2, e, n);
  check('no precip raster -> nothing changes', m2[x.powder_depth_cm] === 20 && m2[x.total_hs_cm] === 100);
  const data = new Uint8Array(G.nr * G.nc).fill(255);
  for (let r = 8; r <= 12; r++) for (let c = 8; c <= 12; c++) data[r * G.nc + c] = 130;
  E.precip = { w: G.nc, h: G.nr, data }; E.pk.precip = { file: 'x', cs: G.cs };
  E.adjPrecip(m2, e, n);
  check('R = 1.3 scales powder x1.3 and moves HS by the same', Math.abs(m2[x.powder_depth_cm] - 26) < 1e-6
        && Math.abs(m2[x.total_hs_cm] - 106) < 1e-6, m2[x.powder_depth_cm] + ' / ' + m2[x.total_hs_cm]);
  // an older export's x2 is held to x1.4 (precip.py R_MAX)
  for (let r = 8; r <= 12; r++) for (let c = 8; c <= 12; c++) data[r * G.nc + c] = 200;
  const m4 = new Float64Array(E.nm); m4[x.powder_depth_cm] = 20; m4[x.total_hs_cm] = 100;
  E.adjPrecip(m4, e, n);
  check('R above 1.4 is held at 1.4', Math.abs(m4[x.powder_depth_cm] - 28) < 1e-6, String(m4[x.powder_depth_cm]));
  const m3 = new Float64Array(E.nm); m3[x.powder_depth_cm] = 20; m3[x.total_hs_cm] = 100;
  E.adjPrecip(m3, G.xll + 30.5 * G.cs, G.yll + (G.nr - 30.5) * G.cs);
  check('255 (no correction) leaves the cell alone', m3[x.powder_depth_cm] === 20);
  E.precip = null; E.pk.precip = undefined;
}
// ── reports on the map (E.rep*) ─────────────────────────────────────────
{
  const T = E.pk.thresholds;
  const quick = (cd, extra) => Object.assign({ lat: 46.8, lng: 9.0, condition_data: cd }, extra);
  const one = cd => E.repParse(quick(cd))[0];
  check('a powder report carries its depth and exposure',
    (() => { const o = one({ snow: 'pulver', powderAmountCm: 25, aspect: 'N', altitudeM: 2100 });
      return o.g === 'pow' && o.cm === 25 && o.asp === 0 && o.alt === 2100; })());
  check('stages: windpressed, wet powder, corn, old powder',
    one({ snow: 'windgepresst', qual: { v: 0 } }).g === 'set' && one({ snow: 'windgepresst', qual: { v: 2 } }).g === 'crust'
    && one({ snow: 'nasspulver', qual: { v: 0 } }).g === 'pow' && one({ snow: 'nasspulver', qual: { v: 2 } }).g === 'wet'
    && one({ snow: 'sulz' }).g === 'sulz' && one({ snow: 'kantig', qual: { v: 1 } }).g === 'set');
  check('no snow stays a local, thin-cover report', (() => { const o = one({ snow: 'aper' });
    return o.g === 'thin' && o.hsMax === 40; })());
  const drawn = E.repParse(quick({ zones: [{ type: 'drift', centroid: [46.8, 9.0] },
    { type: 'powder', centroid: [46.81, 9.01], elevMin: 2000, elevMax: 2200, cm: 30, aspectDeg: 10, slope: 30 }] }));
  check('drawn zones: drift says nothing on this map, powder keeps its height band',
    drawn.length === 1 && drawn[0].g === 'pow' && drawn[0].e0 === 2000 && drawn[0].alt === 2100);
  // no exposure stored with it: the app reads the slope under the point
  const pts = E.repParse(quick({ zones: [{ type: 'powder', centroid: [46.8, 9.0], elevMin: 2010, elevMax: 2090, cm: 20, n: 1, src: 'route' }] }));
  check('a snow point on a recorded track is a pin, not a zone for every exposure',
    pts.length === 1 && !pts[0].zone && pts[0].asp === null && drawn[0].zone === true);
  check('a recorded tour\'s overall answer counts, marked as a summary',
    (() => { const o = one({ details: { snow: 'Bruchharsch' } }); return o.g === 'crust' && o.sum === true; })());

  const c0 = E.repCred(0, 0, null, false), c3 = E.repCred(3, 3, null, false), g = E.repCred(0, 0, 'bergfuehrer', false);
  check('confirmations raise the credibility, at most 1',
    c0 === 0.55 && c3 > 0.7 && E.repCred(50, 500, 'bergfuehrer', true) === 1, [c0, c3].join(' '));
  // people give themselves the guide label: worth one confirmation, not three
  check('the self-declared guide label counts about as much as one confirmation',
    g > c0 && g < E.repCred(2, 0, null, false) && Math.abs(g - E.repCred(1, 0, null, false)) < 0.03, [c0, g].join(' '));
  // votes «Stimmt nicht mehr»
  const v = (n, s) => E.repCred(n, 0, null, false, s);
  check('a vote against takes weight away, less from a confirmed report',
    v(0, 0) === c0 && v(0, 1) === c0 / 2 && v(3, 1) < v(3, 0) && v(3, 1) / v(3, 0) > 0.7 && v(3, 3) < v(3, 1), [v(0, 1), v(3, 1), v(3, 3)].join(' '));
  check('one against an unconfirmed report: too little left to override the model', v(0, 1) < E.REP_T && v(1, 1) > E.REP_T, [v(0, 1), v(1, 1)].join(' '));
  const reach = (g, c, f, v) => E.repReach(g, c, f == null ? null : f, v);
  check('a more credible report reaches further: 60 % of the way unconfirmed, all of it from 0.9 on',
    Math.abs(reach('crust', c0)[1] - 6000) < 1 && Math.abs(reach('crust', 0.9)[1] - 10000) < 1 && reach('crust', 1)[1] === reach('crust', 0.9)[1]
    && reach('crust', 0.7)[1] > reach('crust', c0)[1], [reach('crust', c0), reach('crust', 1)].join(' / '));
  check('how far depends on the kind of snow, and a gully report stays closer',
    reach('crust', 1)[1] > reach('pow', 1)[1] && reach('pow', 1)[1] > reach('hard', 1)[1] && reach('hard', 1)[1] > reach('thin', 1)[1]
    && reach('crust', 1, 0.75)[1] === 5000 && reach('crust', 1, 0)[1] === 10000 && reach('thin', 1, 1)[1] === 1000);
  check('no exact spot, or an export without the landform map: not beyond 3.5 km', reach('crust', 1, null, true)[1] === 3500);
  check('fades with age, ends with new snow; wet snow only for a few hours',
    E.repAge('pow', 6, 0) === 1 && E.repAge('pow', 30, 0) < 1 && E.repAge('pow', 49, 0) === 0 && E.repAge('pow', 6, 10) === 0
    && E.repAge('pow', -5, 0) === 0 && E.repAge('sulz', 2, 0) === 1 && E.repAge('sulz', 6, 0) === 0);

  // a report on a 30 degree north slope at 2000 m
  const ob = (over) => { const o = Object.assign({ e: 700000, n: 200000, e0: 2000, e1: 2000, slp: 30, asp: 0, at: 25,
    g: 'crust', cm: null, w: 0.55, f: null, fo: null, u: 'a' }, over);
    if (!o.R) [o.R0, o.R] = E.repReach(o.g, o.w, o.f); return o; };
  const k = (dx, el, sl, as, o, f) => E.repKern(o || ob(), 700000 + dx, 200000, el, sl, as, null, f == null ? null : f);
  check('same slope next door matches', k(300, 2050, 32, 10) >= E.REP_T, k(300, 2050, 32, 10).toFixed(2));
  check('not on the other side of the mountain, not 400 m higher, not on flat ground, not far away',
    k(300, 2000, 30, 180) === 0 && k(300, 2400, 30, 0) === 0 && k(300, 2000, 2, 0) === 0 && k(7000, 2000, 30, 0) === 0);
  // the reach is what the map shows: up to there the report overrides the model, not beyond
  for (const w of [0.55, 0.75, 1]) for (const g of ['pow', 'crust', 'hard', 'thin']) { const o = ob({ g, w });
    check('reaches as far as it says: ' + g + ' ' + w, k(o.R - 20, 2000, 30, 0, o) >= E.REP_T && k(o.R + 1, 2000, 30, 0, o) === 0
      && k(o.R0 * 0.9, 2000, 30, 0, o) > k(o.R - 20, 2000, 30, 0, o)); }
  // exposure: full to 25 degrees off, nothing from 60 on; only the sunnier side
  // of a crust and the shadier side of powder go further
  const sure = (g, asp) => ob({ g, asp, w: 1 }), on = (o, as) => k(300, 2000, 30, as, o) >= E.REP_T;
  check('a north-west report says nothing about east or south', ['pow', 'hard'].every((g) => !on(sure(g, 315), 90) && !on(sure(g, 315), 180)) && !on(sure('crust', 315), 180));
  check('a crust in the west holds in the south-west, not in the north-west', on(sure('crust', 270), 210) && !on(sure('crust', 270), 330));
  check('powder in the west holds in the north-west, not in the south-west', on(sure('pow', 270), 330) && !on(sure('pow', 270), 210));
  check('wind-pressed snow goes neither way', !on(sure('hard', 270), 330) && !on(sure('hard', 270), 210));
  // landform: 1 gully, 0 open slope, -1 ridge
  const fm = (g, from, to) => on2(ob({ g, w: 1, f: from }), to), on2 = (o, f) => k(300, 2000, 30, 0, o, f) >= E.REP_T;
  check('out of a couloir only other gullies, not the slope beside it, not a ridge',
    ['pow', 'crust', 'hard', 'wet', 'thin'].every((g) => fm(g, 0.8, 1) && fm(g, 0.8, 0.5) && !fm(g, 0.8, 0) && !fm(g, 0.8, -0.8)));
  check('... and a report from a ridge only holds on ridges', fm('hard', -0.8, -1) && !fm('hard', -0.8, 0) && !fm('hard', -0.8, 0.8));
  check('a gully report says nothing where the landform is unknown', E.repForm({ g: 'pow', f: 0.8 }, null) === 0 && E.repForm({ g: 'pow', f: 0 }, null) === 1);
  check('from an open slope: melt and powder count in hollows too, powder not on ridges, wind crust on neither',
    fm('crust', 0, 1) && fm('crust', 0, -1) && fm('pow', 0, 1) && !fm('pow', 0, -1) && !fm('hard', 0, 1) && !fm('hard', 0, -1));
  check('without a landform at the report it counts on all of them', fm('hard', null, 1) && fm('hard', null, -1));
  // the two cases the rules were made for
  const cou = ob({ g: 'pow', cm: 30, w: 1, asp: 315, slp: 38, f: 0.8 }), cr = ob({ g: 'crust', w: 1, asp: 180, f: 0 });
  check('north-west couloir: other north-west gullies 4 km off, not 5.5 km off, never the open slope 50 m away',
    k(4000, 2000, 36, 320, cou, 0.75) >= E.REP_T && k(5500, 2000, 36, 320, cou, 0.75) === 0 && k(50, 2000, 38, 315, cou, 0) < E.REP_T);
  check('crust on a 30 degree south slope: south slopes 8 km off, not the west slope next door',
    k(8000, 2000, 32, 185, cr, 0) >= E.REP_T && k(300, 2000, 30, 270, cr, 0) === 0);
  // the model as a brake (mg, mp: what it says at the report itself)
  const br = (o, m6, pw) => E.repBrake(Object.assign({ mg: 'crust', mp: 0 }, o), m6, pw);
  check('model: 15 cm more powder than at the report buries its crust, the same snow does not hold it back',
    br({ g: 'crust' }, 4, 15) === 0 && br({ g: 'crust' }, 4, 10) < 0.5 && br({ g: 'crust' }, 2, 0) === 1 && br({ g: 'crust', mg: 'pow', mp: 30 }, 4, 45) === 1 && br({ g: 'crust', mg: 'pow', mp: 30 }, 4, 62) === 0
    && br({ g: 'pow' }, 4, 40) === 1 && br({ g: 'thin' }, 4, 40) === 1 && E.repBrake({ g: 'crust', mp: null }, 4, 40) === 1);
  const pick = (list, m6, dx, hs) => E.repPick(list, 700000 + (dx || 300), 200000, 2000, 30, 0, null, m6, hs == null ? 80 : hs, 0);
  check('crust report overrides model powder', (pick([ob()], 4) || {}).cls === 2);
  check('the model seeing it wet now ends a crust report', pick([ob()], 7) === null);
  check('thin cover keeps its warning', pick([ob({ g: 'pow', cm: 30 })], 10) === null);
  const pw = pick([ob({ g: 'pow', cm: 25 })], 2);
  check('powder gets the class of its depth', pw && pw.cls === (25 < T.SK_P1 ? 3 : 25 < T.SK_P2 ? 4 : 5) && pw.pw === 25, JSON.stringify(pw && [pw.cls, pw.pw]));
  // depth: the difference to the model carries over, less with the distance
  const dp = (o, pwm, dx) => E.repPick([o], 700000 + dx, 200000, 2000, 30, 0, null, 4, 80, pwm, 0), d10 = ob({ g: 'pow', cm: 25, w: 1, mg: 'pow', mp: 15, f: 0 });
  check('10 cm more than the model at the report: about 10 more next door, fewer far away',
    Math.abs(dp(d10, 20, 100).pw - 30) < 0.5 && dp(d10, 20, 5500).pw < 26 && dp(d10, 20, 5500).pw > 22, [dp(d10, 20, 100).pw, dp(d10, 20, 5500).pw].map((v) => v.toFixed(1)).join(' '));
  check('new snow since the report is not taken for an error of the model',
    Math.abs(dp(ob({ g: 'pow', cm: 20, ns: 5, w: 1, mg: 'pow', mp: 25, f: 0 }), 25, 100).pw - 25) < 0.1);
  // too weak alone 1 km away, enough when a second person says the same
  const weak = ob({ w: 0.36 }), far = 1150;
  check('a second person saying the same adds up',
    pick([weak], 4, far) === null && (pick([weak, ob({ w: 0.36, u: 'b' })], 4, far) || {}).cls === 2);
  check('the same person twice does not', pick([weak, ob({ w: 0.36 })], 4, far) === null);
  check('the more credible report wins', (pick([ob({ g: 'pow', cm: 20, w: 0.5, u: 'b' }), ob({ w: 0.95 })], 4) || {}).cls === 2);
  check('a tie goes to the newer one (first in the list)', (pick([ob({ g: 'pow', cm: 15, u: 'b' }), ob()], 1) || {}).cls === 4
    && (pick([ob(), ob({ g: 'pow', cm: 15, u: 'b' })], 1) || {}).cls === 2);

  // render(): around a report the tile changes, further away it does not
  const G = fx.pack.grid, ce = G.xll + G.nc * G.cs / 2, cn = G.yll + G.nr * G.cs / 2;
  let lat = 46.5, lon = 7.5;
  for (let it = 0; it < 50; it++) { const [e, n] = E.wgs2lv03(lat, lon); lon += (ce - e) / 76000; lat += (cn - n) / 111000; }
  const z = 12, nn = 2 ** z, S = 256;
  const x = Math.floor((lon + 180) / 360 * nn);
  const y = Math.floor((1 - Math.log(Math.tan(lat * Math.PI / 180) + 1 / Math.cos(lat * Math.PI / 180)) / Math.PI) / 2 * nn);
  const mid = [Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + 0.5) / nn))) * 180 / Math.PI, (x + 0.5) / nn * 360 - 180];
  const [me, mn] = E.wgs2lv03(mid[0], mid[1]);
  const tb = new Uint8ClampedArray(256 * 256 * 4);
  for (let i = 0; i < 256 * 256; i++) { tb[i * 4] = (2000 + 32768) >> 8; tb[i * 4 + 1] = (2000 + 32768) & 255; tb[i * 4 + 3] = 255; }
  const q = { z, x, y, size: S, layer: 'ski6', tkey: 'flat', tz: z, tx: x, ty: y, tbytes: tb, track: true };
  const a = E.render(q);
  // thin cover: never vetoed by wet snow, so the fixture's weather cannot hide it
  const rp = { e: me, n: mn, e0: 2000, e1: 2000, slp: 0, asp: null, at: 35, g: 'thin', cm: null, w: 1, R0: 450, R: 900, f: null, fo: null, u: 'a', k: 7 };
  const b = E.render(Object.assign({}, q, { reps: [rp] }));
  const at = (t, dx) => t.trk.c[(S / 2) * S + S / 2 + dx];
  check('render(): the report decides the class around it, and says which report',
    at(b, 0) === 10 && b.trk.r[(S / 2) * S + S / 2] === 7, at(a, 0) + ' -> ' + at(b, 0));
  let outside = 0, diff = 0;
  const [mx] = [S / 2], mpp = 156543.03392 * Math.cos(mid[0] * Math.PI / 180) / nn * 256 / S;
  for (let py = 0; py < S; py++) for (let px = 0; px < S; px++) {
    if (Math.hypot(px - mx, py - mx) * mpp < 1100) continue; outside++;
    if (a.trk.c[py * S + px] !== b.trk.c[py * S + px]) diff++; }
  check('render(): nothing changes beyond its reach', outside > 1000 && diff === 0, diff + ' of ' + outside);
  // a tile gets (and is keyed by) the reports that reach it, wherever the pin is
  const w = 156543.03392 * Math.cos(mid[0] * Math.PI / 180) / nn * 256;   // tile width, m
  const near = Object.assign({}, rp, { e: me + w * 0.5 + 500, k: 1 }), away = Object.assign({}, rp, { e: me + w * 0.5 + 2500, k: 2 });
  const some = E.repIn([near, away, rp], z, x, y);
  check('repIn(): a report next door that reaches over the edge counts, one further away does not',
    some.length === 2 && some[0] === near && some[1] === rp && E.repIn([away], z, x, y).length === 0 && E.repIn([away], z, x + 1, y).length === 1);
  const all = E.render(Object.assign({}, q, { reps: [near, away, rp] })), cut = E.render(Object.assign({}, q, { reps: some }));
  check('render() draws the same from that short list', all.every((v, i) => v === cut[i]));
  // landform: the left half of the tile a gully, the right half an open slope
  E.lf = { zmin: 8, zmax: 12, tiles: [[x, y]], zero: 128, step: 0.01 }; E.fkeys = null;
  check('formQ(): the tile of the map under a terrain tile, and its parents', E.formQ(z + '/' + x + '/' + y) && E.formQ('11/' + (x >> 1) + '/' + (y >> 1)) && !E.formQ(z + '/' + (x + 1) + '/' + y) && E.formOf(0) === null);
  const fb = new Uint8Array(65536).map((_, i) => (i % 256 < 128 ? 228 : 128));
  const gl = E.render(Object.assign({}, q, { reps: [Object.assign({}, rp, { f: 0.8 })], fbytes: fb }));
  let inG = 0, inS = 0;
  for (let i = 0; i < S * S; i++) if (gl.trk.r[i]) { if (i % S < S / 2 - 3) inG++; else if (i % S > S / 2 + 3) inS++; }
  check('render(): a gully report stays in the gully', inG > 500 && inS === 0, inG + ' / ' + inS);
  let dark = 0; for (let i = 0; i < S * S; i++) if (b[i * 4] === 15 && b[i * 4 + 1] === 23 && b[i * 4 + 2] === 42) dark++;
  check('render(): a dashed line marks where the report counts', dark > 100 && dark < 800 && !a.some((v, i) => i % 4 === 0 && v === 15 && a[i + 1] === 23 && a[i + 2] === 42), dark + ' px');
  E.lf = null; E.fkeys = null;
  const a2 = E.render(q);
  check('render() without reports is as before', a2.every((v, i) => v === a[i]) && E.force6 === 0);
  const w0 = E.render(Object.assign({}, q, { layer: 'wind' })), w1 = E.render(Object.assign({}, q, { layer: 'wind', reps: [rp] }));
  check('other layers ignore reports', w1.every((v, i) => v === w0[i]));
}
// vaHiRun() sends a worker the bytes of a tile once and then relies on it
// still having them. The worst order: a tile is sent, every one known before it
// is used again, as many new ones are sent -- it must be there all the same.
{
  const cap = (n) => +(src.match(new RegExp('W\\.' + n + '\\.size>(\\d+)')) || [])[1];
  const lasts = (n, use) => {
    if (!(n > 1)) return false;
    for (let i = 0; i < n - 1; i++) use('a' + i, true);
    use('k', true);
    for (let i = 0; i < n - 1; i++) use('a' + i, false);
    for (let i = 0; i < n - 1; i++) use('b' + i, true);
    try { return !!use('k', false); } catch (e) { return false; }
  };
  const flat = new Uint8Array(256 * 256 * 4).fill(128), grey = new Uint8Array(256 * 512);
  check('a worker still has every terrain tile it was sent', lasts(cap('sent'), (k, b) => E.terrain(k, b ? flat : null, 11, 720)), cap('sent') + ' sent last');
  check('... and every tile of the wind maps', lasts(cap('wsent'), (k, b) => E.windTile(k, b ? grey : null)), cap('wsent') + ' sent last');
}
// terrPin(): the slope a report's pin stands on
{
  const terrPin = new Function(grab('terrStats') + '\n' + grab('terrPin') + '\nreturn terrPin;')();
  const lat = 46.5, z = 12, mpp = 156543.03392 * Math.cos(lat * Math.PI / 180) / 2 ** z, N = 256;
  const tile = (f) => { const el = new Float32Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) el[r * N + c] = f((c + 0.5 - 128) * mpp, (128 - r - 0.5) * mpp); return el; };   // x east, y north, m
  const off = (a, b) => Math.abs((a - b + 540) % 360 - 180), tan = Math.tan(30 * Math.PI / 180);
  // falls to the north-east at 30 degrees, with 4 m of bumps from pixel to pixel
  const ne = terrPin(tile((x, y) => 2000 - (x + y) / Math.SQRT2 * tan + 2 * Math.sin(x) + 2 * Math.cos(1.7 * y)), 128, 128, lat, z);
  check('terrPin(): exposure, steepness and height of a bumpy slope', off(ne.aspect, 45) < 5 && Math.abs(ne.slope - 30) < 4 && Math.abs(ne.elev - 2000) < 5,
    [ne.aspect, ne.slope, ne.elev].map((v) => Math.round(v)).join(' '));
  // a ridge running north-south: the pin 40 m east of the crest is on the east side
  const ridge = tile((x) => 2500 - Math.abs(x) * tan);
  const east = terrPin(ridge, 128 + 40 / mpp, 128, lat, z), west = terrPin(ridge, 128 - 40 / mpp, 128, lat, z);
  check('terrPin(): on a ridge it is the side the pin is on', off(east.aspect, 90) < 5 && off(west.aspect, 270) < 5,
    [east.aspect, west.aspect].map((v) => Math.round(v)).join(' '));
  const edge = terrPin(tile((x, y) => 2000 - y * tan), 0.2, 255.8, lat, z);
  check('terrPin(): at the corner of a tile', off(edge.aspect, 0) < 5 && Math.abs(edge.slope - 30) < 2);
}
console.log('\n' + (fails.length ? 'FAILED: ' + fails : 'VA ENGINE OK'));
process.exit(fails.length ? 1 : 0);
