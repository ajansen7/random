// Pulls live ski conditions into facts.json for the Ski call page.
// Usage: node collect.js [YYYY-MM-DD]   (the ski day; default: tomorrow in Denver)
// Needs curl and Playwright's Chromium. Every source fails on its own: a dead one becomes a line in facts.problems.
const { execFile } = require('child_process');
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36';
const problems = [];
const denver = (d, o) => new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Denver', ...o }).format(d);
const ymd = d => denver(d, { year: 'numeric', month: '2-digit', day: '2-digit' });
const addDays = (s, n) => { const d = new Date(s + 'T12:00:00Z'); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); };
const now = new Date(), today = ymd(now), skiDate = process.argv[2] || addDays(today, 1);

// drive: minutes from Boulder on empty roads (OSRM)
const RESORTS = [
  { id: 'eldora', name: 'Eldora', ots: 'eldora-mountain-resort', grid: 'BOU/43,72', lat: 39.9372, lon: -105.5827, snotel: ['564:CO:SNTL', 'Lake Eldora'], drive: 44, read: powdr,
    api: 'https://api.eldora.com/api/v1/dor/agent-friendly/', skip: ['Nordic', 'Uphill'], url: 'https://www.eldora.com/the-mountain/current-conditions/snow-report-weather/' },
  { id: 'wp', name: 'Winter Park', ots: 'winter-park-resort', grid: 'BOU/37,70', lat: 39.8868, lon: -105.7625, snotel: ['335:CO:SNTL', 'Berthoud Summit'], drive: 122, read: mtnReport,
    areas: ['WINTER PARK', 'TERRAIN PARK', 'MARY JANE', 'PARSENN BOWL', 'VASQUEZ RIDGE', 'EAGLE WIND', 'THE CIRQUE'], url: 'https://www.winterparkresort.com/the-mountain/mountain-report' },
  { id: 'copper', name: 'Copper', ots: 'copper-mountain-resort', grid: 'BOU/22,54', lat: 39.5017, lon: -106.1497, snotel: ['415:CO:SNTL', 'Copper Mountain'], drive: 119, read: powdr,
    api: 'https://api.coppercolorado.com/api/v1/dor/agent-friendly/', skip: ['Mountain Biking', 'Cross Country Skiing', 'Uphill Trails', 'Hiking', 'Woodward Mountain Park'], url: 'https://www.coppercolorado.com/the-mountain/trail-lift-info/winter-trail-report' },
  { id: 'abasin', name: 'A-Basin', ots: 'arapahoe-basin-ski-area', grid: 'BOU/32,59', lat: 39.6343, lon: -105.8715, snotel: ['505:CO:SNTL', 'Grizzly Peak'], drive: 112, read: mtnReport,
    areas: ['FRONT SIDE TERRAIN', 'PALLAVICINI', 'MOLLY HOGAN', 'THE BEAVERS', 'MONTEZUMA BOWL', 'STEEP GULLIES', 'EAST WALL'], url: 'https://www.arapahoebasin.com/snow-report/' },
];
// Backcountry zones for the tour check
const TOURS = [
  { id: 'indianpeaks', name: 'Indian Peaks', grid: 'BOU/43,77', lat: 40.05, lon: -105.6, snotel: ['838:CO:SNTL', 'University Camp'], drive: 52 },
  { id: 'berthoud', name: 'Berthoud Pass', grid: 'BOU/36,66', lat: 39.798, lon: -105.777, snotel: ['335:CO:SNTL', 'Berthoud Summit'], drive: 99 },
  { id: 'loveland', name: 'Loveland Pass', grid: 'BOU/32,60', lat: 39.6636, lon: -105.879, snotel: ['602:CO:SNTL', 'Loveland Basin'], drive: 103 },
];
const ALL = [...RESORTS, ...TOURS];

const get = url => new Promise((ok, no) => execFile('curl', ['-sfL', '--compressed', '-m', '25', '-A', UA, url], { maxBuffer: 5e7 },
  (e, out) => e ? no(new Error('curl exit ' + e.code)) : ok(out)));
const attempt = async (label, fn) => { try { return await fn(); } catch (e) { problems.push(`${label}: ${String(e.message || e).slice(0, 140)}`); return null; } };
const text = h => h.replace(/<(script|style|svg)[\s\S]*?<\/\1>/g, '').replace(/<\/?(p|div|li|tr|h\d|br|section)\b[^>]*>/g, '\n').replace(/<[^>]+>/g, '')
  .replace(/&quot;/g, '"').replace(/&#x27;|&#39;/g, "'").replace(/&amp;|&#0?38;/g, '&').replace(/&nbsp;/g, ' ').replace(/[ \t]+/g, ' ').replace(/\s*\n\s*/g, '\n').trim();
const must = (m, what) => { if (!m) throw new Error('page layout changed, no ' + what); return m; };
const table = md => md.split('\n').filter(l => l.startsWith('| ')).slice(1).map(l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
const num = (s, re) => { const m = s.match(re); return m ? +m[1].replace(/,/g, '') : null; };
// trails: [{name, area, open, level: green|blue|blueblack|black|double, groomed, note}]
const tally = trails => {
  const by = {}; for (const t of trails) { const k = by[t.level] ||= { open: 0, total: 0 }; k.total++; if (t.open) k.open++; }
  return { runs: { open: trails.filter(t => t.open).length, total: trails.length }, by,
    trails: trails.map(({ name, area, level, open, hold, groomed, bumps, glade, note }) => ({ name, area, level, open, hold, groomed, bumps, glade, note })),
    areas: Object.entries(trails.reduce((a, t) => { const k = a[t.area] ||= [0, 0]; k[1]++; if (t.open) k[0]++; return a; }, {})).map(([name, [open, total]]) => ({ name, open, total })) };
};

// Eldora and Copper publish plain-text feeds meant for software
async function powdr(r) {
  const [rep, lifts, trails] = await Promise.all(['snow-reports', 'lifts', 'trails'].map(k => get(r.api + k)));
  const LV = { easiest: 'green', more_difficult: 'blue', most_difficult: 'black', extreme: 'double', extreme_terrain: 'double' };
  const T = table(trails).filter(c => !r.skip.includes(c[1])).map(c => ({ name: c[0], area: c[1], open: c[2] === 'open', level: LV[c[3]] || 'unrated',
    groomed: c[4] === 'groomed', bumps: false, glade: /gladed/.test(c[5]), note: c[6] === 'N/A' ? '' : c[6] }));
  const L = table(lifts);
  return { ...tally(T), lifts: { open: L.filter(c => c[2] === 'open').length, total: L.length, closed: L.filter(c => c[2] !== 'open').map(c => c[0]) },
    snow: { base: num(rep, /Base Depth: (\d+)/), h24: num(rep, /24 Hour Total: (\d+)/), h48: num(rep, /48 Hour Total: (\d+)/), d7: num(rep, /7 Day Total: (\d+)/), season: num(rep, /Season Total: (\d+)/) },
    reportTime: (rep.match(/Published Date: (.+)/) || [])[1], narrative: rep.split('Written Report Information:')[1]?.trim().slice(0, 5000) };
}

// Winter Park and A-Basin draw the same report by script, so read what the page shows
async function mtnReport(r) {
  const b = await chromium.launch();
  try {
    const p = await b.newPage({ viewport: { width: 1280, height: 1600 } });
    await p.goto(r.url, { waitUntil: 'domcontentloaded', timeout: 30000 });
    await p.waitForSelector('li[class*=TrailWidget_trail]', { timeout: 25000 });
    const d = await p.evaluate(areas => {
      const trails = [...document.querySelectorAll('li[class*=TrailWidget_trail]')].map(li => {
        let e = li, area = ''; // the nearest heading above this run that names a territory
        while (e && !area) { let s = e; while (s && !area) { const t = (s.innerText || '').split('\n')[0].trim().toUpperCase(); if (s !== li && areas.includes(t)) area = t; s = s.previousElementSibling; } e = e.parentElement; }
        const h = li.innerHTML; return { name: li.querySelector('[class*=TrailWidget_name]')?.textContent.trim(), st: li.querySelector('[class*=TrailWidget_status]')?.textContent.trim() || '',
          ic: (h.match(/fa-ski-([a-z-]+?)-solid/) || [])[1], area, groomed: /fa-grooming/.test(h), bumps: /fa-moguls/.test(h), glade: /fa-tree/.test(h) };
      });
      return { trails, text: document.body.innerText };
    }, r.areas);
    const LV = { green: 'green', blue: 'blue', 'blue-black': 'blueblack', black: 'black', 'double-black': 'double' };
    const T = d.trails.filter(t => LV[t.ic]).map(t => ({ name: t.name, area: t.area, open: /open/i.test(t.st), hold: /hold/i.test(t.st), level: LV[t.ic], groomed: t.groomed, bumps: t.bumps, glade: t.glade, note: /upper|lower/i.test(t.st) ? t.st : '' }));
    const s = d.text, out = tally(T), lifts = s.match(/(\d+)\s*\/\s*(\d+)\s*OPEN LIFTS/i), runs = s.match(/(\d+)\s*\/\s*(\d+)\s*OPEN TRAILS/i);
    if (runs) out.runs = { open: +runs[1], total: +runs[2] };
    return { ...out, lifts: lifts ? { open: +lifts[1], total: +lifts[2] } : null,
      snow: { base: num(s, /(\d+)\s*IN\s*CM\s*(?:MID-MOUNTAIN )?BASE/i), h24: num(s, /Last 24 Hour: (\d+)/i), h48: num(s, /Last 48 Hour: (\d+)/i), d7: num(s, /Last 7 Days: (\d+)/i), season: num(s, /Season Total: (\d+)/i) }, reportTime: 'live page', banner: (s.match(/[^\n]*opening this week[^\n]*/i) || [])[0] || '' };
  } finally { await b.close(); }
}

// OnTheSnow: acres, weekly snowfall and what skiers wrote
async function onTheSnow(r) {
  const t = text(await get(`https://www.onthesnow.com/colorado/${r.ots}/skireport`)).replace(/\n/g, ' ');
  return { acres: { open: num(t, /([\d,]+) acres open/), total: num(t, /Skiable terrain ([\d,]+) ?acres/) }, last7: num(t, /Last 7 days (\d+)"/), next7: num(t, /Next 7 days (\d+)"/),
    skiers: [...t.matchAll(/First hand report “(.+?)” ?(.{1,40}?ago)/g)].map(m => `${m[1]} (${m[2].trim()})`) };
}

async function nws(r) {
  const g = JSON.parse(await get('https://api.weather.gov/gridpoints/' + r.grid)).properties;
  const series = k => { const o = {}; for (const v of g[k].values) { const [t, du] = v.validTime.split('/'), m = du.match(/P(?:(\d+)D)?(?:T(\d+)H)?/); const n = (+m[1] || 0) * 24 + (+m[2] || 0); for (let i = 0; i < n; i++) o[+new Date(t) + i * 36e5] = v.value; } return o; };
  const S = Object.fromEntries(['temperature', 'windChill', 'windSpeed', 'windGust', 'skyCover'].map(k => [k, series(k)]));
  const F = c => c == null ? null : Math.round(c * 9 / 5 + 32), mph = k => k == null ? null : Math.round(k / 1.609), hours = [];
  for (const t of Object.keys(S.temperature).map(Number)) { const d = new Date(t), h = +denver(d, { hour: '2-digit', hourCycle: 'h23' }); if (ymd(d) === skiDate && h >= 8 && h <= 16) hours.push({ h, temp: F(S.temperature[t]), chill: F(S.windChill[t]), wind: mph(S.windSpeed[t]), gust: mph(S.windGust[t]), sky: S.skyCover[t] }); }
  const snow = {}; for (const v of g.snowfallAmount.values) { const d = ymd(new Date(v.validTime.split('/')[0])); snow[d] = (snow[d] || 0) + v.value / 25.4; }
  return { issued: g.updateTime, feet: Math.round(g.elevation.value * 3.281 / 100) * 100, hours, snow: Object.entries(snow).map(([d, i]) => ({ d, in: +i.toFixed(1) })) };
}

// Snow water by day since Oct 1, the 30-year normal running five weeks past today, and snow depth
async function snotel() {
  const y = +today.slice(0, 4) - (today.slice(5) < '10-01' ? 1 : 0), start = `${y}-10-01`, ids = [...new Set(ALL.map(r => r.snotel[0]))];
  const load = async (el, from, to) => Object.fromEntries(JSON.parse(await get(`https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data?stationTriplets=${ids}&elements=${el}&duration=DAILY&beginDate=${from}&endDate=${to}&centralTendencyType=MEDIAN`)).map(s => [s.stationTriplet, s.data[0].values]));
  // the feed gives normals only for days that have passed, so read them off last season's calendar
  const [swe, depth, past] = await Promise.all([load('WTEQ', start, today), load('SNWD', addDays(today, -5), today), load('WTEQ', `${y - 1}-10-01`, addDays(today, 35 - 365))]);
  const byDay = (vals, from, key) => { const o = Object.fromEntries((vals || []).map(v => [v.date, v[key]])), out = []; for (let d = from, last = vals?.at(-1)?.date; last && d <= last; d = addDays(d, 1)) out.push(o[d] ?? null); return out; };
  return Object.fromEntries(ids.map(id => { const v = (swe[id] || []).filter(x => x.value != null && x.median).pop();
    return [id, v && { start, date: v.date, swe: v.value, median: v.median, pct: Math.round(100 * v.value / v.median), depth: (depth[id] || []).filter(x => x.value != null).pop()?.value ?? null, season: byDay(swe[id], start, 'value'), normal: byDay(past[id], `${y - 1}-10-01`, 'median') }]; }));
}

async function caic() {
  const base = 'https://avalanche.state.co.us/avid/products/all', q = '?productType=avalancheforecast&includeExpired=true';
  const [fc, areas] = (await Promise.all([get(base + q), get(base + '/area' + q)])).map(JSON.parse);
  const inside = (x, y, p) => { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c; };
  return Object.fromEntries(ALL.map(r => {
    const f = areas.features.find(a => (a.geometry.type === 'Polygon' ? [a.geometry.coordinates] : a.geometry.coordinates).some(p => inside(r.lon, r.lat, p[0])));
    const p = f && fc.find(x => x.areaId === (f.id || f.properties.id)), d = p?.dangerRatings.days[0]; if (!d) return [r.id, null];
    return [r.id, { issued: p.issueDateTime, expires: p.expiryDateTime, above: d.alp, near: d.tln, below: d.btl, problems: p.avalancheProblems.days[0].map(x => ({ type: x.type, likelihood: x.likelihood, where: x.aspectElevations })), summary: text(p.avalancheSummary.days[0]?.content || '') }];
  }));
}

// Slides and field reports near the resorts and tour zones in the last 7 days. Observers' names are left out.
async function reports() {
  const from = addDays(today, -6), out = [], plain = h => text((h || '').replace(/&#62;/g, '>').replace(/&#60;/g, '<')), band = e => /^>/.test(e) ? 'above' : /^</.test(e) ? 'below' : e ? 'near' : '';
  for (let page = 1, more = true; more && page <= 5; page++) {
    const rows = JSON.parse(await get(`https://api.avalanche.state.co.us/api/v2/observation_reports?page=${page}&per=100`));
    more = rows.length === 100 && ymd(new Date(rows.at(-1).observed_at)) >= from;
    for (const o of rows) {
      const date = ymd(new Date(o.observed_at)), { latitude: lat, longitude: lon } = o;
      if (date < from || !(lat > 39.35 && lat < 40.3 && lon > -106.4 && lon < -105.3)) continue;
      const slides = (o.avalanche_observations || []).map(a => ({ date: ymd(new Date(a.observed_at)), size: a.destructive_size || '', aspect: a.aspect || '', band: band(plain(a.elevation)), type: a.type_code || '' }));
      out.push({ date, lat, lon, slide: !!(o.saw_avalanche || o.triggered_avalanche || slides.length), triggered: !!o.triggered_avalanche, caught: !!o.caught_in_avalanche, slides, text: plain([o.area, o.description].filter(Boolean).join(' ')).replace(/\s+/g, ' ').slice(0, 400), url: o.related_report_links?.external_canonical_report || '' });
    }
  }
  return { from, to: today, list: out };
}

// Whether this season's Ikon Base Pass works on the ski day
async function ikonBase() {
  const y = +skiDate.slice(2, 4) - (skiDate.slice(5) < '09-01' ? 1 : 0), p = must(JSON.parse(await get('https://www.ikonpass.com/static/json/access-details.json')).data.find(x => x.product_code === `ikonbase${y}${y + 1}`), 'Base Pass for this season');
  return Object.fromEntries(RESORTS.map(r => { const a = p.access.find(x => x.resorts.some(z => z.name.includes(r.id === 'abasin' ? 'Arapahoe' : r.name))); return [r.id, a && { days: a.days, blackout: a.blackout_dates.some(b => skiDate >= b.from && skiDate <= b.to) }]; }));
}

(async () => {
  const [sn, av, seen, pass, opensnow, wpBlog, alsBlog, ...rest] = await Promise.all([
    attempt('SNOTEL', snotel), attempt('CAIC forecast', caic), attempt('CAIC field reports', reports), attempt('Ikon Base access', ikonBase),
    attempt('OpenSnow', async () => { const t = text(await get('https://opensnow.com/dailysnow/colorado')); return { posted: must(t.match(/Posted[^\n]*/), 'post date')[0], text: must(t.match(/Summary\n([\s\S]*?)(?=\nShort Term Forecast)/), 'summary')[1] }; }),
    attempt('Winter Park lift blog', async () => must(text(await get('https://blog.winterparkresort.com/lift-updates/')).match(/Lift & Resort Updates\n(\w+, [\s\S]*?)(?=\nSearch for)/), 'daily update')[1]),
    attempt("A-Basin Al's blog", async () => must(text(await get('https://www.arapahoebasin.com/als-blog/')).match(/Featured\n([\s\S]*?)(?=\nLoad more posts)/), 'posts')[1].slice(0, 3000)),
    ...RESORTS.map(r => attempt(r.name + ' report', () => r.read(r))), ...RESORTS.map(r => attempt(r.name + ' OnTheSnow', () => onTheSnow(r))), ...ALL.map(r => attempt(r.name + ' NWS', () => nws(r))),
  ]);
  const n = RESORTS.length, shared = r => ({ id: r.id, name: r.name, drive: r.drive, lat: r.lat, lon: r.lon, nws: rest[2 * n + ALL.indexOf(r)], snotel: sn?.[r.snotel[0]] && { station: r.snotel[1], ...sn[r.snotel[0]] }, avy: av?.[r.id] });
  const resorts = RESORTS.map((r, i) => ({ ...shared(r), url: r.url, ...rest[i], ots: rest[n + i], pass: pass?.[r.id] })), tours = TOURS.map(shared);
  fs.writeFileSync(path.join(__dirname, 'facts.json'), JSON.stringify({ generatedAt: now.toISOString(), skiDate, resorts, tours, reports: seen, notes: { opensnow, wpBlog, alsBlog }, problems }));
  for (const r of resorts) {
    const T = r.trails || [], steep = T.filter(t => t.open && /black|double/.test(t.level)), next = T.filter(t => !t.open && (t.groomed || t.hold));
    console.log(`\n${r.name}: runs ${r.runs?.open}/${r.runs?.total}, groomed ${T.filter(t => t.open && t.groomed).length}, lifts ${r.lifts?.open}/${r.lifts?.total}, acres ${r.ots?.acres.open}/${r.ots?.acres.total}, base ${r.snow?.base}, snowpack ${r.snotel?.pct}%, Ikon Base ${!r.pass ? 'unknown' : r.pass.blackout ? 'BLACKED OUT' : 'ok'}`);
    console.log(`  gusts ${r.nws?.hours.map(h => h.gust)}, feels like ${r.nws?.hours.map(h => h.chill)} (8am to 4pm)`);
    console.log(`  steep open (${steep.length}): ${steep.map(t => t.name + (t.level === 'double' ? ' **' : '')).join(', ')}`);
    console.log(`  closed but groomed or on hold: ${next.map(t => `${t.name} (${t.level}${t.hold ? ', hold' : ''})`).join(', ') || 'none'}`);
  }
  for (const t of tours) console.log(`\n${t.name}: danger ${t.avy?.above}/${t.avy?.near}/${t.avy?.below} (above, near, below treeline), snow depth ${t.snotel?.depth} in, snowpack ${t.snotel?.pct}%, gusts ${t.nws?.hours.map(h => h.gust)}`);
  console.log(`\nField reports since ${seen?.from}: ${seen?.list.length}, ${seen?.list.filter(x => x.slide).length} with slides, ${seen?.list.filter(x => x.triggered).length} triggered by people, ${seen?.list.filter(x => x.caught).length} with someone caught`);
  console.log(problems.length ? 'PROBLEMS\n' + problems.join('\n') : 'All sources answered.');
})();
