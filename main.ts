// Undervisited Radar — breakout forecaster.
//
// Reads one Roblox game snapshot (JSON) and writes a ranked shortlist of at
// most 10 eligible game ids (visits < 25,000) most likely to pass 100,000
// total visits within the 30 days after the snapshot.
//
// How it works (fitted on the 12 public practice snapshots):
//   1. Classify the week from platform-wide drift: the median last-3-days /
//      first-3-days ratio of established games (visits >= 25,000) and the
//      total daily-visits ratio day-14 / day-1. Dead weeks (both signals low)
//      get an empty list; viral weeks get up to 10 picks, normal weeks up to
//      6, quiet weeks up to 3.
//   2. Score each eligible game by its estimated probability of breaking out:
//      - steady growers: log-normal model of the 30-day visits, fitted by
//        regression on the practice set. The fitted level at the last day,
//        the 14-day log-slope, recent acceleration (7-day slope minus 14-day
//        slope), favorites share and session length all raise the projection;
//        viral/normal weeks raise it further. P = Phi((mu - ln(need)) / 0.62).
//      - new launches (<= 8 days of history): an empirical breakout rate by
//        launch level (peaks around 800-1500 visits/day, ~zero above 1500:
//        big flat launches decay) scaled by week type, with a bounded tilt
//        for session length, favorites share, youth and rising recent days.
//      - one-day spikers (a single day far above the rest): they fade, and
//        none of the 210 spikers in the practice set broke out, so P ~ 0.
//      - flat games: only a rare post-snapshot explosion can carry them, so
//        they get the week's small explosion probability.
//   3. Rank by P descending (ties broken by id, for determinism), keep picks
//      with P >= 0.13, capped by week type.
//
// Fully deterministic: no randomness, no network, no clock, no environment
// reads. Input is read from argv[2] (or the single *.in file under /input),
// output is written to argv[3] (or /output/<id>.out).

import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// ---- small numeric helpers -------------------------------------------------

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Log-linear fit of log(v) against day index over the nonzero days.
// Returns [slope, intercept] or null when fewer than 3 nonzero days.
function loglin(d: number[]): [number, number] | null {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) {
      xs.push(i);
      ys.push(Math.log(d[i]));
    }
  }
  if (xs.length < 3) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let den = 0;
  let num = 0;
  for (let i = 0; i < xs.length; i++) {
    den += (xs[i] - mx) * (xs[i] - mx);
    num += (xs[i] - mx) * (ys[i] - my);
  }
  if (den <= 0) return null;
  const slope = num / den;
  return [slope, my - slope * mx];
}

// Standard normal CDF via the Abramowitz-Stegun erf approximation.
function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) *
      t +
      0.254829592) *
      t *
      Math.exp(-ax * ax);
  return s * y;
}

function phi(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

// ---- per-game features -----------------------------------------------------

type Feats = {
  id: string;
  visits: number;
  fav: number;
  sess: number;
  age: number;
  nz: number;
  n: number;
  m3: number;
  med: number;
  spike: number;
  s14: number;
  s7: number;
  fit14: [number, number] | null;
  need: number;
};

function gameFeats(g: Game): Feats {
  const d = g.daily_visits;
  const n = d.length;
  const nzvals = d.filter((v) => v > 0);
  const nz = nzvals.length;
  const m3 = (d[n - 3] + d[n - 2] + d[n - 1]) / 3;
  const med = median(nzvals);
  const rest = [...d].sort((a, b) => a - b).slice(0, n - 1);
  const spike = Math.max(...d) / Math.max(1, median(rest));
  const fit14 = loglin(d);
  const fit7 = loglin(d.slice(-7));
  return {
    id: g.id,
    visits: g.visits,
    fav: g.favorites / Math.max(1, g.visits),
    sess: g.avg_session_min,
    age: g.days_since_release,
    nz,
    n,
    m3,
    med,
    spike,
    s14: fit14 ? fit14[0] : 0,
    s7: fit7 ? fit7[0] : 0,
    fit14,
    need: 100000 - g.visits,
  };
}

// ---- week classification ---------------------------------------------------

function weekFeats(games: Game[]): { drift: number; daytot: number } {
  const ratios: number[] = [];
  for (const g of games) {
    if (g.visits < 25000) continue;
    const d = g.daily_visits;
    const a = d[0] + d[1] + d[2];
    const b = d[d.length - 3] + d[d.length - 2] + d[d.length - 1];
    if (a > 0) ratios.push(b / a);
  }
  const drift = ratios.length > 0 ? median(ratios) : 1.0;
  let t0 = 0;
  let t1 = 0;
  for (const g of games) {
    t0 += g.daily_visits[0];
    t1 += g.daily_visits[g.daily_visits.length - 1];
  }
  return { drift, daytot: t0 > 0 ? t1 / t0 : 1.0 };
}

// ---- launch model ----------------------------------------------------------

// Empirical breakout rate of new launches by launch level (median nonzero
// daily visits): peaks around 800-1500/day, ~zero above 1500 (big flat
// launches decay), scaled by week type.
const LAUNCH_WEEK: Record<string, number> = { quiet: 0.5, normal: 1.0, viral: 1.7 };

function launchBaseP(base: number, week: string): number {
  const lb = Math.log(Math.max(1, base));
  let f: number;
  if (lb < 5.7) f = 0.03;
  else if (lb < 6.9) f = 0.03 + (0.15 - 0.03) * ((lb - 5.7) / 1.2);
  else if (lb < 7.3) f = 0.15;
  else if (lb < 7.4) f = 0.15 + (0.005 - 0.15) * ((lb - 7.3) / 0.1);
  else f = 0.005;
  return f * (LAUNCH_WEEK[week] ?? 1.0);
}

function launchP(f: Feats, week: string): number {
  const p = launchBaseP(f.med, week);
  // Bounded staying-power / youth / rising tilt: breaks ties between launches
  // without distorting the calibrated base rate.
  const sf = 0.8 + 0.4 * Math.min(1, f.sess / 25);
  const ff = 0.8 + 0.4 * Math.min(1, f.fav / 0.1);
  const af = f.age <= 2 ? 1.2 : f.age >= 6 ? 0.9 : 1.0;
  const gf = f.s7 > 0.01 ? 1.2 : f.s7 < -0.05 ? 0.8 : 1.0;
  const tilt = Math.max(0.5, Math.min(2.0, sf * ff * af * gf));
  return Math.min(0.6, Math.max(0.002, p * tilt));
}

// ---- main forecast ---------------------------------------------------------

const P_EXPLODE: Record<string, number> = { quiet: 0.003, normal: 0.007, viral: 0.027 };

function forecast(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games;
  const { drift, daytot } = weekFeats(games);

  let week: string;
  let cap: number;
  if (drift < 0.84 && daytot < 1.08) {
    week = "none";
    cap = 0;
  } else if (drift >= 1.15 || daytot >= 1.7) {
    week = "viral";
    cap = 10;
  } else if (drift < 1.0) {
    week = "quiet";
    cap = 3;
  } else {
    week = "normal";
    cap = 6;
  }
  if (week === "none") return [];

  const wk = week;
  const viral = wk === "viral" ? 1 : 0;
  const normal = wk === "normal" ? 1 : 0;

  const scored: { p: number; id: string }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const f = gameFeats(g);
    if (f.nz === 0) continue;
    const need = f.need;
    let p: number;
    if (f.nz <= 8 && f.age <= 8) {
      // New launch: a few days of history, outcome is mostly week-driven.
      p = launchP(f, wk);
    } else if (f.spike > 9) {
      // One-day spike that fades: 0 of 210 spikers in the practice set broke out.
      p = 0.002;
    } else if (f.s14 < 0.03) {
      // Flat game: only a rare post-snapshot explosion can carry it.
      p = (P_EXPLODE[wk] ?? 0.003) * phi((Math.log(150000) - Math.log(need)) / 0.5);
    } else {
      // Steady grower: log-normal model of 30-day visits, fitted by OLS on
      // the practice set (R^2 0.88, residual sd 0.62).
      const base = f.fit14
        ? Math.exp(f.fit14[1] + f.fit14[0] * (f.n - 1))
        : f.m3;
      const mu =
        2.97 +
        1.115 * Math.log(Math.max(1, base)) +
        6.109 * f.s14 +
        2.249 * (f.s7 - f.s14) +
        0.376 * viral +
        0.195 * normal -
        0.106 * Math.log(Math.max(1, f.visits)) +
        4.459 * f.fav +
        0.016 * f.sess;
      p = phi((mu - Math.log(need)) / 0.62);
    }
    scored.push({ p, id: f.id });
  }

  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
  const picks: string[] = [];
  for (const s of scored) {
    if (s.p < 0.13) break;
    picks.push(s.id);
    if (picks.length >= cap) break;
  }
  return picks;
}

// ---- file I/O --------------------------------------------------------------

// Input: argv[2] when given, else the single *.in file under /input.
// Output: argv[3] when given, else /output/<id>.out for that input's id.
function main(): void {
  let inputPath = process.argv[2] ?? "";
  let outputPath = process.argv[3] ?? "";
  if (!inputPath) {
    let files: string[] = [];
    try {
      files = fs
        .readdirSync("/input")
        .filter((f) => f.endsWith(".in"))
        .sort();
    } catch {
      files = [];
    }
    if (files.length === 0) {
      // Fallback: read the snapshot from stdin (closed by the grader, so this
      // only runs when invoked by hand).
      const text = fs.readFileSync(0, "utf-8");
      const ranked = forecast(JSON.parse(text));
      process.stdout.write(JSON.stringify({ ranked }) + "\n");
      return;
    }
    inputPath = path.join("/input", files[0]);
  }
  if (!outputPath) {
    const id = path.basename(inputPath).replace(/\.in$/, "");
    outputPath = path.join("/output", `${id}.out`);
  }
  const snapshot = JSON.parse(fs.readFileSync(inputPath, "utf-8"));
  const ranked = forecast(snapshot);
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, JSON.stringify({ ranked }) + "\n", "utf-8");
}

main();
