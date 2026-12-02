// Released CLI composition: ref:DEC-build-artifacts. Keep review status separate.
//
// Exit codes: 0 all passed; 2 executable checks passed and Canon review is
// pending; 1 anything else. Every exit writes artifacts/verification-summary.json
// with an `outcome` naming which of these happened, so the causes of exit 1
// (compile, definitions, generation, tests, Canon crash, unexpected Canon
// status) are reported apart.
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { lawspecNode } from './tooling.mjs';
const root = fileURLToPath(new URL('..', import.meta.url));
const cli = resolve(root, 'node_modules/lawspec/bin/lawspec.mjs');
const canonCli = resolve(root, 'node_modules/ricestax/bin/ricestax.mjs');
// Canon may run under a different Node than LawSpec: the pinned Canon CLI
// segfaults under Node 22 in Linux. TENSORLOOM_CANON_NODE names that Node.
const canonNode = process.env.TENSORLOOM_CANON_NODE || process.execPath;
// LawSpec runs under the Node TENSORLOOM_LAWSPEC_NODE names (see tooling.mjs).
const summary = { outcome: 'not-finished', lawspec: {}, components: {}, canon: { status: 'not-run' } };
const freshness = process.argv.includes('--cached') ? [] : ['--fresh'];
mkdirSync(resolve(root, 'artifacts'), { recursive: true });

function finish(outcome, code, message) {
  summary.outcome = outcome;
  writeFileSync(resolve(root, 'artifacts/verification-summary.json'), JSON.stringify(summary, null, 2) + '\n');
  if (message) (code === 1 ? console.error : console.log)(message);
  console.log(`verify outcome: ${outcome} (exit ${code})`);
  process.exit(code);
}

function spawn(label, executable, args, options = {}) {
  console.log(label);
  const result = spawnSync(executable, args, {
    cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe'], ...options,
  });
  const extension = args.includes('--json') ? 'json' : 'log';
  writeFileSync(resolve(root, `artifacts/${label}.${extension}`), result.stdout || '');
  writeFileSync(resolve(root, `artifacts/${label}.stderr.log`), result.stderr || '');
  return result;
}

function echo(result) {
  process.stderr.write(result.stdout || '');
  process.stderr.write(result.stderr || String(result.error || result.signal || ''));
}

// Exit status of a crashed child: a signal, a spawn error, or a shell-style
// 128+N status.
function crashed(result) {
  return Boolean(result.error || result.signal || result.status === null || result.status >= 128);
}

function describe(result) {
  return result.signal ? `signal ${result.signal}` : result.error ? String(result.error) : `exit ${result.status}`;
}

// LawSpec reports each executed case under <component>/.lawspec/reports: the
// Elixir runner as JSON lines, the Python runner as JUnit XML. Count the newest
// report of the component (the run just made).
function caseCounts(componentRoot, target) {
  const base = resolve(root, componentRoot, '.lawspec/reports', target);
  if (!existsSync(base)) return null;
  const files = [];
  for (const dir of readdirSync(base)) {
    const path = join(base, dir);
    if (!statSync(path).isDirectory()) continue;
    for (const name of readdirSync(path)) {
      if (name.endsWith('.jsonl') || name.endsWith('.xml')) files.push(join(path, name));
    }
  }
  if (files.length === 0) return null;
  const newest = files.sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs)[0];
  const text = readFileSync(newest, 'utf8');
  const counts = { total: 0, passed: 0, failed: 0, skipped: 0 };
  if (newest.endsWith('.jsonl')) {
    for (const line of text.split('\n')) {
      if (!line.trim()) continue;
      const record = JSON.parse(line);
      if (record.event !== 'test') continue;
      counts.total += 1;
      if (record.status === 'passed') counts.passed += 1;
      else if (record.status === 'skipped') counts.skipped += 1;
      else counts.failed += 1;
    }
  } else {
    for (const match of text.matchAll(/<testcase\b[^>]*?(\/>|>([\s\S]*?)<\/testcase>)/g)) {
      counts.total += 1;
      const body = match[2] || '';
      if (/<(failure|error)\b/.test(body)) counts.failed += 1;
      else if (/<skipped\b/.test(body)) counts.skipped += 1;
      else counts.passed += 1;
    }
  }
  counts.report = newest.slice(root.length).replace(/^\//, '');
  return counts;
}

// Python calls Elixir through `mix run --no-compile`; compile first so the
// suite never tests a stale build.
const compile = spawn('elixir-compile', 'mix', ['compile']);
if (compile.error || compile.signal || compile.status !== 0) {
  echo(compile);
  finish('compile-failed', 1, `mix compile failed (${describe(compile)}).`);
}

const lawspecNodeVersion = spawnSync(lawspecNode, ['--version'], { encoding: 'utf8' }).stdout?.trim() || 'unknown';
summary.lawspec.node = lawspecNodeVersion;
console.log(`LawSpec runs under Node ${lawspecNodeVersion}`);

for (const [component, config, target, componentRoot] of [
  ['elixir', 'lawspec.edn', 'elixir', '.'],
  ['pytorch', 'python/lawspec.edn', 'python', 'python'],
]) {
  const entry = { definitions: 'not-run', native: 'not-run' };
  summary.components[component] = entry;
  const definitions = spawn(`${component}-definitions`, lawspecNode, [cli, 'check', '--config', config, '--json']);
  if (definitions.error || definitions.signal || definitions.status !== 0) {
    entry.definitions = 'failed';
    echo(definitions);
    finish('definitions-failed', 1, `${component}: LawSpec definitions failed (${describe(definitions)}).`);
  }
  entry.definitions = 'passed';
  const generation = spawn(`${component}-generation`, lawspecNode, [cli, 'generate', '--config', config, '--target', target]);
  if (generation.error || generation.signal || generation.status !== 0) {
    echo(generation);
    finish('generation-failed', 1, `${component}: LawSpec generation failed (${describe(generation)}).`);
  }
  const native = spawn(`${component}-native`, lawspecNode, [cli, 'test', '--config', config, '--target', target, ...freshness, '--json']);
  let results = null;
  try { results = JSON.parse(native.stdout); } catch { results = null; }
  entry.results = results;
  // A failed run can leave a partial report; never let counting it stop the
  // failure from being recorded.
  try { entry.cases = caseCounts(componentRoot, target); } catch (error) {
    entry.cases = { error: `case report unreadable: ${error.message}` };
  }
  if (native.error || native.signal || native.status !== 0 || !Array.isArray(results) || !results.every(test => test.ok)) {
    entry.native = 'failed';
    echo(native);
    finish('tests-failed', 1, `${component}: LawSpec native execution failed (${describe(native)}).`);
  }
  entry.native = 'passed';
  const counts = entry.cases ? ` (${entry.cases.total} cases)` : '';
  console.log(`${component}: LawSpec native execution passed${counts}`);
}

// LawSpec 0.31.0 has no project status/validate verbs. Use released Canon
// interfaces directly rather than depending on an unpublished development CLI.
// Run both commands even if the first crashes, so each is reported.
const canonNodeVersion = spawnSync(canonNode, ['--version'], { encoding: 'utf8' }).stdout?.trim() || 'unknown';
console.log(`Canon runs under Node ${canonNodeVersion}`);
const review = spawn('canon-review', canonNode, [canonCli, 'canon', 'vet']);
const canon = spawn('canon-validation', canonNode, [canonCli, 'canon', 'check']);
summary.canon = {
  status: 'not-run',
  node: canonNodeVersion,
  exitCode: canon.status,
  signal: canon.signal,
  reviewExitCode: review.status,
  reviewSignal: review.signal,
  reviewReport: 'artifacts/canon-review.log',
  validationReport: 'artifacts/canon-validation.log',
};
const canonCrashes = [['canon vet', review], ['canon check', canon]].filter(([, result]) => crashed(result));
if (canonCrashes.length > 0) {
  summary.canon.status = 'crashed';
  for (const [, result] of canonCrashes) echo(result);
  finish('canon-crashed', 1,
    `Canon did not run cleanly: ${canonCrashes.map(([name, result]) => `${name} (${describe(result)})`).join(', ')}. ` +
    'LawSpec passed; Canon was not run.');
}
const unexpected = [['canon vet', review], ['canon check', canon]].filter(([, result]) => result.status !== 0 && result.status !== 1);
if (unexpected.length > 0) {
  summary.canon.status = 'unexpected-status';
  for (const [, result] of unexpected) echo(result);
  finish('canon-unexpected-status', 1,
    `Canon returned an unexpected status: ${unexpected.map(([name, result]) => `${name} (${describe(result)})`).join(', ')}.`);
}
if (canon.status !== 0 || review.status !== 0) {
  summary.canon.status = 'nonpassing';
  finish('canon-review-pending', 2,
    'Executable checks passed. Canon validation remains nonpassing; see artifacts/canon-review.log and artifacts/canon-validation.log for pending review and any findings.');
}
summary.canon.status = 'passed';
finish('passed', 0, 'Both LawSpec components and Canon validation passed.');
