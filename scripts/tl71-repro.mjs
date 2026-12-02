// TL-71 reproduction harness. Launches the LawSpec CLI exactly as
// scripts/verify.mjs does (spawnSync, piped stdio) and appends one JSON line
// per command to the log.
//
// usage: node repro.mjs <log> <node-binary> <mode> <rounds> <cache> [components]
//   mode:  check | seq   (seq = check, generate, test --fresh, as verify)
//   cache: warm | cold   (cold removes both .lawspec/cache dirs before each round)
//   REPRO_NODE_ARGS: extra node/V8 flags placed before the CLI path
//   components: comma list of elixir,pytorch (default both)
import { appendFileSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const [log, nodeBin, mode, roundsArg, cache, comps = 'elixir,pytorch'] = process.argv.slice(2);
const root = process.cwd();
const cli = `${root}/node_modules/lawspec/bin/lawspec.mjs`;
const components = {
  elixir: ['lawspec.edn', 'elixir'],
  pytorch: ['python/lawspec.edn', 'python'],
};
const extra = (process.env.REPRO_NODE_ARGS || '').split(' ').filter(Boolean);
const nodeVersion = spawnSync(nodeBin, ['--version'], { encoding: 'utf8' }).stdout.trim();

function run(round, component, step, args) {
  const t0 = Date.now();
  const r = spawnSync(nodeBin, [...extra, cli, ...args], {
    cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'],
  });
  const rec = {
    node: nodeVersion, flags: extra.join(' '), mode, cache, round, component, step,
    status: r.status, signal: r.signal, error: r.error ? String(r.error) : null,
    ms: Date.now() - t0, stdoutBytes: (r.stdout || '').length, stderrTail: (r.stderr || '').slice(-200),
  };
  appendFileSync(log, JSON.stringify(rec) + '\n');
  return rec;
}

for (let round = 1; round <= Number(roundsArg); round++) {
  if (cache === 'cold') {
    rmSync(`${root}/.lawspec/cache`, { recursive: true, force: true });
    rmSync(`${root}/python/.lawspec/cache`, { recursive: true, force: true });
  }
  for (const name of comps.split(',')) {
    const [config, target] = components[name];
    const c = run(round, name, 'check', ['check', '--config', config, '--json']);
    if (mode !== 'seq' || c.status !== 0) continue;
    const g = run(round, name, 'generate', ['generate', '--config', config, '--target', target]);
    if (g.status !== 0) continue;
    run(round, name, 'test', ['test', '--config', config, '--target', target, '--fresh', '--json']);
  }
}
