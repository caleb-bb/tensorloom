import { components, lawspec, lawspecNode, run } from './tooling.mjs';
for (const [, config, target] of components) {
  run(lawspecNode, [lawspec, 'generate', '--config', config, '--target', target]);
}
