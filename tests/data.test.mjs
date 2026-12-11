import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import {
  buildJsonExport,
  buildPlainTextExport,
  isPickStale,
  loadGuideData,
  validateGuideData,
} from '../src/lib/guide.ts';

test('guide YAML files load and pass schema validation', () => {
  const guide = loadGuideData();
  assert.deepEqual(validateGuideData(guide), []);
  assert.ok(guide.hardware.tiers.length >= 6);
  assert.ok(guide.hardware.alliance_clusters.nibi);
  assert.equal(guide.hardware.alliance_clusters.nibi.slurm_gpu_flag, '--gpus-per-node');
});

test('all v1 recommended_pick tasks cover all v1 tiers', () => {
  const guide = loadGuideData();
  const v1Tiers = guide.hardware.tiers.filter((t) => t.target === 'v1').map((t) => t.id);
  const v1PickTasks = guide.tasks.tasks
    .filter((t) => t.target === 'v1' && t.approach === 'recommended_pick')
    .map((t) => t.id);

  const pairs = new Set(guide.picks.picks.map((p) => `${p.task}:${p.tier}`));
  for (const task of v1PickTasks) {
    for (const tier of v1Tiers) {
      assert.ok(pairs.has(`${task}:${tier}`), `Missing pick entry for ${task} × ${tier}`);
    }
  }
});

test('staleness detection flags picks older than stale_after_days', () => {
  const ref = new Date('2026-12-10T00:00:00Z');
  const base = {
    task: 'embeddings',
    tier: 'single_h100',
    status: 'tested',
    last_checked: '2026-11-20',
    model_name: 'Example',
    model_id: 'org/example',
    provider: null,
    repo_url: null,
    licence: 'Apache-2.0',
    commercial_use: true,
    quantization: null,
    runtime: 'vllm',
    why: 'Test',
    quirks: null,
    smallest_good_tier: null,
    resources: {
      memory_needed: '4 GB',
      throughput: '100/s',
      tested_input_length: '500 tok',
      reference_job_estimate: '5 min',
    },
    starter_script: null,
    runner_up: null,
  };

  assert.equal(isPickStale(base, 60, ref), false);
  assert.equal(isPickStale({ ...base, last_checked: '2026-09-01' }, 60, ref), true);
  assert.equal(isPickStale({ ...base, status: 'pending', last_checked: null }, 60, ref), false);
});

test('no recommended pick is Pareto-dominated in benchmarks', () => {
  const guide = loadGuideData();
  for (const [taskId, table] of Object.entries(guide.benchmarks.tasks)) {
    for (const row of table.rows) {
      if (row.is_pick) {
        assert.equal(
          row.dominated_by,
          undefined,
          `Recommended pick ${row.model_name} (${taskId} × ${row.tier}) is Pareto-dominated by ${row.dominated_by}`,
        );
      }
    }
  }
});

test('JSON and plain-text exports render cleanly', () => {
  const guide = loadGuideData();
  const siteUrl = 'https://carte-uoft.github.io/carte-model-guide/';

  const json = buildJsonExport(guide, siteUrl);
  assert.equal(json.title, 'Carte Model Guide');
  assert.equal(json.picks.length, guide.picks.picks.length);
  assert.equal(json.captioning_examples.inputs.length, guide.captioning.inputs.length);
  assert.ok(json.teaching_guide.picks.length >= 6);
  for (const script of [
    'scripts/teaching/setup_macos_linux.sh',
    'scripts/teaching/setup_windows.ps1',
    'scripts/teaching/classroom_demo.py',
  ]) {
    assert.ok(fs.existsSync(script), `Missing teaching setup script: ${script}`);
  }

  const txt = buildPlainTextExport(guide, siteUrl);
  assert.match(txt, /# Carte Model Guide/);
  assert.match(txt, /Embeddings & retrieval/);
  assert.match(txt, /Image embeddings/);
  assert.match(txt, /Information extraction/);
  assert.match(txt, /Classification & labelling/);
  assert.match(txt, /Document parsing/);
  assert.match(txt, /Image captioning/);
  assert.match(txt, /security\.utoronto\.ca/);
});
