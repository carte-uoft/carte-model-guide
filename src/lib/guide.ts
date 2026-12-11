import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import YAML from 'yaml';

export type RolloutTarget = 'v1' | 'v2' | 'future';
export type TierCategory = 'local' | 'alliance' | 'api';
export type TaskApproach = 'recommended_pick' | 'side_by_side';
export type VerificationStatus = 'tested' | 'expected_to_work' | 'pending' | 'unavailable';

export interface LocalTierSpecs {
  accelerator: string;
  memory: string;
  host: string;
  stack: string;
  fit: string;
}

export interface TierSpecRow {
  label: string;
  value: string;
}

export interface TierProfile {
  summary: string;
  fits: string;
  does_not_fit: string;
  details: TierSpecRow[];
}

export interface HardwareTier {
  id: string;
  name: string;
  short_name: string;
  category: TierCategory;
  memory_gb: number | null;
  memory_label: string;
  test_hardware: string;
  runtimes: string[];
  target: RolloutTarget;
  clusters?: string[];
  specs?: LocalTierSpecs;
  profile?: TierProfile;
  notes: string;
}

export interface MigSlice {
  specifier: string;
  vram_gb: number;
  rgu: number;
  cpus: number;
  mem_gb: number;
}

export interface ClusterGpu {
  id: string;
  model: string;
  vram_gb: number;
  fp8: boolean;
  per_node: number;
  rgu?: number;
  granularity?: string;
  whole_node_only?: boolean;
  recommended_bundle?: { cpus: number; mem_gb: number };
  mig_supported: boolean;
  mig_slices?: MigSlice[];
  notes?: string;
}

export interface AllianceCluster {
  name: string;
  site: string;
  class: 'general_purpose' | 'large_parallel' | 'paice';
  account_prefix?: string;
  login_host: string;
  robot_host?: string;
  scheduler: string;
  default_stdenv?: string;
  compute_internet: boolean | 'proxy_whitelist' | null;
  max_walltime: string;
  verify_max_walltime?: boolean;
  max_jobs?: number;
  slurm_gpu_flag: string;
  omit_mem_flag?: boolean;
  readonly_home_project?: boolean;
  gpus: ClusterGpu[];
  storage_notes: string;
}

export interface HardwareData {
  schema_version: number;
  last_verified: string;
  verification_note: string;
  tiers: HardwareTier[];
  alliance_clusters: Record<string, AllianceCluster>;
}

export interface ReferenceJob {
  label: string;
  items: number;
  input_tokens_per_item?: number;
  output_tokens_per_item?: number;
  pages_per_item?: number;
}

export interface BenchmarkRef {
  name: string;
  url: string;
}

export interface TaskDef {
  id: string;
  name: string;
  short_name: string;
  job: string;
  approach: TaskApproach;
  target: RolloutTarget;
  reference_job: ReferenceJob;
  benchmarks?: BenchmarkRef[];
  extra_fields?: string[];
  notes?: string;
}

export interface TasksData {
  schema_version: number;
  tasks: TaskDef[];
  deferred_tasks: string[];
}

export interface PickResources {
  memory_needed: string | null;
  min_system_ram?: string | null;
  throughput: string | null;
  tested_input_length: string | null;
  reference_job_estimate: string | null;
  api_pricing?: string | null;
  pricing_checked?: string | null;
}

export interface EmbeddingSpecs {
  dimensions: number | null;
  context_limit: number | null;
  query_prefix: string | null;
  languages: string | null;
}

export interface RunnerUp {
  model_name: string;
  model_id: string;
  licence: string;
  tradeoff: string;
}

export interface Pick {
  task: string;
  tier: string;
  status: VerificationStatus;
  last_checked: string | null;
  model_name: string | null;
  model_id: string | null;
  provider: string | null;
  repo_url: string | null;
  licence: string | null;
  commercial_use: boolean | null;
  quantization: string | null;
  runtime: string | null;
  api_settings?: string | null;
  why: string;
  quirks: string | null;
  smallest_good_tier: string | null;
  resources: PickResources;
  embedding_specs?: EmbeddingSpecs;
  starter_script: string | null;
  runner_up: RunnerUp | null;
}

export interface PicksData {
  schema_version: number;
  stale_after_days: number;
  picks: Pick[];
}

export interface SummarizationOutput {
  tier: string;
  model_name: string;
  model_id: string;
  runtime: string;
  tested_date: string;
  memory_needed: string;
  speed: string;
  reference_job_estimate: string;
  text: string;
}

export interface SummarizationInput {
  id: string;
  title: string;
  category: string;
  source_url: string;
  licence: string;
  approx_tokens: number;
  excerpt: string;
  outputs: SummarizationOutput[];
}

export interface SummarizationData {
  schema_version: number;
  prompt_template: string;
  inputs: SummarizationInput[];
}

export interface CaptioningOutput {
  tier: string;
  model_name: string;
  model_id: string;
  runtime: string;
  tested_date: string;
  memory_needed: string;
  speed: string;
  reference_job_estimate: string;
  text: string;
}

export interface CaptioningInput {
  id: string;
  title: string;
  category: string;
  image_url: string;
  source_url: string;
  licence: string;
  outputs: CaptioningOutput[];
}

export interface CaptioningData {
  schema_version: number;
  prompt_template: string;
  inputs: CaptioningInput[];
}

export interface ChangelogEntry {
  date: string;
  title: string;
  scope: string;
  summary: string;
}

export interface ChangelogData {
  schema_version: number;
  entries: ChangelogEntry[];
}

export interface BenchmarkRow {
  model_name: string;
  model_id: string;
  tier: string;
  is_pick: boolean;
  score: number;
  score_display: string;
  secondary_label?: string;
  cost_or_time: string;
  note?: string;
  dominated_by?: string;
  /** Judgement task only: mean Cohen's κ over categorical datasets (−1…1). */
  kappa?: number;
  /** Judgement task only: mean Spearman's ρ over graded datasets (−1…1). */
  spearman?: number;
  /** Share of answers that parsed to a valid label or rating (0…100). */
  valid_pct?: number;
}

export interface TaskBenchmarkTable {
  benchmark_name: string;
  benchmark_url: string;
  metric_label: string;
  unit_label: string;
  scale_max: number;
  description: string;
  rows: BenchmarkRow[];
}

export interface BenchmarksData {
  schema_version: number;
  measured_date: string;
  tasks: Record<string, TaskBenchmarkTable>;
}

export interface TeachingPick {
  task: string;
  task_name: string;
  model_name: string;
  model_id: string;
  licence: string;
  runtime: string;
  download_size: string;
  ram_needed: string;
  assignment_scale: string;
  assignment_time: string;
  measured_score: string;
  setup_command: string;
  why: string;
  caveat: string;
  repo_url: string;
}

export interface TeachingComparisonRow {
  task_name: string;
  model_name: string;
  score: string;
  speed: string;
  ram: string;
  outcome: string;
}

export interface TeachingData {
  schema_version: number;
  last_checked: string;
  target_hardware: string;
  summary: string;
  instructor_tips: string[];
  picks: TeachingPick[];
  comparisons?: TeachingComparisonRow[];
}

export interface GuideBundle {
  hardware: HardwareData;
  tasks: TasksData;
  picks: PicksData;
  benchmarks: BenchmarksData;
  summarization: SummarizationData;
  captioning: CaptioningData;
  teaching: TeachingData;
  changelog: ChangelogData;
}

const VALID_STATUSES: ReadonlySet<string> = new Set([
  'tested',
  'expected_to_work',
  'pending',
  'unavailable',
]);

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function findRepoRoot(): string {
  const candidates = [
    process.cwd(),
    path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..'),
  ];
  for (const start of candidates) {
    let dir = start;
    while (true) {
      if (fs.existsSync(path.join(dir, 'data', 'hardware.yaml'))) {
        return dir;
      }
      const parent = path.dirname(dir);
      if (parent === dir) break;
      dir = parent;
    }
  }
  return process.cwd();
}

export const REPO_ROOT = findRepoRoot();

function readYaml<T>(relPath: string): T {
  const fullPath = path.join(REPO_ROOT, relPath);
  const raw = fs.readFileSync(fullPath, 'utf8');
  return YAML.parse(raw) as T;
}

export function daysSince(isoDate: string, referenceDate: Date = new Date()): number {
  const parsed = new Date(`${isoDate}T00:00:00Z`);
  const refUtc = Date.UTC(
    referenceDate.getUTCFullYear(),
    referenceDate.getUTCMonth(),
    referenceDate.getUTCDate(),
  );
  return Math.floor((refUtc - parsed.getTime()) / (1000 * 60 * 60 * 24));
}

export function isPickStale(
  pick: Pick,
  staleAfterDays: number,
  referenceDate: Date = new Date(),
): boolean {
  if (pick.status !== 'tested' && pick.status !== 'expected_to_work') return false;
  if (!pick.last_checked) return true;
  return daysSince(pick.last_checked, referenceDate) > staleAfterDays;
}

export function statusLabel(status: VerificationStatus): string {
  switch (status) {
    case 'tested':
      return 'Tested';
    case 'expected_to_work':
      return 'Expected to work';
    case 'pending':
      return 'Pending';
    case 'unavailable':
      return 'Unavailable';
  }
}

export function validateGuideData(bundle: GuideBundle, repoRoot: string = REPO_ROOT): string[] {
  const errors: string[] = [];
  const tierIds = new Set(bundle.hardware.tiers.map((t) => t.id));
  const taskIds = new Set(bundle.tasks.tasks.map((t) => t.id));
  const seenPairs = new Set<string>();

  if (tierIds.size !== bundle.hardware.tiers.length) {
    errors.push('hardware.yaml contains duplicate tier IDs');
  }
  if (taskIds.size !== bundle.tasks.tasks.length) {
    errors.push('tasks.yaml contains duplicate task IDs');
  }
  if (!ISO_DATE_RE.test(bundle.hardware.last_verified)) {
    errors.push(`hardware.yaml last_verified must be YYYY-MM-DD (got "${bundle.hardware.last_verified}")`);
  }

  for (const [idx, pick] of bundle.picks.picks.entries()) {
    const label = `picks[${idx}] (${pick.task} × ${pick.tier})`;
    if (!taskIds.has(pick.task)) {
      errors.push(`${label}: unknown task "${pick.task}"`);
    }
    if (!tierIds.has(pick.tier)) {
      errors.push(`${label}: unknown tier "${pick.tier}"`);
    }
    const pairKey = `${pick.task}:${pick.tier}`;
    if (seenPairs.has(pairKey)) {
      errors.push(`${label}: duplicate task × tier entry`);
    }
    seenPairs.add(pairKey);

    if (!VALID_STATUSES.has(pick.status)) {
      errors.push(`${label}: invalid status "${pick.status}"`);
    }
    if (pick.last_checked !== null && !ISO_DATE_RE.test(pick.last_checked)) {
      errors.push(`${label}: last_checked must be YYYY-MM-DD or null`);
    }
    if (pick.status === 'tested' || pick.status === 'expected_to_work') {
      if (!pick.model_name || !pick.model_id) {
        errors.push(`${label}: active pick requires model_name and model_id`);
      }
      if (!pick.licence) {
        errors.push(`${label}: active pick requires licence`);
      }
      if (!pick.last_checked) {
        errors.push(`${label}: active pick requires last_checked date`);
      }
    }
    if (pick.starter_script) {
      const scriptPath = path.join(repoRoot, pick.starter_script);
      if (!fs.existsSync(scriptPath)) {
        errors.push(`${label}: starter_script "${pick.starter_script}" does not exist`);
      }
    }
  }

  for (const [idx, entry] of bundle.changelog.entries.entries()) {
    if (!ISO_DATE_RE.test(entry.date)) {
      errors.push(`changelog.entries[${idx}]: invalid date "${entry.date}"`);
    }
  }

  if (!ISO_DATE_RE.test(bundle.benchmarks.measured_date)) {
    errors.push(`benchmarks.yaml measured_date must be YYYY-MM-DD`);
  }
  for (const [taskKey, table] of Object.entries(bundle.benchmarks.tasks)) {
    if (!taskIds.has(taskKey)) {
      errors.push(`benchmarks.tasks.${taskKey}: unknown task`);
    }
    for (const [idx, row] of table.rows.entries()) {
      if (!tierIds.has(row.tier)) {
        errors.push(`benchmarks.tasks.${taskKey}.rows[${idx}]: unknown tier "${row.tier}"`);
      }
      for (const field of ['kappa', 'spearman'] as const) {
        const v = row[field];
        if (v !== undefined && !(typeof v === 'number' && v >= -1 && v <= 1)) {
          errors.push(`benchmarks.tasks.${taskKey}.rows[${idx}]: ${field} must be a number in [-1, 1]`);
        }
      }
      if (row.valid_pct !== undefined && !(typeof row.valid_pct === 'number' && row.valid_pct >= 0 && row.valid_pct <= 100)) {
        errors.push(`benchmarks.tasks.${taskKey}.rows[${idx}]: valid_pct must be a number in [0, 100]`);
      }
    }
  }

  for (const [idx, item] of bundle.captioning.inputs.entries()) {
    const imgFile = path.join(repoRoot, 'public', item.image_url.replace(/^\//, ''));
    if (!fs.existsSync(imgFile)) {
      errors.push(`captioning.inputs[${idx}] (${item.id}): image "${item.image_url}" does not exist in public/`);
    }
    for (const [oIdx, out] of item.outputs.entries()) {
      if (!tierIds.has(out.tier)) {
        errors.push(`captioning.inputs[${idx}].outputs[${oIdx}]: unknown tier "${out.tier}"`);
      }
    }
  }

  return errors;
}

export function parseCostOrTime(raw: string): { kind: 'usd' | 'seconds'; value: number } | null {
  const s = raw.trim();
  const usd = s.match(/^\$([\d,.]+)$/);
  if (usd) {
    return { kind: 'usd', value: Number(usd[1].replace(/,/g, '')) };
  }
  const dur = s.match(/^([\d.]+)\s*(s|sec|min|hr|day|days)$/i);
  if (dur) {
    const num = Number(dur[1]);
    const unit = dur[2].toLowerCase();
    const mult =
      unit === 's' || unit === 'sec'
        ? 1
        : unit === 'min'
          ? 60
          : unit === 'hr'
            ? 3600
            : 86400;
    return { kind: 'seconds', value: num * mult };
  }
  return null;
}

/**
 * Exact empirical Pareto dominance:
 * - Same tier: directly measured on the exact same hardware/API tier.
 * - Cross-tier API: anyone calling Frontier API can certainly call Budget API
 *   at the exact measured USD cost.
 * - Local hardware tiers are never extrapolated across GPUs; to check whether a
 *   smaller model beats a larger-tier model, we benchmark it on that higher GPU.
 */
export function canDominateTier(dominatorTier: string, targetTier: string): boolean {
  if (dominatorTier === targetTier) return true;
  if (dominatorTier === 'budget_api' && targetTier === 'frontier_api') return true;
  return false;
}

export function applyEmpiricalParetoDominance(
  benchmarks: BenchmarksData,
  tierMap: Map<string, HardwareTier>,
): void {
  for (const table of Object.values(benchmarks.tasks)) {
    const parsed = table.rows.map((r) => parseCostOrTime(r.cost_or_time));
    for (let i = 0; i < table.rows.length; i++) {
      const target = table.rows[i];
      const targetMetric = parsed[i];
      if (!targetMetric) continue;

      let bestIdx = -1;
      for (let j = 0; j < table.rows.length; j++) {
        if (i === j) continue;
        const cand = table.rows[j];
        const candMetric = parsed[j];
        if (!candMetric || candMetric.kind !== targetMetric.kind) continue;
        if (!canDominateTier(cand.tier, target.tier)) continue;

        const betterOrEqScore = cand.score >= target.score;
        const cheaperOrEq = candMetric.value <= targetMetric.value;
        const strictlyBetter = cand.score > target.score || candMetric.value < targetMetric.value;
        if (betterOrEqScore && cheaperOrEq && strictlyBetter) {
          if (bestIdx === -1) {
            bestIdx = j;
          } else {
            const prev = table.rows[bestIdx];
            const prevMetric = parsed[bestIdx]!;
            if (cand.score > prev.score || (cand.score === prev.score && candMetric.value < prevMetric.value)) {
              bestIdx = j;
            }
          }
        }
      }

      if (bestIdx !== -1) {
        const winner = table.rows[bestIdx];
        if (!target.dominated_by) {
          const tierLabel = tierMap.get(winner.tier)?.short_name ?? winner.tier;
          target.dominated_by =
            winner.tier === target.tier ? winner.model_name : `${winner.model_name} (${tierLabel})`;
        }
      }
    }
  }
}

export function loadGuideData(): GuideBundle {
  const bundle: GuideBundle = {
    hardware: readYaml<HardwareData>('data/hardware.yaml'),
    tasks: readYaml<TasksData>('data/tasks.yaml'),
    picks: readYaml<PicksData>('data/picks.yaml'),
    benchmarks: readYaml<BenchmarksData>('data/benchmarks.yaml'),
    summarization: readYaml<SummarizationData>('data/summarization-examples.yaml'),
    captioning: readYaml<CaptioningData>('data/captioning-examples.yaml'),
    teaching: readYaml<TeachingData>('data/teaching.yaml'),
    changelog: readYaml<ChangelogData>('data/changelog.yaml'),
  };

  const tierMap = new Map(bundle.hardware.tiers.map((t) => [t.id, t]));
  applyEmpiricalParetoDominance(bundle.benchmarks, tierMap);

  const errors = validateGuideData(bundle);
  if (errors.length > 0) {
    throw new Error(`Invalid Carte Model Guide data:\n- ${errors.join('\n- ')}`);
  }

  return bundle;
}

export function buildJsonExport(bundle: GuideBundle, siteUrl: string) {
  const now = new Date();
  const staleDays = bundle.picks.stale_after_days;

  return {
    title: 'Carte Model Guide',
    publisher: 'Centre for Analytics and Artificial Intelligence Engineering (Carte), University of Toronto',
    url: siteUrl,
    generated_at: now.toISOString(),
    stale_after_days: staleDays,
    caveat: 'Test any pick on a small sample of your own data before scaling up.',
    data_residency: {
      note: 'Commercial APIs count as external tools. Running locally or on an Alliance cluster still requires following university and ethics or partner rules for restricted data.',
      uoft_ai_guideline: 'https://security.utoronto.ca/governance/guidelines/use-ai-intelligently/',
      uoft_data_classification: 'https://security.utoronto.ca/governance/standards/data-classification-standard/',
    },
    tiers: bundle.hardware.tiers,
    alliance_clusters: bundle.hardware.alliance_clusters,
    tasks: bundle.tasks.tasks,
    deferred_tasks: bundle.tasks.deferred_tasks,
    picks: bundle.picks.picks.map((pick) => ({
      ...pick,
      status_label: statusLabel(pick.status),
      is_stale: isPickStale(pick, staleDays, now),
    })),
    benchmarks: bundle.benchmarks,
    summarization_examples: bundle.summarization,
    captioning_examples: bundle.captioning,
    teaching_guide: bundle.teaching,
    changelog: bundle.changelog.entries,
  };
}

export function buildPlainTextExport(bundle: GuideBundle, siteUrl: string): string {
  const now = new Date();
  const staleDays = bundle.picks.stale_after_days;
  const tierMap = new Map(bundle.hardware.tiers.map((t) => [t.id, t]));
  const lines: string[] = [];

  lines.push('# Carte Model Guide');
  lines.push('');
  lines.push('Publisher: Centre for Analytics and Artificial Intelligence Engineering (Carte), University of Toronto');
  lines.push(`URL: ${siteUrl}`);
  lines.push(`JSON: ${new URL('recommendations.json', siteUrl.endsWith('/') ? siteUrl : `${siteUrl}/`).href}`);
  lines.push(`Generated: ${now.toISOString().slice(0, 10)}`);
  lines.push('');
  lines.push('Scope: Batch, programmatic research workflows calling AI models from code over your own data.');
  lines.push('Standard caveat: Always test any pick on a small sample of your own data before scaling up.');
  lines.push('');

  lines.push('## Hardware & API Tiers (v1)');
  lines.push('');
  for (const tier of bundle.hardware.tiers.filter((t) => t.target === 'v1')) {
    lines.push(`- ${tier.name} (${tier.memory_label}) — Test hardware: ${tier.test_hardware}`);
  }
  lines.push('');

  for (const task of bundle.tasks.tasks.filter((t) => t.target === 'v1')) {
    lines.push(`## ${task.name}`);
    lines.push(`Job: ${task.job}`);
    lines.push(`Reference workload: ${task.reference_job.label}`);
    lines.push('');

    if (task.approach === 'side_by_side') {
      lines.push(task.notes ?? 'Side-by-side unedited outputs.');
      if (task.id === 'summarization') {
        if (bundle.summarization.inputs.length === 0) {
          lines.push('Status: Side-by-side examples pending v1 extraction model runs.');
        } else {
          for (const item of bundle.summarization.inputs) {
            lines.push(`- Input: ${item.title} (${item.category}, ${item.licence}, ${item.approx_tokens} tokens)`);
          }
        }
      } else if (task.id === 'image_captioning') {
        if (bundle.captioning.inputs.length === 0) {
          lines.push('Status: Side-by-side image examples pending runs.');
        } else {
          for (const item of bundle.captioning.inputs) {
            lines.push(`- Image: ${item.title} (${item.category}, ${item.licence}, ${item.outputs.length} tiers)`);
          }
        }
      }
      lines.push('');
      continue;
    }

    const benchTable = bundle.benchmarks.tasks[task.id];
    if (benchTable && benchTable.rows.length > 0) {
      lines.push(`Relative performance (${benchTable.benchmark_name}, ${benchTable.metric_label}, ${benchTable.unit_label}):`);
      for (const row of benchTable.rows) {
        const tierName = tierMap.get(row.tier)?.short_name ?? row.tier;
        const pickMark = row.is_pick ? ' [Pick]' : '';
        const domMark = row.dominated_by ? ` [outperformed by ${row.dominated_by}]` : '';
        const extra = row.note ? ` (${row.note})` : '';
        lines.push(`- ${row.model_name} [${tierName}]${pickMark}${domMark}: ${row.score_display} · ${row.cost_or_time}${extra}`);
      }
      lines.push('');
    }

    const taskPicks = bundle.picks.picks.filter((p) => p.task === task.id);
    for (const pick of taskPicks) {
      const tier = tierMap.get(pick.tier);
      const staleTag = isPickStale(pick, staleDays, now) ? ' [STALE]' : '';
      const modelDisplay = pick.model_name
        ? `${pick.model_name} (${pick.model_id})`
        : 'Pending v1 selection & smoke test';
      lines.push(`### ${tier?.name ?? pick.tier}: ${modelDisplay}`);
      lines.push(`- Status: ${statusLabel(pick.status)}${staleTag}${pick.last_checked ? ` (checked ${pick.last_checked})` : ''}`);
      if (pick.licence) lines.push(`- Licence: ${pick.licence}`);
      if (pick.runtime) lines.push(`- Runtime: ${pick.runtime}${pick.quantization ? ` (${pick.quantization})` : ''}`);
      if (pick.resources.memory_needed) lines.push(`- Memory: ${pick.resources.memory_needed}`);
      if (pick.resources.throughput) lines.push(`- Throughput: ${pick.resources.throughput}`);
      if (pick.resources.reference_job_estimate) lines.push(`- Reference job estimate: ${pick.resources.reference_job_estimate}`);
      if (pick.starter_script) lines.push(`- Starter script: ${pick.starter_script}`);
      lines.push(`- Notes: ${pick.why}`);
      if (pick.quirks) lines.push(`- Quirks: ${pick.quirks}`);
      lines.push('');
    }
  }

  lines.push('## Data Residency & Policy');
  lines.push('- U of T InfoSec: Use artificial intelligence intelligently — https://security.utoronto.ca/governance/guidelines/use-ai-intelligently/');
  lines.push('- U of T InfoSec: Data Classification Standard — https://security.utoronto.ca/governance/standards/data-classification-standard/');
  lines.push('- Commercial APIs count as external tools; local and Alliance runs still require following university, ethics, and partner rules.');
  lines.push('');

  lines.push('## Changelog');
  for (const entry of bundle.changelog.entries) {
    lines.push(`- ${entry.date} — ${entry.title}: ${entry.summary}`);
  }
  lines.push('');

  return lines.join('\n');
}
