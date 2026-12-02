"""Episode records, task success rates, and query-weighted inference latency."""
import csv
from pathlib import Path
from ..config import write_json


def aggregate(records):
    queries = [q for e in records for q in e['queries']]
    n, calls = len(records), len(queries)
    return dict(episodes=n, successes=sum(int(e['success']) for e in records),
                sr=sum(int(e['success']) for e in records)/n if n else None,
                queries=calls,
                solver_ms=sum(q['solver_ms'] for q in queries)/calls if calls else None,
                policy_ms=sum(q['policy_ms'] for q in queries)/calls if calls else None,
                mean_nfe=sum(q['nfe'] for q in queries)/calls if calls else None)


def summarize(output, tasks, episodes, records):
    rows = [dict(task=t, **aggregate([r for r in records if r['task']==t])) for t in tasks]
    total = aggregate(records)
    completed = sum(r['episodes']==episodes for r in rows)
    active = [r['sr'] for r in rows if r['episodes']]
    result = dict(complete=completed==len(tasks), completed_tasks=completed, expected_tasks=len(tasks),
                  expected_episodes=len(tasks)*episodes, overall=total,
                  task_macro_sr=sum(active)/len(active) if active else None,
                  tasks=rows, latency_weighting='all measured policy queries, including failed episodes')
    write_json(Path(output)/'summary.json', result)
    with (Path(output)/'per_task.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines=['# Efficient-WAM + DASH on RoboTwin', '',
           f'Completed tasks: {completed}/{len(tasks)}',
           f'Episodes: {total["episodes"]}/{len(tasks)*episodes}',
           f'Successes: {total["successes"]}', f'Overall SR: {total["sr"]}',
           f'Task-macro SR (observed tasks): {result["task_macro_sr"]}',
           f'Mean solver latency: {total["solver_ms"]} ms/query',
           f'Mean policy latency: {total["policy_ms"]} ms/query', '',
           'Solver includes condition broadcast, state copies, model evaluations, updates, scoring and communication.',
           'Policy additionally includes preprocessing, condition encoding, noise initialization and action return.',
           'Both exclude simulator rendering/execution, file I/O, model loading, calibration and startup warmup.',
           'Text features are reused only while the instruction is unchanged, if enabled in the saved configuration.',
           'Partial summaries describe completed episodes only; they are not final benchmark results.']
    (Path(output)/'summary.md').write_text('\n'.join(lines)+'\n')
    return result
