from collections import defaultdict
from .decision_variation import Work
from .online_variation import FrontSampler


def weak_count(size, dag):
    """Contracting SCCs leaves the number of weak components unchanged."""
    parent = list(range(size))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    count = size
    for u, v in dag:
        a, b = root(u), root(v)
        if a != b:
            parent[a] = b
            count -= 1
    return count


def directed_only(mask, dag):
    # A feasible mask is expressible by the old crossover iff both ends
    # of every edge have equal bits, i.e. every WCC is monochromatic.
    return any(((mask >> u) ^ (mask >> v)) & 1 for u, v in dag)


def diagnostics(work, scores, reference):
    """Match selected masks to committed children in pymoo's flattened order."""
    batches = defaultdict(list)
    for event in work.events:
        if event.get('kind') == 'ddc' and event['status'] == 'selected':
            batches[event['batch']].append(event)
    offset = chosen = special = feasible = extra = scc = wcc = 0
    elapsed = before = after = extra_before = extra_after = 0.
    diagnostic = FrontSampler(Work(), reference)
    for batch, count in sorted(work.committed.items()):
        rows = [r for r in batches[batch] if r['child_index'] < count]
        if rows:
            diagnostic.update(work.parent_scores[batch])
            pre = diagnostic.gains([r['selected_f'] for r in rows])
            post = diagnostic.gains(scores[[offset + r['child_index'] for r in rows]])
            before += float(pre.sum())
            after += float(post.sum())
            for i, row in enumerate(rows):
                dag = row['dag']
                chosen += 1
                scc += row['groups']
                wcc += weak_count(row['groups'], dag)
                elapsed += row['proposal_elapsed_s']
                feasible += len(row['feasible_masks'])
                if dag:
                    extra += sum(directed_only(m, dag) for m in row['feasible_masks'])
                    if directed_only(row['selected_mask'], dag):
                        special += 1
                        extra_before += float(pre[i])
                        extra_after += float(post[i])
        offset += count
    if offset != len(scores) or not (0 < chosen <= feasible and special <= extra and wcc <= scc):
        raise AssertionError('Inconsistent DCC diagnostics')
    return dict(selected=chosen, directed_only_selected=special, feasible_masks=feasible,
                directed_only_feasible=extra, mean_wcc=wcc/chosen, mean_scc=scc/chosen,
                directed_only_feasible_rate=extra/feasible, directed_only_selection_rate=special/chosen,
                mean_proposal_ms=1000*elapsed/chosen, mean_hv_before=before/chosen,
                mean_hv_after=after/chosen, directed_only_hv_before=extra_before/special if special else None,
                directed_only_hv_after=extra_after/special if special else None)
