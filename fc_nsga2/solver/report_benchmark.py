from .io import read_json, sha256


def completed_attempt(output, job):
    root = output/'runs'/job['id']
    done = []
    for folder in sorted(root.glob('attempt_*')):
        if (folder/'COMPLETE.json').exists():
            marker = read_json(folder/'COMPLETE.json')
            if marker['job'] != job:
                raise ValueError('Completed job metadata mismatch')
            for name, digest in marker['sha256'].items():
                if sha256(folder/name) != digest:
                    raise ValueError(f'Completed artifact changed: {folder/name}')
            done.append(folder)
    if len(done) > 1:
        raise ValueError('Multiple completed attempts; do not choose a winner')
    return done[0] if done else None
