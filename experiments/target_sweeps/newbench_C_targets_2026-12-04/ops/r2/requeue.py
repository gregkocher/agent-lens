"""requeue.py: for each account, re-queue jobs whose LATEST lane event is FAIL (not in progress, not queued, not harvested).
Their w_<tag>* state dirs and runs_failed/<tag> are moved to r2/<acct>/old_nreps/ so lanes start them fresh (with a retry)."""
import os, re, shutil, glob
B = os.path.join(os.path.expanduser(os.environ.get('EVAL_CONTEXT', '~/eval_context')), 'newbench_B_2026-12-03'); R2 = f'{B}/ops/r2'
for acct in ('acctA', 'acctB'):
    A = f'{R2}/{acct}'
    while True:
        try: os.mkdir(f'{A}/lock'); break
        except FileExistsError: import time; time.sleep(1)
    try:
        last = {}
        for l in open(f'{A}/lanes.log'):
            m = re.match(r'\S+ lane \d+ (start|DONE|FAIL|NOPOD) (\S+)', l)
            if m: last[m.group(2)] = m.group(1)
        q = [l for l in open(f'{A}/queue.txt').read().splitlines() if l.strip()]
        qtags = {os.path.basename(l.split()[0])[:-5] + '_' + l.split()[1] for l in q}
        jobs = {}
        for f in glob.glob(f'{A}/w_*/jobs.txt'):
            l = open(f).read().strip(); c, r, s = l.split(); jobs[os.path.basename(c)[:-5] + '_' + r] = l
        add = [t for t, e in last.items() if e == 'FAIL' and t not in qtags and not os.path.exists(f'{B}/runs/{t}')]
        old = f'{A}/old_nreps'; os.makedirs(old, exist_ok=True)
        for t in add:
            for d in glob.glob(f'{A}/w_{t}') + glob.glob(f'{A}/w_{t}_retry'):
                shutil.move(d, f'{old}/{os.path.basename(d)}.{len(os.listdir(old))}')
            if os.path.exists(f'{B}/runs_failed/{t}'): shutil.move(f'{B}/runs_failed/{t}', f'{old}/runs_failed_{t}.{len(os.listdir(old))}')
        open(f'{A}/queue.txt', 'w').write(''.join(jobs[t] + '\n' for t in add) + ''.join(l + '\n' for l in q))
        inprog = [t for t, e in last.items() if e == 'start']
        print(acct, 'requeued', len(add), '| queue now', len(add) + len(q), '| in progress', len(inprog),
              '| non-r4x/5x/6x fails requeued:', [t for t in add if int(t.rsplit('_r', 1)[1]) <= 40])
    finally: os.rmdir(f'{A}/lock')
