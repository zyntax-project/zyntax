import sys,subprocess,os,glob,shutil
# run every p*.zynml under each profile; files with a first line "// dump" also get a HIR dump
for f in sorted(glob.glob('probes/*.zynml')):
    src=open(f).read(); print('=====',f)
    for prof in ['classic','tiered-dev','tiered-prod']:
        try: r=subprocess.run(['target/debug/zynml','run','--profile',prof,f],capture_output=True,text=True,timeout=60)
        except subprocess.TimeoutExpired: print('---',prof,'TIMEOUT'); continue
        err='\n'.join(l for l in r.stderr.split('\n') if 'Recompiling' not in l and 'bead' not in l)
        print('---',prof,r.returncode); print(r.stdout[-3000:]); print(err[-2000:] if r.returncode else '')
    if src.startswith('// dump'):
        want=src.split('\n')[0].split()[2:]
        os.makedirs('/tmp/d',exist_ok=True)
        subprocess.run(['target/debug/zynml','run','--profile','tiered-dev',f],capture_output=True,env=dict(os.environ,ZYNTAX_DUMP_HIR_DIR='/tmp/d'))
        for h in sorted(glob.glob('/tmp/d/*')):
            t=open(h).read(); print('######',h,len(t))
            if '/fn-' in h:
                if any(w in h for w in want): print(t)
                continue
            continue
            for part in t.split('\n\n'):
                if any(w in part.split('{')[0] for w in want): print(part[:9000])
        shutil.rmtree('/tmp/d')
    sys.stdout.flush()
