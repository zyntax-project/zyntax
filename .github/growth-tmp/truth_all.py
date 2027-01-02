import glob,os,subprocess,sys
z=os.path.abspath(sys.argv[1]); here=os.path.dirname(os.path.abspath(__file__))
for d in ('old','tune','held'):
    for p in sorted(glob.glob(f'{here}/{d}/*.py')):
        n=os.path.basename(p)
        if n.startswith('growlib'): continue
        r=lambda a,**e: subprocess.run(a,capture_output=True,text=True,env=dict(os.environ,**e),timeout=120)
        want=r([sys.executable,p]).stdout; got=r([z,'run',p])
        v='right' if got.stdout==want else 'raises' if 'OverflowError' in got.stderr else 'WRONG'
        print(d,n[:-3],v,flush=True)
        if v=='WRONG': print('   ',got.stdout[-200:],got.stderr[-300:])
