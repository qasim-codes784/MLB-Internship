"""Run every practice script without opening windows.  python practice/run_all.py [image]"""
import glob, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, NO_SHOW="1")
for script in sorted(glob.glob(os.path.join(here, "p0*.py"))):
    print(f"\n=== {os.path.basename(script)} ===")
    subprocess.run([sys.executable, script, *sys.argv[1:]], check=True, env=env)
print("\nAll outputs saved in output/")
