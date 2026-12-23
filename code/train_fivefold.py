import _bootstrap
import argparse,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True)
    a,arguments=p.parse_known_args()
    if '--fold' in arguments:raise ValueError('Use train_cv.py to select one fold')
    for fold in range(5):
        command=[sys.executable,str(_bootstrap.ROOT/'scripts/train_cv.py'),
            '--fold',str(fold),'--output-dir',str(Path(a.output_dir)/f'fold_{fold}')]+arguments
        subprocess.run(command,check=True)
if __name__=='__main__':main()
