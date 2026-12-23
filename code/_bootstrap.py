from pathlib import Path
import os,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('TORCH_EXTENSIONS_DIR',str(Path(tempfile.gettempdir())/'xuanwu_torch_extensions'))
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'xuanwu_matplotlib'))
