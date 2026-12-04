"""Regenerate the self-contained Kaggle notebook from the checked-in experiment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source):
    payload = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        payload.update(execution_count=None, outputs=[])
    return payload


files = {f"badminton/{name}": (ROOT/"badminton"/name).read_text(encoding="utf-8")
         for name in ("geometry.py", "experiment.py")}
cells = [
    cell("markdown", """# Day20 – Tối ưu cảnh báo hiệu chỉnh sân
Tái sử dụng hình học của Badminton Vision AI Day18. Notebook tự sinh dữ liệu và chạy NumPy trên CPU.
Giữ Accelerator ở None. Các kết quả khi chạy sẽ là số đo của chính phiên Kaggle này."""),
    cell("code", """from pathlib import Path
import importlib.util
import os, sys, subprocess, json, shutil

required = {'cv2':'opencv-python-headless', 'numpy':'numpy', 'matplotlib':'matplotlib'}
missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
WORK = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
CODE = WORK / 'lab20_code'
OUT = WORK / 'lab20_badminton_results'
files = """+repr(files)+"""
for filename, source in files.items():
    target = CODE / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

def run(stage):
    return subprocess.run([sys.executable, '-X', 'utf8', '-m', 'badminton.experiment', stage,
                           '--output', str(OUT)], cwd=CODE, check=True)
"""),
    cell("markdown", """## 1. Huấn luyện và đánh giá trên validation
Chạy baseline, cosine LR, momentum và L2 mạnh hơn với ba seed ghép cặp. Model, seed và ngưỡng cuối được chọn từ validation.
Các điểm thuộc cùng nhóm camera nằm chung một split."""),
    cell("code", """if not (OUT / 'selection.json').is_file():
    run('val')
summary = json.loads((OUT/'summary_val.json').read_text(encoding='utf-8'))
for row in summary['runs']:
    print(f'{row["name"]:14} F1={row["f1"]:.4f} Precision={row["precision"]:.4f}')
print('Chốt trên val:', summary['optimum']['name'], 'ngưỡng', summary['optimum']['conf'])
print(json.dumps(summary['comparisons'], indent=2))
from IPython.display import Image, display
display(Image(filename=str(OUT/'figures'/'training_curves.png')))
errors = OUT/'figures'/'baseline_val_errors.png'
if errors.is_file():
    display(Image(filename=str(errors)))
"""),
    cell("markdown", """## 2. Đo test cuối và xuất ZIP
Cell này đánh giá lựa chọn đã chốt trên nhóm camera test mới. Trong cùng thư mục kết quả, chạy lại cell sẽ dùng số đo đã lưu.
Sau khi chạy xong, tải **lab20_badminton_results.zip** từ Output và gửi lại để điền báo cáo."""),
    cell("code", """run('test')
chosen = summary['optimum']['name']
test = json.loads((OUT/'runs'/chosen/'eval_test.json').read_text(encoding='utf-8'))
print(json.dumps(test, indent=2))
archive = shutil.make_archive(str(WORK/'lab20_badminton_results'), 'zip', root_dir=OUT)
from IPython.display import FileLink
print(archive)
display(FileLink(Path(archive).name))
"""),
]
notebook = dict(nbformat=4, nbformat_minor=4,
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
                cells=cells)
(ROOT/"notebooks"/"n20_badminton_kaggle.ipynb").write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
