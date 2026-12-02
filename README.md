# DIP Studio — Interactive Digital Image Processing Laboratory

A Flask + OpenCV web application built from the CSE 4246 DIP Sessional lab scripts.
Upload **one** image, apply many operations one after another, compare with the original,
undo/redo, and download the result. Works on desktop and mobile browsers.

> **Status: all 20 modules implemented (74 tools).** `DEVELOPMENT_STATUS.md` lists what was verified and what was not (notably: never viewed on a real phone yet).

## Run it in VS Code (Windows)

1. Install Python 3.10, 3.11 or 3.12 (tick **Add Python to PATH**).
2. Unzip the project and open the folder in VS Code (`File → Open Folder`).
3. Open the terminal (`Ctrl+``) and run:

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

4. Open <http://127.0.0.1:5000>. (Shortcut: double-click `run_windows.bat`.)

macOS / Linux: `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt && python run.py`

If PowerShell blocks `activate`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Test it on your phone (same Wi-Fi)
```powershell
$env:HOST="0.0.0.0"; python run.py
```
then open `http://<your-PC-IP>:5000` on the phone (allow Python through the Windows firewall).

## Project structure
```
dip-studio/
├── run.py                    start the server
├── requirements.txt
├── DEVELOPMENT_STATUS.md     living status / checklist / test log
├── docs/AUDIT.md             audit of the lab scripts and slides
├── lab_originals/            YOUR original scripts + PDFs (read-only copies, never edited)
├── backend/
│   ├── app.py                Flask factory
│   ├── config.py             limits and paths
│   ├── registry.py           @operation decorator, parameter validation
│   ├── routes/api.py         JSON API
│   ├── services/             image_io (safe decode), session_store (history), processing, plotting
│   ├── algorithms/           basic_processing, image_info, histogram, quantization, interpolation, connectivity,
│   │                         segmentation, spatial_filters, intensity_transforms, frequency, wavelets,
│   │                         walsh_hadamard, dct, pca, fingerprint, geometric
│   ├── utils/imaging.py
│   └── tests/                pytest suite
├── frontend/
│   ├── index.html
│   └── static/{css,js,samples}
└── instance/sessions/        per-user working files (auto-deleted after 12 h)
```

### How to add an algorithm (the whole point of the architecture)
Write a function and register it. The web form, help page and API pick it up automatically:
```python
@operation(id="my_filter", category="spatial", title="My filter",
           params=[p_int("size", "Kernel size", 3, 1, 31, step=2)],
           info={"summary": "...", "formula": "...", "inputs": "...", "outputs": "..."})
def my_filter(img, p, ctx):
    return Result(image=cv2.blur(img, (p["size"], p["size"])), label="My filter")
```
Images are `uint8`, grayscale `(H,W)` or **RGB** `(H,W,3)`.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/upload` | multipart field `file` → starts a session (cookie `dip_sid`) |
| POST | `/api/sample` | `{"name":"camera"}` loads a bundled sample |
| POST | `/api/reference` | upload a second image (histogram matching, later phases) |
| GET | `/api/state` | size, history labels, undo/redo flags |
| GET | `/api/info` | Module 1 dashboard |
| GET | `/api/image/<original\|current\|reference>` | PNG |
| GET | `/api/download?format=png\|jpg\|bmp\|tiff\|webp&which=current\|original` | file download |
| POST | `/api/process` | `{"op":"binary","params":{...},"commit":false}` — `commit:false` previews, `true` applies |
| POST | `/api/undo` `/api/redo` `/api/reset` `/api/jump` `/api/clear` | history |
| GET | `/api/catalog` | categories, operations, parameter schemas |

## Tests
```powershell
pip install -r requirements-dev.txt
python -m pytest backend/tests -q        # ~2 minutes
```

## Deployment (so your teacher can open it online)
A static host (GitHub Pages, Netlify) **cannot** run this — you need a Python host. Easy options:
* **Render.com** (free tier): New → Web Service → connect your GitHub repo → Build `pip install -r requirements.txt` → Start `gunicorn run:app --workers 1 --threads 4 --timeout 120`.
* **PythonAnywhere**: upload the folder, create a Flask web app pointing at `run.py` (`app` object).
* **Railway / Fly.io**: the included `Procfile` works.

Notes: keep **one** worker (sessions are files on that server's disk). Free tiers sleep when idle and have
small disks/RAM — the 2000 px working-size limit and 15 MB upload limit exist for that reason.
Set `DIP_MAX_DIM`, `DIP_MAX_UPLOAD_MB`, `DIP_SESSION_DIR` environment variables to tune.

## Security notes
Uploads are decoded as pixels only (Pillow), format-whitelisted, size/pixel-count limited, and never executed or
stored under the user's file name. Session IDs are random 128-bit tokens.
