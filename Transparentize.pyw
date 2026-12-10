"""Transparentize – small app that gives every image in a folder a transparent background."""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_NAME = 'Transparentize'
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
SETTINGS = os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), APP_NAME, 'settings.json')

# pythonw.exe has no console: redirect output (e.g. model download progress) to a log file
if sys.stdout is None or sys.stderr is None:
    try:
        _logdir = os.path.join(os.environ.get('LOCALAPPDATA', APP_DIR), APP_NAME)
        os.makedirs(_logdir, exist_ok=True)
        _log = open(os.path.join(_logdir, 'transparentize.log'), 'a', encoding='utf-8', buffering=1)
    except Exception:
        _log = open(os.devnull, 'w')
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

TEST_DIR = os.path.join(os.path.dirname(APP_DIR), 'Transparentize Tests')   # see score.py
SIZES = {'100 % (original)': 1.0, '75 %': 0.75, '50 %': 0.5, '25 %': 0.25}


def load_settings():
    try:
        with open(SETTINGS, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(data):
    try:
        os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
        with open(SETTINGS, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f'{APP_NAME} – transparent backgrounds')
        self.geometry('760x640')
        self.minsize(560, 420)
        self.q = queue.Queue()
        self.worker = None
        self.proc = None          # the score.py process while scoring
        self.cancel_flag = threading.Event()
        s = load_settings()

        self.src = tk.StringVar(value=s.get('src', ''))
        self.dst = tk.StringVar(value=s.get('dst', ''))
        self.dst_auto = tk.BooleanVar(value=s.get('dst_auto', True))
        self.same_crop = tk.BooleanVar(value=s.get('same_crop', True))
        self.trim = tk.BooleanVar(value=s.get('trim', True))
        size = s.get('size', '100 % (original)')
        self.size = tk.StringVar(value=size if size in SIZES else '100 % (original)')
        self.psd = tk.BooleanVar(value=s.get('psd', False))

        pad = {'padx': 10, 'pady': 4}
        frm = ttk.Frame(self)
        frm.pack(fill='both', expand=True, padx=8, pady=8)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text='Input folder:').grid(row=0, column=0, sticky='w', **pad)
        ttk.Entry(frm, textvariable=self.src).grid(row=0, column=1, sticky='ew', **pad)
        ttk.Button(frm, text='Browse …', command=self.pick_src).grid(row=0, column=2, **pad)

        ttk.Label(frm, text='Output folder:').grid(row=1, column=0, sticky='w', **pad)
        self.dst_entry = ttk.Entry(frm, textvariable=self.dst)
        self.dst_entry.grid(row=1, column=1, sticky='ew', **pad)
        ttk.Button(frm, text='Browse …', command=self.pick_dst).grid(row=1, column=2, **pad)
        ttk.Checkbutton(frm, text='automatic: subfolder "Transparent" inside the input folder',
                        variable=self.dst_auto, command=self.update_dst).grid(row=2, column=1, sticky='w', padx=10)

        opts = ttk.LabelFrame(frm, text='Options')
        opts.grid(row=3, column=0, columnspan=3, sticky='ew', padx=10, pady=8)
        ttk.Checkbutton(opts, text='Trim empty margins', variable=self.trim).grid(
            row=0, column=0, sticky='w', padx=8, pady=3)
        ttk.Checkbutton(opts, text='Same crop for images of the same size (stay aligned, e.g. facial expressions)',
                        variable=self.same_crop).grid(row=1, column=0, columnspan=3, sticky='w', padx=8, pady=3)
        ttk.Label(opts, text='Output size:').grid(row=2, column=0, sticky='w', padx=8, pady=3)
        ttk.Combobox(opts, textvariable=self.size, values=list(SIZES), state='readonly', width=18).grid(
            row=2, column=1, sticky='w', pady=3)
        ttk.Checkbutton(opts, text='Also save a layered PSD: eyes, brows and mouth on their own layers, '
                                   'face underneath filled in', variable=self.psd).grid(
            row=3, column=0, columnspan=3, sticky='w', padx=8, pady=3)

        tests = ttk.LabelFrame(frm, text='Testing (face layers)')
        tests.grid(row=8, column=0, columnspan=3, sticky='ew', padx=10, pady=(2, 8))
        self.score_btn = ttk.Button(tests, text='Score', command=lambda: self.score(False))
        self.score_btn.pack(side='left', padx=8, pady=6)
        self.base_btn = ttk.Button(tests, text='Score and save as baseline', command=lambda: self.score(True))
        self.base_btn.pack(side='left', pady=6)
        self.import_btn = ttk.Button(tests, text='Add test faces from a layered PSD …', command=self.import_refs)
        self.import_btn.pack(side='left', padx=8, pady=6)
        ttk.Button(tests, text='Open test folder', command=self.open_tests).pack(side='right', padx=8, pady=6)

        btns = ttk.Frame(frm)
        btns.grid(row=4, column=0, columnspan=3, sticky='ew', padx=10, pady=4)
        self.start_btn = ttk.Button(btns, text='▶  Start', command=self.start)
        self.start_btn.pack(side='left')
        self.cancel_btn = ttk.Button(btns, text='Cancel', command=self.cancel, state='disabled')
        self.cancel_btn.pack(side='left', padx=8)
        ttk.Button(btns, text='Open output folder', command=self.open_dst).pack(side='right')

        self.bar = ttk.Progressbar(frm, mode='determinate')
        self.bar.grid(row=5, column=0, columnspan=3, sticky='ew', padx=10, pady=4)
        self.status = ttk.Label(frm, text='Ready.')
        self.status.grid(row=6, column=0, columnspan=3, sticky='w', padx=10)

        logf = ttk.Frame(frm)
        logf.grid(row=7, column=0, columnspan=3, sticky='nsew', padx=10, pady=6)
        frm.rowconfigure(7, weight=1)
        self.log_box = tk.Text(logf, height=10, wrap='word', state='disabled', font=('Consolas', 9))
        sb = ttk.Scrollbar(logf, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=sb.set)
        self.log_box.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

        self.src.trace_add('write', lambda *_: self.update_dst())
        self.update_dst()
        self.protocol('WM_DELETE_WINDOW', self.on_close)
        self.after(100, self.poll)
        self.log('Choose a folder and click "Start".\n'
                 'Works best for images on a light, plain background. Originals are never changed.')

    # ---------- UI helpers ----------
    def log(self, text):
        self.log_box.configure(state='normal')
        self.log_box.insert('end', text + '\n')
        self.log_box.see('end')
        self.log_box.configure(state='disabled')

    def pick_src(self):
        d = filedialog.askdirectory(initialdir=self.src.get() or None, title='Choose input folder')
        if d:
            self.src.set(os.path.normpath(d))

    def pick_dst(self):
        d = filedialog.askdirectory(initialdir=self.dst.get() or self.src.get() or None, title='Choose output folder')
        if d:
            self.dst_auto.set(False)
            self.dst.set(os.path.normpath(d))
            self.update_dst()

    def update_dst(self):
        if self.dst_auto.get():
            src = self.src.get().strip()
            self.dst.set(os.path.join(src, 'Transparent') if src else '')
            self.dst_entry.configure(state='disabled')
        else:
            self.dst_entry.configure(state='normal')

    def open_dst(self):
        d = self.dst.get()
        if d and os.path.isdir(d):
            os.startfile(d) if sys.platform == 'win32' else subprocess.Popen(['xdg-open', d])
        else:
            messagebox.showinfo(APP_NAME, 'The output folder does not exist yet.')

    def open_tests(self):
        if os.path.isdir(TEST_DIR):
            os.startfile(TEST_DIR) if sys.platform == 'win32' else subprocess.Popen(['xdg-open', TEST_DIR])
        else:
            messagebox.showinfo(APP_NAME, f'The test folder does not exist:\n{TEST_DIR}')

    def set_running(self, running):
        for b in (self.start_btn, self.score_btn, self.base_btn, self.import_btn):
            b.configure(state='disabled' if running else 'normal')
        self.cancel_btn.configure(state='normal' if running else 'disabled')

    # ---------- processing ----------
    def start(self):
        src, dst = self.src.get().strip(), self.dst.get().strip()
        if not src or not os.path.isdir(src):
            messagebox.showwarning(APP_NAME, 'Please choose a valid input folder.')
            return
        if not dst:
            messagebox.showwarning(APP_NAME, 'Please choose an output folder.')
            return
        if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
            messagebox.showwarning(APP_NAME, 'Input and output folder must be different,\n'
                                             'otherwise the originals would be overwritten.')
            return
        save_settings({'src': src, 'dst': dst, 'dst_auto': self.dst_auto.get(), 'same_crop': self.same_crop.get(),
                       'trim': self.trim.get(), 'size': self.size.get(), 'psd': self.psd.get()})
        self.cancel_flag.clear()
        self.set_running(True)
        self.bar['value'] = 0
        self.log(f'\n— Start: {src}')
        args = dict(src=src, dst=dst, same_crop=self.same_crop.get(), trim=self.trim.get(),
                    scale=SIZES.get(self.size.get(), 1.0), psd=self.psd.get())
        self.worker = threading.Thread(target=self.run, kwargs=args, daemon=True)
        self.worker.start()

    def run(self, **kw):
        try:
            import transparentize_core as core
            core.process_folder(
                log=lambda t: self.q.put(('log', t)),
                progress=lambda i, n: self.q.put(('progress', (i, n))),
                cancelled=self.cancel_flag.is_set,
                **kw)
        except Exception as e:  # noqa
            self.q.put(('log', f'Error: {e}'))
        finally:
            self.q.put(('done', None))

    def cancel(self):
        self.cancel_flag.set()
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
            self.status.configure(text='Cancelled.')
        else:
            self.status.configure(text='Cancelling after the current image …')

    # ---------- scoring (runs score.py in its own process) ----------
    def score(self, baseline):
        if not os.path.isdir(TEST_DIR):
            messagebox.showwarning(APP_NAME, f'The test folder does not exist:\n{TEST_DIR}')
            return
        names = [f for f in os.listdir(TEST_DIR) if f.lower().endswith('.png') and not f.endswith('.diff.png')
                 and os.path.exists(os.path.join(TEST_DIR, f[:-4] + '.ref.psd'))]
        if not names:
            messagebox.showwarning(APP_NAME, f'No test faces with a reference (<name>.ref.psd) in\n{TEST_DIR}')
            return
        if baseline and os.path.exists(os.path.join(TEST_DIR, 'baseline.json')):
            if not messagebox.askyesno(APP_NAME, 'Replace the saved baseline with the result of this run?'):
                return
        self.cancel_flag.clear()
        self.set_running(True)
        self.bar['maximum'] = len(names)
        self.bar['value'] = 0
        self.status.configure(text=f'Scoring {len(names)} faces (about {len(names) * 50 // 60 + 1} min) …')
        self.log(f'\n— Scoring the test faces in {TEST_DIR}' + (' and saving a new baseline' if baseline else ''))
        self.worker = threading.Thread(target=self.run_score, args=(['--baseline'] if baseline else [], len(names)),
                                       daemon=True)
        self.worker.start()

    def import_refs(self):
        files = filedialog.askopenfilenames(title='Choose layered PSDs (Pose + Mouth / Eyes / Brows groups)',
                                            filetypes=[('Photoshop files', '*.psd')])
        if not files:
            return
        self.cancel_flag.clear()
        self.set_running(True)
        self.status.configure(text='Adding test faces …')
        self.log('\n— Adding test faces from: ' + ', '.join(os.path.basename(f) for f in files))
        self.worker = threading.Thread(target=self.run_score, args=(['--import'] + list(files), 0), daemon=True)
        self.worker.start()

    def run_score(self, extra, n):
        exe = sys.executable
        console = os.path.join(os.path.dirname(exe), 'python.exe')     # pythonw.exe -> python.exe
        if os.path.basename(exe).lower() == 'pythonw.exe' and os.path.exists(console):
            exe = console
        cmd = [exe, '-u', os.path.join(APP_DIR, 'score.py'), TEST_DIR] + extra
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        try:
            self.proc = subprocess.Popen(cmd, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env, encoding='utf-8', errors='replace',
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            done = 0
            for line in self.proc.stdout:
                line = line.rstrip()
                # skip library chatter (MediaPipe / TensorFlow Lite logging, Python warnings)
                if (re.match(r'[IWEF]\d{4} |INFO:|WARNING: (All log|Logging before)|=== Source|\./third_party', line)
                        or 'Warning' in line):
                    continue
                if line.startswith('Face ') and ' of ' in line:
                    self.q.put(('progress', (done, n, 'Scoring face')))
                    done += 1
                self.q.put(('log', line))
            code = self.proc.wait()
            if code != 0 and not self.cancel_flag.is_set():
                self.q.put(('log', f'score.py stopped with exit code {code}'))
            elif code == 0 and n:
                self.q.put(('progress', (n, n, 'Scoring face')))
                self.q.put(('log', 'Open the test folder to see <name>.diff.png: green = agreed, '
                                   'red = missed, blue = extra.'))
        except Exception as e:  # noqa
            self.q.put(('log', f'Error: {e}'))
        finally:
            self.proc = None
            self.q.put(('done', None))

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == 'log':
                    self.log(val)
                elif kind == 'progress':
                    i, n = val[:2]
                    what = val[2] if len(val) > 2 else 'Image'
                    self.bar['maximum'] = n
                    self.bar['value'] = i
                    self.status.configure(text=f'{what} {min(i + 1, n)} of {n} …' if i < n else 'Done.')
                elif kind == 'done':
                    self.set_running(False)
                    if not self.cancel_flag.is_set():
                        self.status.configure(text='Done.')
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(APP_NAME, 'Processing is still running. Quit anyway?'):
                return
            if self.proc is not None:
                self.proc.kill()
        self.destroy()


if __name__ == '__main__':
    App().mainloop()
