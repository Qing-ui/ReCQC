"""ReCQC 2.7 desktop entry point with an optional installed reference library."""

from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recqc-2.6"))
matplotlib.use("Agg")

from gui import CarbonOnlyModeFrame, CHMatchModeFrame, ChemTheme, CombinedModeFrame
from CarbonScorerResult import ResultViewer
from CombineScorerResult import CombinedResultViewer
from HSQCScorerResult import CHResultViewer
from system_library import Cancelled, data_dir, inspect, install, installed_path
from system_search import run_analysis


class ReferenceMode:
    def create_widgets(self):
        self.cancel_event = threading.Event()
        super().create_widgets()
        file_frame = self.file_label.master
        self.file_label.pack_forget()
        ttk.Button(file_frame, text="Use system library", command=self.master.choose_library).pack(
            side=tk.LEFT, padx=(2, 8)
        )
        self.file_label.config(wraplength=455)
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.cancel_button = ttk.Button(
            self.btn_frame, text="Cancel", state=tk.DISABLED, command=self.cancel_search
        )
        self.cancel_button.pack(side=tk.LEFT, padx=5)

    def select_files(self):
        files = self.file_selector.select_files_via_gui()
        if files:
            self.master.select_reference(None, None, tuple(files))
        else:
            self.file_selector.selected_files = self.master.user_files

    def validate_input(self):
        try:
            if self.master.system_path is None and not self.master.user_files:
                raise ValueError("Choose an SDF file or the COCONUT system library.")
            self.prepare_analysis()
            return True
        except ValueError as error:
            messagebox.showerror("Input error", str(error), parent=self.master)
            return False

    def prepare_analysis(self):
        config = super().prepare_analysis()
        config["sdf_files"] = self.master.user_files
        config["system_path"] = self.master.system_path
        return config

    def start_analysis(self):
        if self._analysis_running:
            return
        self.cancel_event.clear()
        super().start_analysis()
        if self._analysis_running and self.master.system_path is not None:
            self.cancel_button.config(state=tk.NORMAL)

    def cancel_search(self):
        self.cancel_event.set()
        self.cancel_button.config(state=tk.DISABLED)
        self.analysis_status.set("Cancelling after the current batch…")

    def execute_analysis(self, config):
        source = config.pop("system_path")
        output = self.create_run_output_dir(data_dir() / "runs" / self.mode)
        return run_analysis(
            self.mode, config, output, source,
            progress=lambda n, total: self._analysis_queue.put(("progress", (n, total))),
            cancelled=self.cancel_event.is_set,
        )

    def _analysis_worker(self, config):
        try:
            result = self.execute_analysis(config)
        except Cancelled:
            self._analysis_queue.put(("cancelled", None))
        except Exception as error:
            self._analysis_queue.put(("error", str(error)))
        else:
            self._analysis_queue.put(("success", result))

    def _poll_analysis_queue(self):
        while True:
            try:
                status, data = self._analysis_queue.get_nowait()
            except queue.Empty:
                self.after(100, self._poll_analysis_queue)
                return
            if status == "progress":
                if not self.cancel_event.is_set():
                    done, total = data
                    self.analysis_status.set(f"Scored {done:,} of {total:,} reference spectra")
                continue
            self._set_analysis_idle()
            self.cancel_button.config(state=tk.DISABLED)
            if status == "cancelled":
                self.analysis_status.set("Search cancelled")
            elif status == "error":
                self.analysis_status.set("Analysis failed")
                messagebox.showerror("Analysis error", data, parent=self.master)
            else:
                db, results, output = data
                try:
                    self.viewer(db_path=db, results=results, output_dir=output).create_result_window(self.master)
                    self.analysis_status.set("Analysis complete")
                except Exception as error:
                    self.analysis_status.set("Result display failed")
                    messagebox.showerror("Result display error", str(error), parent=self.master)
            return


class JointMode(ReferenceMode, CombinedModeFrame):
    mode = "joint"
    viewer = CombinedResultViewer


class CarbonMode(ReferenceMode, CarbonOnlyModeFrame):
    mode = "carbon"
    viewer = ResultViewer


class HSQCMode(ReferenceMode, CHMatchModeFrame):
    mode = "hsqc"
    viewer = CHResultViewer


class InstallDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.busy = False
        self.title("COCONUT system library")
        self.transient(app)
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        card = ttk.Frame(self, padding=18)
        card.pack(fill=tk.BOTH, expand=True)
        ttk.Label(card, text="COCONUT · Mnova default", font=("Segoe UI", 13, "bold")).pack(anchor=tk.W)
        ttk.Label(card, text="Install the reference library once to use it offline.").pack(anchor=tk.W, pady=(5, 10))
        self.status = tk.StringVar(value="Choose a download or a local Release manifest.")
        ttk.Label(card, textvariable=self.status, wraplength=480).pack(anchor=tk.W, pady=(0, 14))
        controls = ttk.Frame(card)
        controls.pack(fill=tk.X)
        self.download = ttk.Button(controls, text="Download and use", command=self.start)
        self.download.pack(side=tk.LEFT, padx=(0, 6))
        self.local = ttk.Button(controls, text="Install from files…", command=self.choose_local)
        self.local.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(controls, text="Cancel", command=self.cancel).pack(side=tk.RIGHT)
        self.grab_set()

    def choose_local(self):
        manifest = filedialog.askopenfilename(
            parent=self, title="Select the system-library manifest", filetypes=[("Library manifest", "*.json")]
        )
        if manifest:
            self.start(manifest)

    def start(self, manifest=None):
        self.busy = True
        self.download.config(state=tk.DISABLED)
        self.local.config(state=tk.DISABLED)
        self.status.set("Opening the installation package…")
        self.cancel_event.clear()

        def worker():
            last = None

            def update(message):
                nonlocal last
                if last != message:
                    last = message
                    self.events.put(("status", message))

            try:
                result = install(update, self.cancel_event.is_set, manifest)
                self.events.put(("complete", result))
            except Cancelled:
                self.events.put(("cancelled", None))
            except Exception as error:
                self.events.put(("error", str(error)))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self.poll)

    def cancel(self):
        if self.busy:
            self.cancel_event.set()
            self.status.set("Cancelling…")
        else:
            self.destroy()

    def poll(self):
        while True:
            try:
                event, payload = self.events.get_nowait()
            except queue.Empty:
                self.after(100, self.poll)
                return
            if event == "status":
                if not self.cancel_event.is_set():
                    self.status.set(payload)
                continue
            self.busy = False
            if event == "complete":
                self.app.select_reference(*payload, ())
                self.destroy()
            elif event == "cancelled":
                self.destroy()
            else:
                self.status.set(payload)
                self.download.config(state=tk.NORMAL)
                self.local.config(state=tk.NORMAL)
            return


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ReCQC 2.7")
        self.geometry("950x735")
        self.minsize(820, 600)
        self.analysis_owner = None
        self.system_path = None
        self.user_files = ()
        ChemTheme.configure_style()

        header = ttk.Frame(self)
        ttk.Label(header, text="ReCQC 2.7", font=ChemTheme.FONTS["title"],
                  foreground=ChemTheme.COLORS["highlight"]).pack(pady=5)
        ttk.Label(header, text="Natural product dereplication by ¹³C NMR and HSQC",
                  font=ChemTheme.FONTS["subtitle"]).pack()
        header.pack(pady=(14, 8))
        nav = ttk.Frame(self)
        self.frames = []
        for label, frame_type in (("Joint matching", JointMode), ("¹³C matching", CarbonMode),
                                  ("HSQC matching", HSQCMode)):
            frame = frame_type(self)
            self.frames.append(frame)
            ttk.Button(nav, text=label, command=lambda selected=frame: self.show_mode(selected)).pack(
                side=tk.LEFT, padx=9, ipadx=18, ipady=4
            )
        nav.pack(pady=(4, 10))
        self.current = self.frames[0]
        self.show_mode(self.current)

    def show_mode(self, frame):
        self.current.pack_forget()
        self.current = frame
        frame.pack(fill=tk.BOTH, expand=True)

    def select_reference(self, system_path, meta, files):
        self.system_path = system_path
        self.user_files = files
        if meta:
            label = f"{meta['name']} · {meta['carbon_records']:,} ¹³C spectra"
        else:
            label = ", ".join(Path(file).name for file in files)
        for frame in self.frames:
            frame.file_selector.selected_files = files
            frame.file_label.configure(text=label)

    def choose_library(self):
        candidate = installed_path()
        if candidate.is_file():
            try:
                meta = inspect(candidate)
                self.select_reference(candidate, meta, ())
                return
            except (OSError, ValueError):
                pass
        InstallDialog(self)


if __name__ == "__main__":
    App().mainloop()
