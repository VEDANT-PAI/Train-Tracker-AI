"""Modernized Tkinter desktop application for Live Train Status & YOLO26 Video Tracking."""

from __future__ import annotations

import json
import threading
import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

from PIL import Image, ImageTk

from train_tracker_core.config import COCO_TRAIN_CLASS_ID, AppConfig, load_config
from train_tracker_core.irctc_client import IRCTCClient, TrainScheduleResult
from train_tracker_core.vision_tracker import TrackingSummary, TrainVideoTracker

PALETTE = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "primary": "#0F2942",
    "primary_accent": "#1D4ED8",
    "amber": "#D97706",
    "text": "#0F172A",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "demo_bg": "#FEF3C7",
    "demo_fg": "#92400E",
    "live_bg": "#DCFCE7",
    "live_fg": "#166534",
}


class PlaceholderEntry(ttk.Entry):
    """ttk.Entry with proper placeholder tracking so placeholders are never read as values."""

    def __init__(self, master: tk.Misc, placeholder: str, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.placeholder = placeholder
        self._has_placeholder = False
        self.bind("<FocusIn>", self._clear_placeholder)
        self.bind("<FocusOut>", self._restore_placeholder)
        self._restore_placeholder()

    def _clear_placeholder(self, _event: tk.Event[Any] | None = None) -> None:
        if self._has_placeholder:
            self.delete(0, tk.END)
            self.configure(foreground=PALETTE["text"])
            self._has_placeholder = False

    def _restore_placeholder(self, _event: tk.Event[Any] | None = None) -> None:
        if not super().get().strip():
            self.delete(0, tk.END)
            self.insert(0, self.placeholder)
            self.configure(foreground=PALETTE["muted"])
            self._has_placeholder = True

    def set_value(self, value: str) -> None:
        self._has_placeholder = False
        self.delete(0, tk.END)
        self.insert(0, value)
        self.configure(foreground=PALETTE["text"])

    def get_value(self) -> str:
        if self._has_placeholder:
            return ""
        return super().get().strip()


class TrainTrackerApp:
    """Unified Desktop GUI combining IRCTC Schedule lookup and YOLO26 Video Tracking."""

    def __init__(self, root: tk.Tk, config: AppConfig | None = None) -> None:
        self.root = root
        self.config = config or load_config()
        self.client = IRCTCClient(self.config)
        self._banner_photo: ImageTk.PhotoImage | None = None
        self._show_raw_json = tk.BooleanVar(value=False)
        self._last_schedule: TrainScheduleResult | None = None

        self._configure_window()
        self._configure_styles()
        self._build_layout()

    def _configure_window(self) -> None:
        self.root.title("Train Tracker AI — Schedule & Vision Monitor")
        self.root.geometry("1240x800")
        self.root.minsize(960, 640)
        self.root.configure(bg=PALETTE["bg"])

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            font=("Helvetica", 11, "bold"),
            padding=(16, 8),
            background="#E2E8F0",
            foreground=PALETTE["text"],
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", PALETTE["primary"])],
            foreground=[("selected", "#FFFFFF")],
        )
        style.configure(
            "Accent.TButton",
            font=("Helvetica", 11, "bold"),
            padding=(14, 8),
            background=PALETTE["primary"],
            foreground="#FFFFFF",
        )
        style.map(
            "Accent.TButton",
            background=[("active", PALETTE["primary_accent"]), ("disabled", PALETTE["muted"])],
            foreground=[("active", "#FFFFFF"), ("disabled", "#E2E8F0")],
        )
        style.configure(
            "Treeview",
            font=("Helvetica", 10),
            rowheight=28,
            background=PALETTE["surface"],
            fieldbackground=PALETTE["surface"],
            foreground=PALETTE["text"],
        )
        style.configure(
            "Treeview.Heading",
            font=("Helvetica", 10, "bold"),
            background="#E2E8F0",
            foreground=PALETTE["primary"],
        )

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg=PALETTE["primary"], height=78)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        title_box = tk.Frame(header, bg=PALETTE["primary"])
        title_box.pack(side=tk.LEFT, padx=24, pady=12)
        tk.Label(
            title_box,
            text="Train Tracker AI",
            font=("Helvetica", 22, "bold"),
            fg="#FFFFFF",
            bg=PALETTE["primary"],
        ).pack(anchor=tk.W)
        tk.Label(
            title_box,
            text="Live IRCTC Schedule Lookup & Ultralytics YOLO26 Railway Detection",
            font=("Helvetica", 10),
            fg="#94A3B8",
            bg=PALETTE["primary"],
        ).pack(anchor=tk.W)

        mode_text = (
            "LIVE API READY" if self.config.has_api_key else "DEMO MODE (.env RAPIDAPI_KEY unset)"
        )
        mode_bg = PALETTE["live_bg"] if self.config.has_api_key else PALETTE["demo_bg"]
        mode_fg = PALETTE["live_fg"] if self.config.has_api_key else PALETTE["demo_fg"]
        tk.Label(
            header,
            text=mode_text,
            font=("Helvetica", 9, "bold"),
            bg=mode_bg,
            fg=mode_fg,
            padx=10,
            pady=4,
        ).pack(side=tk.RIGHT, padx=24)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=18, pady=14)

        schedule_tab = tk.Frame(notebook, bg=PALETTE["bg"])
        vision_tab = tk.Frame(notebook, bg=PALETTE["bg"])
        notebook.add(schedule_tab, text="Live Train Schedule")
        notebook.add(vision_tab, text="AI Video Tracker (YOLO26)")

        self._build_schedule_tab(schedule_tab)
        self._build_vision_tab(vision_tab)

    def _build_schedule_tab(self, parent: tk.Frame) -> None:
        top_row = tk.Frame(parent, bg=PALETTE["bg"])
        top_row.pack(fill=tk.X, pady=(8, 12))

        form_card = tk.Frame(
            top_row,
            bg=PALETTE["surface"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=18,
            pady=16,
        )
        form_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        tk.Label(
            form_card,
            text="Train Number (5 digits):",
            font=("Helvetica", 11, "bold"),
            bg=PALETTE["surface"],
            fg=PALETTE["text"],
        ).pack(anchor=tk.W)
        self.train_entry = PlaceholderEntry(form_card, "Example: 12056", font=("Helvetica", 12))
        self.train_entry.pack(fill=tk.X, pady=(4, 12), ipady=4)

        tk.Label(
            form_card,
            text="Travel Date (DD-MM-YYYY):",
            font=("Helvetica", 11, "bold"),
            bg=PALETTE["surface"],
            fg=PALETTE["text"],
        ).pack(anchor=tk.W)
        self.date_entry = PlaceholderEntry(
            form_card,
            f"Example: {date.today().strftime('%d-%m-%Y')}",
            font=("Helvetica", 12),
        )
        self.date_entry.set_value(date.today().strftime("%d-%m-%Y"))
        self.date_entry.pack(fill=tk.X, pady=(4, 12), ipady=4)

        btn_row = tk.Frame(form_card, bg=PALETTE["surface"])
        btn_row.pack(fill=tk.X, pady=(4, 8))

        self.search_btn = ttk.Button(
            btn_row,
            text="Fetch Train Schedule",
            command=self._on_fetch_schedule,
            style="Accent.TButton",
        )
        self.search_btn.pack(side=tk.LEFT)

        ttk.Checkbutton(
            btn_row,
            text="Show Raw JSON",
            variable=self._show_raw_json,
            command=self._toggle_schedule_view,
        ).pack(side=tk.RIGHT)

        quick_row = tk.Frame(form_card, bg=PALETTE["surface"])
        quick_row.pack(fill=tk.X, pady=(6, 0))
        tk.Label(
            quick_row,
            text="Quick samples:",
            font=("Helvetica", 9),
            bg=PALETTE["surface"],
            fg=PALETTE["muted"],
        ).pack(side=tk.LEFT, padx=(0, 8))
        for code in ("12056", "12951", "22436"):
            tk.Button(
                quick_row,
                text=code,
                font=("Helvetica", 9, "bold"),
                bg="#EFF6FF",
                fg=PALETTE["primary_accent"],
                relief=tk.FLAT,
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda c=code: self._quick_lookup(c),
            ).pack(side=tk.LEFT, padx=3)

        # Right banner image card
        banner_card = tk.Frame(
            top_row,
            bg=PALETTE["surface"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=8,
            pady=8,
        )
        banner_card.pack(side=tk.RIGHT)
        self._render_banner(banner_card)

        # Status summary bar
        self.schedule_status_var = tk.StringVar(
            value="Enter a 5-digit train number or choose a quick sample above."
        )
        status_bar = tk.Label(
            parent,
            textvariable=self.schedule_status_var,
            font=("Helvetica", 10, "bold"),
            bg="#E2E8F0",
            fg=PALETTE["primary"],
            anchor=tk.W,
            padx=12,
            pady=8,
        )
        status_bar.pack(fill=tk.X, pady=(0, 8))

        # Results container (switches between Treeview table and Raw JSON)
        self.schedule_results_container = tk.Frame(parent, bg=PALETTE["surface"])
        self.schedule_results_container.pack(fill=tk.BOTH, expand=True)

        columns = ("code", "name", "arrival", "departure", "halt", "day", "distance", "platform")
        self.schedule_tree = ttk.Treeview(
            self.schedule_results_container, columns=columns, show="headings"
        )
        headings = {
            "code": ("Code", 80),
            "name": ("Station Name", 220),
            "arrival": ("Arrival", 100),
            "departure": ("Departure", 100),
            "halt": ("Halt", 75),
            "day": ("Day", 60),
            "distance": ("Dist (km)", 90),
            "platform": ("Platform", 90),
        }
        for col, (label, width) in headings.items():
            self.schedule_tree.heading(col, text=label)
            self.schedule_tree.column(col, width=width, anchor=tk.CENTER if col != "name" else tk.W)

        tree_scroll = ttk.Scrollbar(
            self.schedule_results_container, orient=tk.VERTICAL, command=self.schedule_tree.yview
        )
        self.schedule_tree.configure(yscrollcommand=tree_scroll.set)
        self.schedule_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.raw_json_text = scrolledtext.ScrolledText(
            self.schedule_results_container,
            wrap=tk.WORD,
            font=("Courier", 10),
            bg="#0F172A",
            fg="#E2E8F0",
            padx=12,
            pady=12,
        )

    def _render_banner(self, container: tk.Frame) -> None:
        banner_path = self.config.banner_image_path
        if banner_path.exists():
            try:
                img = Image.open(banner_path).resize((420, 210), Image.Resampling.LANCZOS)
                self._banner_photo = ImageTk.PhotoImage(img)
                tk.Label(container, image=self._banner_photo, bg=PALETTE["surface"]).pack()
                return
            except Exception:
                pass
        tk.Label(
            container,
            text="Indian Railways\nLive Tracker",
            width=36,
            height=10,
            font=("Helvetica", 13, "bold"),
            bg=PALETTE["primary"],
            fg="#FFFFFF",
        ).pack()

    def _quick_lookup(self, train_no: str) -> None:
        self.train_entry.set_value(train_no)
        self._on_fetch_schedule()

    def _on_fetch_schedule(self) -> None:
        train_no = self.train_entry.get_value()
        date_str = self.date_entry.get_value() or date.today().strftime("%d-%m-%Y")

        if not train_no:
            messagebox.showwarning(
                "Missing Train Number",
                "Please enter a 5-digit train number.",
                parent=self.root,
            )
            return

        self.search_btn.configure(state=tk.DISABLED)
        self.schedule_status_var.set(f"Fetching schedule for train {train_no}...")

        def worker() -> None:
            try:
                result = self.client.fetch_schedule(train_no, date_str)
                self.root.after(0, lambda: self._render_schedule_result(result))
            except Exception as exc:
                self.root.after(0, lambda err=str(exc): self._on_schedule_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_schedule_error(self, message: str) -> None:
        self.search_btn.configure(state=tk.NORMAL)
        self.schedule_status_var.set(f"Lookup failed: {message}")
        messagebox.showerror("Schedule Error", message, parent=self.root)

    def _render_schedule_result(self, result: TrainScheduleResult) -> None:
        self.search_btn.configure(state=tk.NORMAL)
        self._last_schedule = result
        badge = "[DEMO] " if result.is_demo else "[LIVE] "
        self.schedule_status_var.set(
            f"{badge}{result.train_number} — {result.train_name} | "
            f"{result.source_station} -> {result.destination_station} | {result.status_message}"
        )

        for row_id in self.schedule_tree.get_children():
            self.schedule_tree.delete(row_id)

        for stop in result.stops:
            self.schedule_tree.insert(
                "",
                tk.END,
                values=(
                    stop.station_code,
                    stop.station_name,
                    stop.arrival_time,
                    stop.departure_time,
                    stop.halt_minutes,
                    stop.day,
                    stop.distance_km,
                    stop.platform,
                ),
            )

        self.raw_json_text.configure(state=tk.NORMAL)
        self.raw_json_text.delete("1.0", tk.END)
        self.raw_json_text.insert(tk.INSERT, json.dumps(result.to_dict(), indent=2))
        self.raw_json_text.configure(state=tk.DISABLED)

    def _toggle_schedule_view(self) -> None:
        if self._show_raw_json.get():
            self.schedule_tree.pack_forget()
            self.raw_json_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        else:
            self.raw_json_text.pack_forget()
            self.schedule_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _build_vision_tab(self, parent: tk.Frame) -> None:
        controls = tk.Frame(
            parent,
            bg=PALETTE["surface"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=20,
            pady=18,
        )
        controls.pack(fill=tk.X, pady=(8, 14))

        tk.Label(
            controls,
            text="Video File Path:",
            font=("Helvetica", 11, "bold"),
            bg=PALETTE["surface"],
            fg=PALETTE["text"],
        ).grid(row=0, column=0, sticky=tk.W, pady=6)

        self.video_path_var = tk.StringVar(value=self.config.default_source)
        ttk.Entry(controls, textvariable=self.video_path_var, width=56).grid(
            row=0, column=1, padx=10, pady=6, sticky=tk.EW
        )
        ttk.Button(controls, text="Browse...", command=self._browse_video).grid(
            row=0, column=2, pady=6
        )

        tk.Label(
            controls,
            text="YOLO Model:",
            font=("Helvetica", 11, "bold"),
            bg=PALETTE["surface"],
            fg=PALETTE["text"],
        ).grid(row=1, column=0, sticky=tk.W, pady=6)
        self.model_var = tk.StringVar(value=self.config.yolo_model)
        ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=("yolo26n.pt", "yolo26s.pt", "yolo11n.pt", "yolov8n.pt"),
            state="readonly",
            width=24,
        ).grid(row=1, column=1, sticky=tk.W, padx=10, pady=6)

        self.train_only_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls, text="Filter to COCO 'train' class only", variable=self.train_only_var
        ).grid(row=2, column=1, sticky=tk.W, padx=10, pady=4)

        self.save_output_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls,
            text="Export annotated video to outputs/tracked_output.mp4",
            variable=self.save_output_var,
        ).grid(row=3, column=1, sticky=tk.W, padx=10, pady=4)

        self.run_vision_btn = ttk.Button(
            controls,
            text="Run AI Detection & Tracking",
            command=self._on_run_vision,
            style="Accent.TButton",
        )
        self.run_vision_btn.grid(row=4, column=1, sticky=tk.W, padx=10, pady=(12, 4))
        controls.columnconfigure(1, weight=1)

        self.vision_log = scrolledtext.ScrolledText(
            parent,
            wrap=tk.WORD,
            font=("Courier", 10),
            bg="#0F172A",
            fg="#E2E8F0",
            padx=14,
            pady=14,
        )
        self.vision_log.pack(fill=tk.BOTH, expand=True)
        self.vision_log.insert(
            tk.INSERT,
            "Ready to run Ultralytics YOLO26 object tracking.\n"
            "Click 'Run AI Detection & Tracking' to process the selected video "
            "(press 'q' in preview window to stop early).\n",
        )
        self.vision_log.configure(state=tk.DISABLED)

    def _browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if selected:
            self.video_path_var.set(selected)

    def _append_vision_log(self, line: str) -> None:
        self.vision_log.configure(state=tk.NORMAL)
        self.vision_log.insert(tk.END, f"{line}\n")
        self.vision_log.see(tk.END)
        self.vision_log.configure(state=tk.DISABLED)

    def _on_run_vision(self) -> None:
        video_path = self.video_path_var.get().strip()
        model_path = self.model_var.get().strip()
        classes = [COCO_TRAIN_CLASS_ID] if self.train_only_var.get() else []
        out_path = Path("outputs/tracked_output.mp4") if self.save_output_var.get() else None

        self.run_vision_btn.configure(state=tk.DISABLED)
        self._append_vision_log(f"Starting tracking: source={video_path} model={model_path}...")

        def worker() -> None:
            try:
                tracker = TrainVideoTracker(
                    model_path=model_path,
                    confidence=self.config.yolo_confidence,
                    classes=classes,
                )
                summary = tracker.track_video(
                    video_path,
                    show=True,
                    output_path=out_path,
                    json_out="outputs/tracking_summary.json",
                )
                self.root.after(0, lambda s=summary: self._on_vision_complete(s))
            except Exception as exc:
                self.root.after(0, lambda err=str(exc): self._on_vision_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_vision_complete(self, summary: TrackingSummary) -> None:
        self.run_vision_btn.configure(state=tk.NORMAL)
        self._append_vision_log(json.dumps(summary.to_dict(), indent=2))

    def _on_vision_error(self, message: str) -> None:
        self.run_vision_btn.configure(state=tk.NORMAL)
        self._append_vision_log(f"ERROR: {message}")
        messagebox.showerror("Tracking Error", message, parent=self.root)


def launch_app() -> None:
    """Launch the Train Tracker desktop application."""
    root = tk.Tk()
    TrainTrackerApp(root)
    root.mainloop()
