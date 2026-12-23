"""
Smart Parking Management System - Tkinter arayüzü.

main.py bu dosyadan şunu çağırır:
    from src.gui import run_app

Akış (giriş ve çıkış aynı):
    görüntü seç -> detect_and_crop_plate -> segment_and_recognize -> veritabanı
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from src.char_recognizer import segment_and_recognize
from src.database import ParkingDatabase
from src.plate_detector import detect_and_crop_plate

# --------------------------------------------------------------------------
# Ayarlar
# --------------------------------------------------------------------------
WINDOW_TITLE = "Smart Parking Management System"
WINDOW_SIZE = "780x480"

COLOR_ENTRY = "#2e7d32"   # yeşil
COLOR_EXIT = "#c62828"    # kırmızı
COLOR_CLEAR = "#616161"   # koyu gri
COLOR_STATUS = "#1565c0"  # mavi
COLOR_WHITE = "#ffffff"

DEFAULT_STATUS = "Select an image to process entry or exit."

IMAGE_FILETYPES = [
    ("Image files", "*.jpg *.jpeg *.png *.bmp"),
    ("All files", "*.*"),
]

# Sütun sırası get_all_records() çıktısıyla birebir aynıdır:
# (plate, entry_t, exit_t, duration, fee, status)
# (başlık, genişlik) - toplam genişlik ~740px, pencereye (780) sığar.
COLUMNS = (
    ("plate", "Plate", 110),
    ("entry", "Entry Time", 170),
    ("exit", "Exit Time", 170),
    ("duration", "Min", 70),
    ("fee", "Fee (TL)", 100),
    ("status", "Status", 120),
)


class SmartParkingGUI:
    """Ana pencere ve tüm olay yöneticileri."""

    def __init__(self, root):
        self.root = root
        self.db = ParkingDatabase()

        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.resizable(False, False)

        self.status_var = tk.StringVar(value=DEFAULT_STATUS)

        self._build_header()
        self._build_buttons()
        self._build_status()
        self._build_table()

        self.load_records()

    # ----------------------------------------------------------------------
    # Arayüz kurulumu
    # ----------------------------------------------------------------------
    def _build_header(self):
        tk.Label(
            self.root, text=WINDOW_TITLE, font=("Arial", 18, "bold")
        ).pack(pady=(15, 10))

    def _build_buttons(self):
        """4 buton tek satırda, grid ile eşit genişlikte hizalanır."""
        frame = tk.Frame(self.root)
        frame.pack(pady=5)

        specs = [
            ("New Entry (Select Image)", COLOR_ENTRY, COLOR_WHITE, self.handle_entry),
            ("Vehicle Exit (Select Image)", COLOR_EXIT, COLOR_WHITE, self.handle_exit),
            ("Refresh Records", None, None, self.load_records),
            ("Clear Records", COLOR_CLEAR, COLOR_WHITE, self.handle_clear),
        ]

        for col, (text, bg, fg, command) in enumerate(specs):
            options = {
                "text": text,
                "command": command,
                "font": ("Arial", 9, "bold"),
                "width": 22,
                "height": 2,
                "cursor": "hand2",
            }
            if bg:
                options.update(bg=bg, fg=fg, activebackground=bg, activeforeground=fg)
            tk.Button(frame, **options).grid(row=0, column=col, padx=5, pady=5)

    def _build_status(self):
        tk.Label(
            self.root,
            textvariable=self.status_var,
            fg=COLOR_STATUS,
            font=("Arial", 11),
            wraplength=740,
        ).pack(pady=(8, 8))

    def _build_table(self):
        frame = tk.Frame(self.root)
        frame.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        column_ids = [c[0] for c in COLUMNS]
        self.tree = ttk.Treeview(frame, columns=column_ids, show="headings")

        for col_id, title, width in COLUMNS:
            self.tree.heading(col_id, text=title, anchor="center")
            self.tree.column(col_id, width=width, anchor="center", stretch=True)

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # ----------------------------------------------------------------------
    # Yardımcılar
    # ----------------------------------------------------------------------
    def _set_status(self, message):
        self.status_var.set(message)
        self.root.update_idletasks()

    def _select_image(self):
        """Dosya seçtirir. İptal edilirse None döner."""
        path = filedialog.askopenfilename(
            title="Select vehicle image", filetypes=IMAGE_FILETYPES
        )
        return path or None

    def _read_plate_from_image(self):
        """
        Görüntü seç -> plakayı bul -> karakterleri oku.
        Başarılıysa plaka metnini, iptal/başarısızlıkta None döner
        (başarısızlık nedeni durum çubuğuna yazılır).
        """
        path = self._select_image()
        if path is None:
            return None

        self._set_status("Processing image...")
        try:
            plate_img = detect_and_crop_plate(path)
            if plate_img is None:
                self._set_status("License plate not found in the image.")
                return None

            plate = segment_and_recognize(plate_img)
        except Exception as exc:  # beklenmeyen hata arayüzü çökertmesin
            self._set_status(f"Error while processing image: {exc}")
            return None

        if not plate:
            self._set_status("Plate found but characters could not be recognized.")
            return None
        return plate

    @staticmethod
    def _format_row(record):
        """
        (plate, entry_t, exit_t, duration, fee, status) -> tabloya yazılacak değerler.
        Sıra COLUMNS ile aynıdır; None değerler "-" olur.
        """
        plate, entry_t, exit_t, duration, fee, status = record
        return (
            plate,
            entry_t if entry_t else "-",
            exit_t if exit_t else "-",
            duration if duration is not None else "-",
            f"{fee:.2f}" if fee is not None else "-",
            status,
        )

    # ----------------------------------------------------------------------
    # Olay yöneticileri
    # ----------------------------------------------------------------------
    def handle_entry(self):
        plate = self._read_plate_from_image()
        if plate is None:
            return

        success, message = self.db.record_entry(plate)
        self._set_status(message)
        if success:
            self.load_records()

    def handle_exit(self):
        plate = self._read_plate_from_image()
        if plate is None:
            return

        success, result = self.db.record_exit(plate)
        if success:
            self._set_status(
                f"Vehicle {result['plate']} exited. "
                f"Duration: {result['duration_minutes']} min, "
                f"Fee: {result['fee']:.2f} TL"
            )
            self.load_records()
        else:
            self._set_status(str(result))

    def load_records(self):
        """Tabloyu veritabanından yeniler (kayıt silmez)."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        for record in self.db.get_all_records():
            self.tree.insert("", "end", values=self._format_row(record))

    def handle_clear(self):
        """Onay alıp tüm kayıtları siler. Sınıf düzeyinde ayrı bir metottur."""
        confirmed = messagebox.askyesno(
            "Clear Records",
            "All records will be permanently deleted.\nDo you want to continue?",
        )
        if not confirmed:
            return

        self.db.clear_all_records()
        self.load_records()
        self._set_status("All records have been cleared.")


def run_app():
    """main.py tarafından çağrılan başlatma fonksiyonu."""
    root = tk.Tk()
    SmartParkingGUI(root)
    root.mainloop()