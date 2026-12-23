"""
Smart Parking Management System - SQLite veritabanı katmanı.

gui.py bu dosyayı şöyle kullanır:
    from src.database import ParkingDatabase
    self.db = ParkingDatabase()

Tablo: parking_records
    id, plate, entry_time, exit_time, duration_minutes, fee, status
    status: "INSIDE" (içeride) | "EXITED" (çıkış yaptı)
"""
import math
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Ayarlar (ücret tarifesini buradan değiştirebilirsin)
# --------------------------------------------------------------------------
FIRST_HOUR_FEE = 50.0        # ilk 1 saat sabit ücret (TL)
ADDITIONAL_HOUR_FEE = 25.0   # sonraki her saat veya kesri için (TL)

STATUS_INSIDE = "INSIDE"
STATUS_EXITED = "EXITED"

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = "data/parking.db"


# --------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# --------------------------------------------------------------------------
def calculate_fee(duration_minutes):
    """
    Kademeli ücret: ilk saat sabit, sonraki her saat (kesirler yukarı yuvarlanır) ek ücret.
    Örnekler: 1-60 dk -> 50, 61-120 dk -> 75, 121-180 dk -> 100.
    """
    hours = math.ceil(duration_minutes / 60.0)
    extra_hours = max(0, hours - 1)
    return float(FIRST_HOUR_FEE + extra_hours * ADDITIONAL_HOUR_FEE)


def _clean_plate(plate):
    """Plakayı kayıttan önce temizler: baştaki/sondaki boşluklar silinir, büyük harfe çevrilir."""
    return (plate or "").strip().upper()


class ParkingDatabase:
    """Otopark giriş/çıkış kayıtlarını SQLite'ta tutar."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        path = Path(db_path)
        if not path.is_absolute():
            # Göreli yol proje köküne göre çözülür; uygulama hangi klasörden
            # başlatılırsa başlatılsın aynı veritabanı kullanılır.
            path = PROJECT_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)  # data/ yoksa oluştur
        self.db_path = str(path)
        self._create_table()

    # ----------------------------------------------------------------------
    # Bağlantı yönetimi
    # ----------------------------------------------------------------------
    def _connect(self):
        """
        Her işlem için kısa ömürlü bağlantı açar.
        `with sqlite3.connect(...)` tek başına bağlantıyı KAPATMAZ (sadece commit/rollback
        yapar); Windows'ta dosya kilidi kalmasın diye closing() ile sarılır.
        """
        return closing(sqlite3.connect(self.db_path))

    def _create_table(self):
        with self._connect() as conn, conn:  # dıştaki: kapat, içteki: commit/rollback
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parking_records (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate            TEXT NOT NULL,
                    entry_time       TEXT NOT NULL,
                    exit_time        TEXT,
                    duration_minutes INTEGER,
                    fee              REAL,
                    status           TEXT NOT NULL
                )
                """
            )

    # ----------------------------------------------------------------------
    # Giriş
    # ----------------------------------------------------------------------
    def record_entry(self, plate):
        """Yeni giriş kaydı açar. -> (success: bool, message: str)"""
        plate = _clean_plate(plate)
        if not plate:
            return False, "Invalid plate."

        with self._connect() as conn, conn:
            active = conn.execute(
                "SELECT id FROM parking_records WHERE plate = ? AND status = ? LIMIT 1",
                (plate, STATUS_INSIDE),
            ).fetchone()
            if active is not None:
                return False, f"Vehicle {plate} is already inside."

            conn.execute(
                "INSERT INTO parking_records (plate, entry_time, status) VALUES (?, ?, ?)",
                (plate, datetime.now().strftime(TIME_FORMAT), STATUS_INSIDE),
            )
        return True, f"Entry recorded for {plate}."

    # ----------------------------------------------------------------------
    # Çıkış
    # ----------------------------------------------------------------------
    def record_exit(self, plate):
        """
        Aktif kaydı kapatır, süreyi ve ücreti hesaplar.
        -> (True, {"plate", "duration_minutes", "fee"}) ya da (False, hata_mesajı)
        """
        plate = _clean_plate(plate)
        if not plate:
            return False, "Invalid plate."

        with self._connect() as conn, conn:
            row = conn.execute(
                "SELECT id, entry_time FROM parking_records "
                "WHERE plate = ? AND status = ? ORDER BY id DESC LIMIT 1",
                (plate, STATUS_INSIDE),
            ).fetchone()
            if row is None:
                return False, f"No active parking record found for {plate}."

            record_id, entry_time_str = row
            now = datetime.now()
            entry_time = datetime.strptime(entry_time_str, TIME_FORMAT)

            # Saniye cinsinden süre, dakikaya YUKARI yuvarlanır; en az 1 dakika.
            elapsed_seconds = (now - entry_time).total_seconds()
            duration_minutes = max(1, math.ceil(elapsed_seconds / 60.0))
            fee = calculate_fee(duration_minutes)

            conn.execute(
                "UPDATE parking_records "
                "SET exit_time = ?, duration_minutes = ?, fee = ?, status = ? "
                "WHERE id = ?",
                (now.strftime(TIME_FORMAT), duration_minutes, fee, STATUS_EXITED, record_id),
            )

        return True, {"plate": plate, "duration_minutes": duration_minutes, "fee": fee}

    # ----------------------------------------------------------------------
    # Listeleme ve silme
    # ----------------------------------------------------------------------
    def get_all_records(self):
        """
        Tüm kayıtlar, en yeni üstte. Sütun sırası gui.py tablosuyla birebir aynıdır:
        (plate, entry_time, exit_time, duration_minutes, fee, status)
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT plate, entry_time, exit_time, duration_minutes, fee, status "
                "FROM parking_records ORDER BY id DESC"
            ).fetchall()
        return rows

    def clear_all_records(self):
        """Tüm kayıtları siler ("Clear Records" butonu)."""
        with self._connect() as conn, conn:
            conn.execute("DELETE FROM parking_records")