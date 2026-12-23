"""
MarketDataRepository — every read/write against DuckDB lives here.

No SQL string may appear anywhere else in the codebase.
The module exposes a process-level singleton via get_repository(); tests may
replace it with _set_repository(repo) for isolation.
"""
from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from src.data.connection import ConnectionManager

log = logging.getLogger(__name__)

# ── F&O write-time sanity gate ────────────────────────────────────────────────
# A corrupt F&O session is invisible downstream. The expiry-cycle read is
# PEER-RELATIVE, so when a whole session is wrong every name is equally wrong,
# nothing looks like an outlier, and every guard in the analytics layer passes.
# 2026-08-27 landed with futures open interest 98.6% below the prior session and
# traded contracts 207x above it, and the board rendered it as a normal day at
# stale_days=0 -- the strongest trustworthiness claim the UI makes.
#
# FUTSTK open interest is the aggregate to test. Measured across the August 2026
# roll -- the most violent week of the cycle -- it moved at most ~4.5% session
# over session (1.770e10 -> 1.768e10 -> 1.687e10 -> 1.694e10), while OPTSTK OI
# legitimately falls ~37% at expiry and traded contracts legitimately swing 7x.
# So the band below is enormous next to real movement and still catches the
# observed failure by two orders of magnitude.
_FNO_OI_MIN_RATIO = 0.33
_FNO_OI_MAX_RATIO = 3.00

__all__ = [
    "MarketDataRepository",
    "get_repository",
    "_set_repository",
    "upsert_daily_data",
    "update_delivery_data",
    "upsert_sector_master",
    "upsert_fao_data",
    "upsert_fii_stats",
    "upsert_fno_bhavcopy",
    "upsert_index_data",
    "upsert_fpi_flows",
    "log_run",
    "get_latest_trade_date",
    "get_available_dates",
    "get_total_row_count",
    "get_dates_present",
    "query_dataframe",
]


class MarketDataRepository:
    """All DuckDB operations in one place — swap db_path to switch databases."""

    def __init__(self, db_path: str | Path) -> None:
        self._cm = ConnectionManager(db_path)

    @property
    def db_path(self) -> Path:
        return self._cm.db_path

    def raw_connection(self):
        """For Streamlit @st.cache_resource — caller closes."""
        return self._cm.raw_connection()

    # ── Writes ────────────────────────────────────────────────────────────────

    def upsert_daily_data(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        trade_date = df["trade_date"].iloc[0]
        with self._cm.transaction() as conn:
            conn.execute("DELETE FROM daily_data WHERE trade_date = ?", [trade_date])
            conn.register("_upsert_df", df)
            conn.execute("INSERT INTO daily_data SELECT * FROM _upsert_df")
        return len(df)

    def update_delivery_data(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        with self._cm.connect() as conn:
            conn.register("_deliv_df", df)
            conn.execute("""
                UPDATE daily_data d
                SET
                    deliv_qty = src.deliv_qty,
                    deliv_per = src.deliv_per
                FROM _deliv_df src
                WHERE d.trade_date = src.trade_date
                  AND d.symbol     = src.symbol
                  AND d.series     = src.series
            """)

    def upsert_sector_master(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        # Ensure all expected columns are present (back-fill optional ones)
        for col, default in [("category", ""), ("market_cap_category", "")]:
            if col not in df.columns:
                df = df.copy()
                df[col] = default
        with self._cm.connect() as conn:
            conn.register("_sector_df", df)
            conn.execute("""
                INSERT INTO sector_master
                    (symbol, company_name, sector, industry, category, market_cap_category, last_updated)
                SELECT
                    symbol, company_name, sector, industry, category, market_cap_category, last_updated
                FROM _sector_df
                ON CONFLICT (symbol) DO UPDATE SET
                    company_name        = excluded.company_name,
                    sector              = excluded.sector,
                    industry            = excluded.industry,
                    category            = excluded.category,
                    market_cap_category = excluded.market_cap_category,
                    last_updated        = excluded.last_updated
            """)

    def upsert_fao_data(self, df: pd.DataFrame) -> int:
        """Insert or replace F&O participant rows for the dates present in df."""
        if df.empty:
            return 0
        dates = df["trade_date"].unique().tolist()
        ph = ", ".join("?" * len(dates))
        with self._cm.transaction() as conn:
            conn.execute(f"DELETE FROM fao_participant WHERE trade_date IN ({ph})", dates)
            conn.register("_fao_df", df)
            conn.execute("""
                INSERT INTO fao_participant
                    (trade_date, client_type, data_type,
                     fut_idx_long, fut_idx_short, fut_stk_long, fut_stk_short,
                     opt_idx_call_long, opt_idx_call_short,
                     opt_idx_put_long,  opt_idx_put_short,
                     opt_stk_call_long, opt_stk_call_short,
                     opt_stk_put_long,  opt_stk_put_short,
                     total_long, total_short)
                SELECT
                    trade_date, client_type, data_type,
                    fut_idx_long, fut_idx_short, fut_stk_long, fut_stk_short,
                    opt_idx_call_long, opt_idx_call_short,
                    opt_idx_put_long,  opt_idx_put_short,
                    opt_stk_call_long, opt_stk_call_short,
                    opt_stk_put_long,  opt_stk_put_short,
                    total_long, total_short
                FROM _fao_df
            """)
        return len(df)

    def upsert_fii_stats(self, df: pd.DataFrame) -> int:
        """Insert or replace FII Derivatives Statistics rows for dates present in df."""
        if df.empty:
            return 0
        dates = df["trade_date"].unique().tolist()
        ph = ", ".join("?" * len(dates))
        with self._cm.transaction() as conn:
            conn.execute(f"DELETE FROM fii_derivatives_stats WHERE trade_date IN ({ph})", dates)
            conn.register("_fii_stats_df", df)
            conn.execute("""
                INSERT INTO fii_derivatives_stats
                    (trade_date, category, buy_contracts, sell_contracts,
                     buy_value_cr, sell_value_cr, oi_contracts, oi_value_cr)
                SELECT
                    trade_date, category, buy_contracts, sell_contracts,
                    buy_value_cr, sell_value_cr, oi_contracts, oi_value_cr
                FROM _fii_stats_df
            """)
        return len(df)

    def _check_fno_sanity(self, conn, df: pd.DataFrame) -> None:
        """Refuse an F&O session whose futures OI is implausible against the last one.

        Raises ValueError. Set FNO_SKIP_SANITY=1 to force a write through -- for a
        genuine market dislocation, or a deliberate backfill of a thin early date.
        """
        if os.environ.get("FNO_SKIP_SANITY"):
            return
        fut = df[df["instrument"] == "FUTSTK"] if "instrument" in df.columns else df
        if fut.empty or "open_interest" not in fut.columns:
            return
        for d, grp in fut.groupby("trade_date"):
            incoming = float(grp["open_interest"].sum())
            if incoming <= 0:
                continue
            # Two references, and the second matters as much as the first: an
            # upsert DELETEs the day before inserting it, so a bad re-fetch can
            # destroy a session that was already correct. Compare against the day
            # itself when it is already stored, and against the previous session
            # otherwise.
            row = conn.execute(
                """SELECT SUM(open_interest) FROM fno_bhavcopy
                   WHERE instrument = 'FUTSTK' AND trade_date = ?""",
                [d],
            ).fetchone()
            same_day = float(row[0]) if row and row[0] else 0.0
            row = conn.execute(
                """SELECT SUM(open_interest) FROM fno_bhavcopy
                   WHERE instrument = 'FUTSTK' AND trade_date = (
                       SELECT MAX(trade_date) FROM fno_bhavcopy
                       WHERE instrument = 'FUTSTK' AND trade_date < ?)""",
                [d],
            ).fetchone()
            prev_day = float(row[0]) if row and row[0] else 0.0

            ref, what = (same_day, "the stored copy of that day") if same_day > 0                 else (prev_day, "the previous session")
            if ref <= 0:                         # first session, or a backfill gap
                continue
            ratio = incoming / ref
            if not (_FNO_OI_MIN_RATIO <= ratio <= _FNO_OI_MAX_RATIO):
                raise ValueError(
                    f"F&O sanity gate: {d} futures OI is {ratio:.3f}x {what} "
                    f"({incoming:.4g} vs {ref:.4g}), outside "
                    f"[{_FNO_OI_MIN_RATIO}, {_FNO_OI_MAX_RATIO}]. Refusing the write "
                    f"-- a whole-session error is undetectable downstream. Re-fetch "
                    f"the file, or set FNO_SKIP_SANITY=1 if this move is real."
                )

    def upsert_fno_bhavcopy(self, df: pd.DataFrame) -> int:
        """Insert or replace FNO Bhavcopy rows for dates present in df."""
        if df.empty:
            return 0
        # NSE source file can have negative OI (roll adjustments); clip to 0
        if "open_interest" in df.columns:
            df = df.copy()
            df["open_interest"] = df["open_interest"].clip(lower=0)
        dates = df["trade_date"].unique().tolist()
        ph = ", ".join("?" * len(dates))
        with self._cm.transaction() as conn:
            self._check_fno_sanity(conn, df)     # before the DELETE -- see the gate above
            df = self._settle_to_prev_close(conn, df)
            conn.execute(f"DELETE FROM fno_bhavcopy WHERE trade_date IN ({ph})", dates)
            conn.register("_fno_df", df)
            conn.execute("""
                INSERT INTO fno_bhavcopy
                    (trade_date, instrument, symbol, expiry_date,
                     strike_price, option_type,
                     open_price, high_price, low_price, close_price, settle_price,
                     contracts, value_lacs, open_interest, chg_in_oi)
                SELECT
                    trade_date, instrument, symbol, expiry_date,
                    strike_price, option_type,
                    open_price, high_price, low_price, close_price, settle_price,
                    contracts, value_lacs, open_interest, chg_in_oi
                FROM _fno_df
            """)
        return len(df)

    @staticmethod
    def _settle_to_prev_close(conn, df: pd.DataFrame) -> pd.DataFrame:
        """Keep `settle_price` = the PREVIOUS session's close, whatever file it came from.

        The UDiFF parser maps PrvsClsgPric; the DAT fallback's column 9 is the SAME-day
        settlement, and two sessions (2025-10-01, 2026-11-23) were stored that way: every
        contract's move read as 0%. A session whose settle equals its own close on nearly
        every traded FUTURE is that case (options settle theoretically), and is rewritten from the stored previous session.
        A contract with no row there gets NULL: unknown, not "unchanged"."""
        need = {"trade_date", "instrument", "symbol", "expiry_date", "strike_price", "option_type",
                "settle_price", "close_price", "contracts"}
        if not need <= set(df.columns):
            return df
        out = []
        for d, g in df.groupby("trade_date", sort=False):
            t = g[(g["contracts"].fillna(0) > 0) & g["instrument"].str.startswith("FUT")]
            same = float(((t["settle_price"] - t["close_price"]).abs() < 0.005).mean()) if len(t) else 0.0
            if len(t) < 20 or same < 0.80:
                out.append(g)
                continue
            day = pd.Timestamp(d).date()
            prev = conn.execute("""
                SELECT instrument, symbol, expiry_date, strike_price, option_type, close_price AS _pc
                FROM fno_bhavcopy
                WHERE trade_date = (SELECT MAX(trade_date) FROM fno_bhavcopy WHERE trade_date < ?)
            """, [day]).df()
            if prev.empty:
                out.append(g)
                continue
            log.warning("F&O %s: settle_price is the same-day settlement on %.0f%% of traded futures "
                        "(fallback file) -- rewritten from the previous session's close", day, same * 100)
            key = ["instrument", "symbol", "expiry_date", "strike_price", "option_type"]
            prev["expiry_date"] = pd.to_datetime(prev["expiry_date"]).astype("datetime64[ns]")
            k = g[key].assign(expiry_date=pd.to_datetime(g["expiry_date"]).astype("datetime64[ns]"))
            pc = k.merge(prev, on=key, how="left")["_pc"].to_numpy()
            out.append(g.assign(settle_price=pc))
        return pd.concat(out, ignore_index=True) if out else df

    def upsert_fpi_flows(self, df: pd.DataFrame) -> int:
        """Upsert FPI NSDL flow rows. Overwrites any existing rows for the same (trade_date, category)."""
        if df.empty:
            return 0
        dates = df["trade_date"].unique().tolist()
        ph = ", ".join("?" * len(dates))
        with self._cm.transaction() as conn:
            conn.execute(f"DELETE FROM fpi_nsdl_flows WHERE trade_date IN ({ph})", dates)
            conn.register("_fpi_df", df)
            conn.execute("""
                INSERT INTO fpi_nsdl_flows
                    (trade_date, category, gross_purchase_cr, gross_sales_cr, net_investment_cr)
                SELECT
                    trade_date, category, gross_purchase_cr, gross_sales_cr, net_investment_cr
                FROM _fpi_df
            """)
        return len(df)

    def upsert_fii_dii_cash(self, df: pd.DataFrame) -> int:
        """Upsert FII/DII daily cash rows (one per trade_date). Overwrites by date."""
        if df.empty:
            return 0
        for c in ("fii_buy", "fii_sell", "fii_net", "dii_buy", "dii_sell", "dii_net", "source"):
            if c not in df.columns:
                df = df.copy(); df[c] = None
        dates = df["trade_date"].unique().tolist()
        ph = ", ".join("?" * len(dates))
        with self._cm.transaction() as conn:
            conn.execute(f"DELETE FROM fii_dii_cash WHERE trade_date IN ({ph})", dates)
            conn.register("_fiidii_df", df)
            conn.execute("""
                INSERT INTO fii_dii_cash
                    (trade_date, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net, source, last_updated)
                SELECT trade_date, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net, source, now()
                FROM _fiidii_df
            """)
        return len(df)

    def upsert_deals(self, df: pd.DataFrame, *,
                     clear_range: tuple | None = None) -> int:
        """Replace bulk/block deal rows for every (deal_type, trade_date) present in df.

        Delete-then-insert per date, not a PK upsert: the feed carries genuine
        duplicate rows (two identical trades reported separately) that must survive.

        clear_range=(start, end) additionally wipes that whole date span for the deal
        types present before inserting. Without it, a deal NSE later RETRACTS would
        live in the table forever: a date-keyed delete only touches dates the new pull
        still returns, so a date that lost all its rows is never cleaned.
        """
        if df.empty:
            return 0
        cols = ["trade_date", "deal_type", "symbol", "security_name",
                "client_name", "buy_sell", "quantity", "trade_price", "remarks"]
        df = df[cols]
        with self._cm.connect() as conn:
            conn.execute("BEGIN")
            for dtype, grp in df.groupby("deal_type"):
                if clear_range is not None:
                    conn.execute(
                        "DELETE FROM bulk_block_deals "
                        "WHERE deal_type = ? AND trade_date BETWEEN ? AND ?",
                        [dtype, clear_range[0], clear_range[1]],
                    )
                dates = grp["trade_date"].unique().tolist()
                ph = ", ".join("?" * len(dates))
                conn.execute(
                    f"DELETE FROM bulk_block_deals WHERE deal_type = ? AND trade_date IN ({ph})",
                    [dtype, *dates],
                )
            conn.register("_deals_df", df)
            conn.execute(f"""
                INSERT INTO bulk_block_deals ({", ".join(cols)}, loaded_at)
                SELECT {", ".join(cols)}, now() FROM _deals_df
            """)
            conn.execute("COMMIT")
        return len(df)

    def upsert_slb(self, bhav: pd.DataFrame, opos: pd.DataFrame) -> int:
        """Replace SLB bhavcopy + open-position rows for every trade_date present.

        Delete-by-date then insert, in one transaction, so a re-pull of a day NSE
        later corrected leaves no orphan series behind.
        """
        bcols = ["trade_date", "symbol", "series", "series_kind", "expiry_date",
                 "security_name", "prev_fee", "open_fee", "high_fee", "low_fee",
                 "close_fee", "life_high_fee", "life_low_fee", "quantity", "value", "trades"]
        ocols = ["trade_date", "symbol", "series", "series_kind", "open_qty"]
        n = 0
        with self._cm.connect() as conn:
            conn.execute("BEGIN")
            for table, df, cols in (("slb_bhavcopy", bhav, bcols),
                                    ("slb_open_positions", opos, ocols)):
                if df is None or df.empty:
                    continue
                df = df[cols]
                dates = df["trade_date"].unique().tolist()
                ph = ", ".join("?" * len(dates))
                conn.execute(f"DELETE FROM {table} WHERE trade_date IN ({ph})", dates)
                conn.register("_slb_df", df)
                conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) "
                             f"SELECT {', '.join(cols)} FROM _slb_df")
                conn.unregister("_slb_df")
                n += len(df)
            conn.execute("COMMIT")
        return n

    def upsert_slb_foreclosure(self, df: pd.DataFrame) -> int:
        """Insert-or-replace foreclosure notices keyed on (symbol, record_date)."""
        if df is None or df.empty:
            return 0
        cols = ["symbol", "record_date", "series_scope", "ex_date", "foreclosure_date",
                "shut_start", "shut_end", "description", "seen_on"]
        df = df.dropna(subset=["record_date"]).drop_duplicates(["symbol", "record_date"])[cols]
        with self._cm.connect() as conn:
            conn.register("_slbfc_df", df)
            conn.execute(f"INSERT OR REPLACE INTO slb_foreclosure ({', '.join(cols)}) "
                         f"SELECT {', '.join(cols)} FROM _slbfc_df")
        return len(df)

    def upsert_corp_actions(self, df: pd.DataFrame, start, end) -> int:
        """Replace every corporate action with an ex_date in [start, end] by df.

        Range-replace rather than key-upsert: NSE revises subjects and dates, and a
        withdrawn action must disappear rather than linger.
        """
        cols = ["symbol", "series", "subject", "ex_date", "record_date", "kind",
                "dividend", "share_factor"]
        with self._cm.connect() as conn:
            conn.execute("BEGIN")
            conn.execute("DELETE FROM corp_actions WHERE ex_date BETWEEN ? AND ?", [start, end])
            if df is not None and not df.empty:
                df = df.loc[df["ex_date"].notna(), cols]
                conn.register("_ca_df", df)
                conn.execute(f"INSERT INTO corp_actions ({', '.join(cols)}) "
                             f"SELECT {', '.join(cols)} FROM _ca_df")
            conn.execute("COMMIT")
        return 0 if df is None else len(df)

    def upsert_short_selling(self, df: pd.DataFrame) -> int:
        """Replace short-selling rows for every trade_date present in df."""
        if df.empty:
            return 0
        cols = ["trade_date", "symbol", "security_name", "quantity"]
        df = df[cols]
        dates = df["trade_date"].unique().tolist()
        ph = ", ".join("?" * len(dates))
        with self._cm.connect() as conn:
            conn.execute("BEGIN")
            conn.execute(f"DELETE FROM short_selling WHERE trade_date IN ({ph})", dates)
            conn.register("_ss_df", df)
            conn.execute(f"""
                INSERT INTO short_selling ({", ".join(cols)}, loaded_at)
                SELECT {", ".join(cols)}, now() FROM _ss_df
            """)
            conn.execute("COMMIT")
        return len(df)

    def replace_commodity_daily(self, df: pd.DataFrame) -> int:
        """Replace the whole history of every commodity present in `df`.

        Whole-series replace rather than a date upsert: the front-month series is
        rebuilt from scratch on every sync, and a late MCX correction or a
        backfilled hole can change which contract was front on an old date.
        """
        if df.empty:
            return 0
        cols = ["trade_date", "commodity", "symbol", "expiry_date", "close",
                "ret1", "turnover_cr"]
        df = df[cols]
        names = df["commodity"].unique().tolist()
        ph = ", ".join("?" * len(names))
        with self._cm.connect() as conn:
            conn.execute("BEGIN")
            conn.execute(f"DELETE FROM commodity_daily WHERE commodity IN ({ph})", names)
            conn.register("_cmd_df", df)
            conn.execute(f"""
                INSERT INTO commodity_daily ({", ".join(cols)}, synced_at)
                SELECT {", ".join(cols)}, now() FROM _cmd_df
            """)
            conn.execute("COMMIT")
        return len(df)

    def upsert_index_data(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        with self._cm.connect() as conn:
            conn.register("_idx_df", df)
            conn.execute("""
                INSERT INTO index_data
                    (trade_date, index_name, open_val, high_val, low_val, close_val,
                     prev_close, points_chg, pct_chg, volume, turnover_cr,
                     pe_ratio, pb_ratio, div_yield)
                SELECT
                    trade_date, index_name, open_val, high_val, low_val, close_val,
                    prev_close, points_chg, pct_chg, volume, turnover_cr,
                    pe_ratio, pb_ratio, div_yield
                FROM _idx_df
                ON CONFLICT (trade_date, index_name) DO UPDATE SET
                    open_val    = excluded.open_val,
                    high_val    = excluded.high_val,
                    low_val     = excluded.low_val,
                    close_val   = excluded.close_val,
                    prev_close  = excluded.prev_close,
                    points_chg  = excluded.points_chg,
                    pct_chg     = excluded.pct_chg,
                    volume      = excluded.volume,
                    turnover_cr = excluded.turnover_cr,
                    pe_ratio    = excluded.pe_ratio,
                    pb_ratio    = excluded.pb_ratio,
                    div_yield   = excluded.div_yield
            """)
        return len(df)

    def upsert_index_valuation(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        cols = ["trade_date", "index_name", "pe", "pb", "dy", "close_val", "tri"]
        df = df.reindex(columns=cols)
        with self._cm.connect() as conn:
            conn.register("_iv_df", df)
            conn.execute(f"""
                INSERT INTO index_valuation ({', '.join(cols)})
                SELECT {', '.join(cols)} FROM _iv_df
                ON CONFLICT (trade_date, index_name) DO UPDATE SET
                    pe = excluded.pe, pb = excluded.pb, dy = excluded.dy,
                    close_val = COALESCE(excluded.close_val, index_valuation.close_val),
                    tri = COALESCE(excluded.tri, index_valuation.tri)
            """)
        return len(df)

    def upsert_india_vix(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        df = df[["trade_date", "vix"]].dropna()
        with self._cm.connect() as conn:
            conn.register("_vix_df", df)
            conn.execute("""
                INSERT INTO india_vix_history SELECT trade_date, vix FROM _vix_df
                ON CONFLICT (trade_date) DO UPDATE SET vix = excluded.vix
            """)
        return len(df)

    def upsert_gsec_yield(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        df = df[["source", "month", "value"]]
        with self._cm.connect() as conn:
            conn.register("_gs_df", df)
            conn.execute("""
                INSERT INTO gsec_yield_monthly SELECT source, month, value FROM _gs_df
                ON CONFLICT (source, month) DO UPDATE SET value = excluded.value
            """)
        return len(df)

    def log_run(
        self,
        run_type: str,
        trade_date: Optional[datetime.date],
        status: str,
        rows_inserted: int = 0,
        error_message: Optional[str] = None,
        duration_seconds: float = 0.0,
    ) -> None:
        with self._cm.connect() as conn:
            conn.execute("""
                INSERT INTO run_log
                    (run_type, trade_date, status, rows_inserted, error_message, duration_seconds)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [run_type, trade_date, status, rows_inserted, error_message, duration_seconds])

    # ── Reads ─────────────────────────────────────────────────────────────────

    def get_latest_trade_date(self) -> Optional[datetime.date]:
        with self._cm.connect() as conn:
            row = conn.execute("SELECT MAX(trade_date) FROM daily_data").fetchone()
        return row[0] if row else None

    def get_available_dates(self, limit: int = 90) -> list[datetime.date]:
        # GROUP BY instead of DISTINCT: DuckDB DISTINCT+ORDER BY+LIMIT mis-fires
        with self._cm.connect() as conn:
            rows = conn.execute(
                "SELECT trade_date FROM daily_data GROUP BY trade_date ORDER BY trade_date DESC LIMIT ?",
                [limit],
            ).fetchall()
        return [r[0] for r in rows]

    def get_total_row_count(self) -> int:
        with self._cm.connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM daily_data").fetchone()
        return row[0] if row else 0

    def get_dates_present(self, dates: list[datetime.date]) -> set[datetime.date]:
        if not dates:
            return set()
        ph = ", ".join("?" * len(dates))
        with self._cm.connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT trade_date FROM daily_data WHERE trade_date IN ({ph})",
                dates,
            ).fetchall()
        return {r[0] for r in rows}

    def upsert_prediction(self, row: dict) -> None:
        """Insert or replace one prediction_log row (DELETE + INSERT — DuckDB safe)."""
        with self._cm.connect() as conn:
            conn.execute(
                "DELETE FROM prediction_log WHERE trade_date = ? AND fno_symbol = ?",
                [row["trade_date"], row["fno_symbol"]],
            )
            conn.execute("""
                INSERT INTO prediction_log (
                    trade_date, fno_symbol,
                    direction_pred, confidence_pred, composite_score, signal_count,
                    feat_pcr, feat_max_pain_dist, feat_carry,
                    feat_fii_net, feat_fii_5d_cumul, feat_fii_delta,
                    feat_vix, feat_vix_5d_chg, feat_breadth,
                    feat_hurst, feat_entropy, feat_oi_score,
                    hmm_state, memory_label,
                    spot_close, range_low, range_high, target_close, expected_move_pts,
                    actual_return, direction_actual, was_correct,
                    outcome_filled, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,now())
            """, [
                row["trade_date"], row["fno_symbol"],
                row.get("direction_pred"), row.get("confidence_pred"),
                row.get("composite_score"), row.get("signal_count"),
                row.get("feat_pcr"),          row.get("feat_max_pain_dist"),
                row.get("feat_carry"),
                row.get("feat_fii_net"),      row.get("feat_fii_5d_cumul"),
                row.get("feat_fii_delta"),
                row.get("feat_vix"),          row.get("feat_vix_5d_chg"),
                row.get("feat_breadth"),
                row.get("feat_hurst"),        row.get("feat_entropy"),
                row.get("feat_oi_score"),
                row.get("hmm_state"),         row.get("memory_label"),
                row.get("spot_close"),        row.get("range_low"),
                row.get("range_high"),        row.get("target_close"),
                row.get("expected_move_pts"),
                row.get("actual_return"),     row.get("direction_actual"),
                row.get("was_correct"),       row.get("outcome_filled", False),
            ])

    def get_unfilled_predictions(self) -> "pd.DataFrame":
        return self.query(
            "SELECT * FROM prediction_log WHERE outcome_filled = FALSE ORDER BY trade_date"
        )

    def fill_prediction_outcome(
        self,
        trade_date: datetime.date,
        fno_symbol: str,
        actual_return: float,
        direction_actual: str,
        was_correct: bool,
    ) -> None:
        with self._cm.connect() as conn:
            conn.execute("""
                UPDATE prediction_log
                SET actual_return = ?, direction_actual = ?,
                    was_correct = ?, outcome_filled = TRUE
                WHERE trade_date = ? AND fno_symbol = ?
            """, [actual_return, direction_actual, was_correct, trade_date, fno_symbol])

    def get_filled_predictions(self, fno_symbol: str, limit: int = 500, before=None) -> "pd.DataFrame":
        """Newest filled rows first; `before` = only predictions dated strictly earlier."""
        return self.query("""
            SELECT * FROM prediction_log
            WHERE fno_symbol = ? AND outcome_filled = TRUE AND (? IS NULL OR trade_date < ?)
            ORDER BY trade_date DESC
            LIMIT ?
        """, [fno_symbol, before, before, limit])

    def get_distinct_dates(self, table: str) -> set[datetime.date]:
        """All distinct trade_dates present in any table. Used for gap detection."""
        with self._cm.connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT trade_date FROM {table}"
            ).fetchall()
        return {r[0].date() if hasattr(r[0], "date") else r[0] for r in rows}

    def execute_ddl(self, *statements: str) -> None:
        """Execute DDL statements (CREATE/ALTER TABLE, CREATE INDEX) in one connection."""
        with self._cm.connect() as conn:
            for sql in statements:
                conn.execute(sql)

    def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        with self._cm.connect() as conn:
            if params:
                return conn.execute(sql, params).df()
            return conn.execute(sql).df()


# ── Module-level singleton ────────────────────────────────────────────────────

_repository: MarketDataRepository | None = None


def get_repository() -> MarketDataRepository:
    """Return the process-wide repository.  Replace with _set_repository() in tests."""
    global _repository
    if _repository is None:
        from src.core.config import get_config
        _repository = MarketDataRepository(get_config().database.resolved_path)
    return _repository


def _set_repository(repo: MarketDataRepository | None) -> None:
    """Override the singleton — for test isolation only."""
    global _repository
    _repository = repo


# ── Backward-compatible module-level wrappers ─────────────────────────────────
# Analytics and ingestion layers call these directly.

def upsert_daily_data(df: pd.DataFrame) -> int:
    return get_repository().upsert_daily_data(df)


def update_delivery_data(df: pd.DataFrame) -> None:
    return get_repository().update_delivery_data(df)


def upsert_sector_master(df: pd.DataFrame) -> None:
    return get_repository().upsert_sector_master(df)


def upsert_fao_data(df: pd.DataFrame) -> int:
    return get_repository().upsert_fao_data(df)


def upsert_fii_stats(df: pd.DataFrame) -> int:
    return get_repository().upsert_fii_stats(df)


def upsert_fno_bhavcopy(df: pd.DataFrame) -> int:
    return get_repository().upsert_fno_bhavcopy(df)


def upsert_fpi_flows(df: pd.DataFrame) -> int:
    return get_repository().upsert_fpi_flows(df)


def upsert_index_data(df: pd.DataFrame) -> int:
    return get_repository().upsert_index_data(df)


def upsert_deals(df: pd.DataFrame, *, clear_range: tuple | None = None) -> int:
    return get_repository().upsert_deals(df, clear_range=clear_range)


def upsert_short_selling(df: pd.DataFrame) -> int:
    return get_repository().upsert_short_selling(df)


def upsert_slb(bhav: pd.DataFrame, opos: pd.DataFrame) -> int:
    return get_repository().upsert_slb(bhav, opos)


def upsert_slb_foreclosure(df: pd.DataFrame) -> int:
    return get_repository().upsert_slb_foreclosure(df)


def upsert_corp_actions(df: pd.DataFrame, start, end) -> int:
    return get_repository().upsert_corp_actions(df, start, end)


def upsert_index_valuation(df: pd.DataFrame) -> int:
    return get_repository().upsert_index_valuation(df)


def upsert_india_vix(df: pd.DataFrame) -> int:
    return get_repository().upsert_india_vix(df)


def upsert_gsec_yield(df: pd.DataFrame) -> int:
    return get_repository().upsert_gsec_yield(df)


def log_run(
    run_type: str,
    trade_date: Optional[datetime.date],
    status: str,
    rows_inserted: int = 0,
    error_message: Optional[str] = None,
    duration_seconds: float = 0.0,
) -> None:
    return get_repository().log_run(
        run_type, trade_date, status, rows_inserted, error_message, duration_seconds
    )


def get_latest_trade_date() -> Optional[datetime.date]:
    return get_repository().get_latest_trade_date()


def get_available_dates(limit: int = 90) -> list[datetime.date]:
    return get_repository().get_available_dates(limit)


def get_total_row_count() -> int:
    return get_repository().get_total_row_count()


def get_dates_present(dates: list[datetime.date]) -> set[datetime.date]:
    return get_repository().get_dates_present(dates)


def query_dataframe(sql: str, params: list | None = None) -> pd.DataFrame:
    return get_repository().query(sql, params)
