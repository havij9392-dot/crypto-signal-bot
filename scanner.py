"""
Live signal engine, 4h.

The strategy is the winner of the 56-strategy sweep (see sweep.py and
reports/strategy_sweep.csv):

    EMA20 crosses EMA50 on 4h, price on the correct side of EMA200,
    and Bitcoin itself must agree (close above/below its own 4h EMA200).

Measured on 138 symbols over 2 years, with real fees and slippage:
    3709 trades · 39.3% win · PF 1.27 · +0.143R per trade
    in-sample +0.114R · out-of-sample +0.191R  (out-of-sample is higher)
    92 of 138 symbols individually profitable
    still +0.100R after deleting the 10 best-contributing symbols

Exit: stop 2.5 x ATR, target 3R, give up after 60 bars (10 days).

The signal function is imported from strategies.py, so what runs live is
literally the same code the backtest measured. Runs are idempotent: one signal
per candle close, tracked in state/last_signals.json.

Each signal goes to every subscribed user, sized from that user's own capital,
and is written into the paper book so the strategy builds a real track record.

Usage:
    python scanner.py           # scan and print
    python scanner.py --send    # scan, broadcast and record
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd

import account
import committee
import papertrade
import users
from config import (
    INTERVAL,
    LOOKBACK_DAYS,
    MAX_OPEN_TRADES,
    MIN_STOP_PCT,
    MIN_TURNOVER_USD,
    PAPER_BANNER,
    RR,
    SL_ATR,
    WORKERS,
    to_tehran,
)
from features import add_all
from notify import send
from okx import fetch_klines, top_symbols, volumes
from strategies import ema_cross_20_50

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = os.path.join(HERE, "state")
STATE_FILE = os.path.join(STATE_DIR, "last_signals.json")

REGIME_INTERVAL = "4h"
REGIME_DAYS = 200

# Tag put on every message that goes to the public channel, so readers can tell
# crypto signals apart from forex signals posted by the other bot.
CRYPTO_TAG = "#کریپتو"


def channel_ids() -> list[str]:
    """Channel destinations that get a tagged copy of every crypto signal.

    Read from TELEGRAM_CHANNEL_ID (comma separated, e.g. "-1001234567890").
    Empty means the old behaviour: signals only go to registered users.
    """
    if not os.environ.get("TELEGRAM_CHANNEL_ID"):
        from notify import load_env_file

        load_env_file()
    raw = os.environ.get("TELEGRAM_CHANNEL_ID", "")
    return [part.strip() for part in raw.split(",") if part.strip()]

SIGNAL_KEYBOARD = {
    "inline_keyboard": [
        [
            {"text": "💰 سرمایه", "callback_data": "m:cap"},
            {"text": "📊 وضعیت", "callback_data": "m:status"},
        ]
    ]
}


def candles_to_frame(raw: list[list]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "open_time": [
                datetime.fromtimestamp(int(row[0]) / 1000, tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M"
                )
                for row in raw
            ],
            "open": [float(row[1]) for row in raw],
            "high": [float(row[2]) for row in raw],
            "low": [float(row[3]) for row in raw],
            "close": [float(row[4]) for row in raw],
            "volume": [float(row[5]) for row in raw],
        }
    )
    return add_all(frame)


def btc_regime() -> tuple[int, float]:
    """Bitcoin's direction, and how far it sits from its own EMA200 in ATR.

    The regime agent needs the distance: being 0.1 ATR above the average is not
    the same statement as being 3 ATR above it.
    """
    frame = candles_to_frame(fetch_klines("BTCUSDT", REGIME_INTERVAL, REGIME_DAYS))
    close = float(frame["close"].iloc[-1])
    ema200 = float(frame["ema200"].iloc[-1])
    atr = float(frame["atr"].iloc[-1])
    gap = (close - ema200) / atr if atr > 0 else 0.0
    return (1 if close > ema200 else -1), gap


def build_plan(
    symbol: str, frame: pd.DataFrame, side: int, candle_offset: int = -1
) -> dict | None:
    """Entry and stop come from the live bar; the label comes from the signal bar.

    For a normal signal both are the same candle. When a scan was delayed past
    the next close, candle_offset is -2: the cross happened one candle ago, but
    the price the user can actually get is the current one.
    """
    price = float(frame["close"].iloc[-1])
    atr = float(frame["atr"].iloc[-1])
    risk = SL_ATR * atr
    stop_pct = risk / price * 100

    if stop_pct < MIN_STOP_PCT:
        return None

    return {
        "symbol": symbol,
        "side": side,
        "price": price,
        "stop_pct": stop_pct,
        "target_pct": RR * risk / price * 100,
        "rsi": float(frame["rsi"].iloc[candle_offset]),
        "candle": frame["open_time"].iloc[candle_offset],
        "late": candle_offset != -1,
        "max_lev": account.safe_leverage(stop_pct),
        "loss_at_max_lev": min(100.0, stop_pct * account.safe_leverage(stop_pct)),
    }


def sizing_block(plan: dict, user: dict | None) -> str:
    if not user:
        return (
            "───────────────\n"
            f"اهرم: حداکثر {plan['max_lev']}× · "
            f"اگر حد ضرر بخورد {plan['loss_at_max_lev']:.0f}٪ مارجین\n"
        )

    capital = float(user.get("capital") or 0)
    if capital <= 0:
        return (
            "───────────────\n"
            f"اهرم: حداکثر {plan['max_lev']}× · "
            f"اگر حد ضرر بخورد {plan['loss_at_max_lev']:.0f}٪ مارجین\n"
            "برای حجم و مارجین، دکمه «💰 سرمایه» را بزن\n"
        )

    size = account.size_for(user, plan["stop_pct"])
    if not size:
        return "───────────────\n"

    brake = " 🔻ترمز افت" if size["braked"] else ""
    if size["mode"] == "margin":
        head = (
            f"💵 <b>سرمایه:</b> ${capital:,.0f} · "
            f"مارجین ثابت ${size['margin']:,.0f}{brake}\n"
        )
    else:
        head = (
            f"💵 <b>سرمایه:</b> ${capital:,.0f} · "
            f"ریسک {size['risk_pct']:.2f}٪{brake} = ${size['risk_usd']:,.0f}\n"
        )

    body = (
        head
        + f"<b>حجم پوزیشن:</b> ${size['notional']:,.0f}\n"
        + f"<b>اهرم:</b> {size['leverage']}× · <b>مارجین:</b> ${size['margin']:,.0f}"
        + f" ({size['margin_pct']:.1f}٪ حساب)\n"
        + f"<b>اگر حد ضرر بخورد:</b> −${size['risk_usd']:,.0f}"
        + f" ({size['risk_pct']:.1f}٪ حساب)\n"
    )

    if size["risk_pct"] > account.WARN_RISK_PCT:
        body += (
            f"⚠️ این معامله {size['risk_pct']:.1f}٪ حساب را در معرض خطر می‌گذارد — "
            "بالای ۳٪ است\n"
        )
    return "───────────────\n" + body


def committee_block(plan: dict) -> str:
    """The team's reasoning, one line per member."""
    decision = plan.get("decision") or plan.get("committee")
    if not decision:
        return ""

    votes = decision["votes"]
    head = f"🏛 <b>هیئت ورود:</b> {decision['approved']} از {len(votes)} موافق"
    lines = [head]
    for vote in votes:
        if vote["vote"] == committee.VETO:
            mark = "⛔"
        elif vote["vote"] == committee.APPROVE:
            mark = "✅"
        else:
            mark = "▫️"
        lines.append(f"{mark} {vote['name']}: {vote['reason']}")
    return "\n".join(lines) + "\n"


def format_message(plan: dict, user: dict | None = None, tag: str | None = None) -> str:
    arrow = "🟢 خرید (لانگ)" if plan["side"] > 0 else "🔴 فروش (شورت)"
    prefix = f"{tag} " if tag else ""

    volume = plan.get("volume_usd")
    if volume is None:
        volume_line = ""
    elif volume >= 1_000_000:
        volume_line = f"<b>حجم ۲۴ ساعته:</b> ${volume / 1_000_000:,.1f}M\n"
    else:
        volume_line = f"<b>حجم ۲۴ ساعته:</b> ${volume / 1_000:,.0f}K\n"

    thin = ""
    if volume is not None and volume < 5_000_000:
        thin = "⚠️ نقدشوندگی پایین — با حجم کم وارد شو\n"

    if plan.get("late"):
        thin += "⚠️ این ستاپ از کندل قبلی است — اسکن دیر رسید\n"

    return (
        f"{prefix}🔔 <b>سیگنال {plan['symbol']}</b>\n"
        "───────────────\n"
        f"<b>جهت:</b> {arrow}\n"
        f"<b>قیمت ورود:</b> {plan['price']:,.6f}\n"
        f"<b>حد ضرر:</b> −{plan['stop_pct']:.2f}٪\n"
        f"<b>حد سود:</b> +{plan['target_pct']:.2f}٪\n"
        "───────────────\n"
        f"{volume_line}"
        f"کندل ۴ ساعته بسته‌شده در <b>{to_tehran(plan['candle'], 4)}</b> تهران"
        f" · RSI {plan['rsi']:.0f}\n"
        f"{sizing_block(plan, user)}"
        f"{thin}"
        "───────────────\n"
        f"{committee_block(plan)}"
        "───────────────\n"
        f"{PAPER_BANNER}"
    )


def closed_message(trade: dict, risk_usd: float | None = None, tag: str | None = None) -> str:
    prefix = f"{tag} " if tag else ""
    reason = {
        "target": "✅ حد سود خورد",
        "stop": "🛑 حد ضرر خورد",
        "timeout": "⏳ زمان تمام شد",
    }.get(trade["reason"], trade["reason"])
    mark = "🟢" if trade["r"] > 0 else "🔴"
    arrow = "▲" if trade["side"] > 0 else "▼"

    money_line = ""
    if risk_usd:
        pnl = trade["r"] * risk_usd
        sign = "+" if pnl >= 0 else "−"
        money_line = f"<b>سود/زیان تو:</b> {sign}${abs(pnl):,.0f}\n"

    r_text = f"{trade['r']:+.2f}R".replace("-", "−")

    return (
        f"{prefix}{mark} <b>بسته شد — {trade['symbol']}</b> {arrow}\n"
        "───────────────\n"
        f"<b>نتیجه:</b> {reason}\n"
        f"<b>بازده:</b> {r_text}\n"
        f"{money_line}"
        f"<b>کندل بسته:</b> {to_tehran(trade['closed'], 4)} تهران\n"
        "───────────────\n"
        f"{PAPER_BANNER}"
    )


def announce_close(trade: dict, recipients: list, do_send: bool = False) -> int:
    """Reply the outcome under each user's own copy of the signal.

    The anchor is the message_id captured when the signal was delivered, so the
    result shows up in the same thread and the user does not have to match two
    separate messages. A trade booked before this existed has no anchor and
    falls back to a plain broadcast.
    """
    anchors = trade.get("recipients") or {}
    channels = set(channel_ids())

    if not do_send:
        print(closed_message(trade).replace("<b>", "").replace("</b>", ""))
        return 0

    if not anchors:
        sent = 0
        for chat_id, _ in recipients:
            if send(closed_message(trade), chat_id=chat_id):
                sent += 1
        for chat_id in channel_ids():
            if send(closed_message(trade, tag=CRYPTO_TAG), chat_id=chat_id):
                sent += 1
        return sent

    sent = 0
    for chat_id, anchor in anchors.items():
        tag = CRYPTO_TAG if str(chat_id) in channels else None
        text = closed_message(trade, anchor.get("risk_usd"), tag=tag)
        if send(text, chat_id=chat_id, reply_to=anchor.get("message_id")):
            sent += 1
    return sent


def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {}
    with open(STATE_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def save_state(state: dict) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, ensure_ascii=False)


def write_heartbeat(symbols: int, signals: int, regime: int, blocked: int = 0,
                    breadth: float | None = None) -> None:
    """A timestamp the bot can read, so a dead scanner is visible in the chat."""
    payload = {
        "last_scan": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbols": symbols,
        "signals": signals,
        "blocked": blocked,
        "regime": regime,
        "breadth": round(breadth, 3) if breadth is not None else None,
    }
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, "heartbeat.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def scan_one(symbol: str, regime: int, context: dict) -> tuple[dict | None, bool | None]:
    """Return (plan or None, is this symbol above its own EMA200?).

    The second value feeds the breadth agent: it needs the whole market, so every
    symbol has to report in, not just the ones that produced a signal.
    """
    frame = candles_to_frame(fetch_klines(symbol, INTERVAL, LOOKBACK_DAYS))
    if len(frame) < 220:
        return None, None

    above = bool(frame["close"].iloc[-1] > frame["ema200"].iloc[-1])
    signals = ema_cross_20_50(frame)

    # A scan delayed past the next close would silently lose the cross, because
    # only the newest candle was ever read. Look one candle back before giving
    # up - GitHub regularly runs these jobs an hour late.
    for offset in (-1, -2):
        side = int(signals.iloc[offset])
        if side != 0 and side == regime:
            plan = build_plan(symbol, frame, side, offset)
            if plan:
                # the committee votes at the signal bar, so it sees exactly what
                # was known when the cross happened
                plan["committee"] = committee.judge(frame, len(frame) + offset, side)
                return plan, above
    return None, above


def main(argv: list[str]) -> int:
    do_send = "--send" in argv

    data = users.load()
    recipients = users.subscribers(data)
    print(f"users: {len(data['users'])} registered, {len(recipients)} subscribed")
    print(f"channel: {len(channel_ids())} destination(s)")

    # 1. move the paper book forward before anything else, so a trade that
    #    closed in the last 4 hours is reported in this run
    book = papertrade.load()
    closed = papertrade.update(book)
    for trade in closed:
        print(f"  paper {trade['symbol']:<12} {trade['reason']:<8} {trade['r']:+.2f}R")
        announce_close(trade, recipients, do_send)
    # Saved only after the results went out. If the run dies in between, the
    # trade is still open in the file, so the next scan replays the result - a
    # duplicate is better than a result nobody ever hears about.
    papertrade.save(book)

    print("checking market regime...")
    regime, btc_gap = btc_regime()
    context = {"btc_gap_atr": btc_gap}
    print(
        f"BTC regime: {'bullish (longs only)' if regime > 0 else 'bearish (shorts only)'}"
        f" · {btc_gap:+.2f} ATR from EMA200"
    )

    symbols = top_symbols()

    try:
        turnover = volumes()
    except Exception as exc:  # noqa: BLE001 - fall back to scanning everything
        print(f"turnover lookup failed ({exc}), scanning the full list")
        turnover = {}

    if turnover:
        liquid = [
            s for s in symbols if turnover.get(s[: -len("USDT")], 0) >= MIN_TURNOVER_USD
        ]
        print(
            f"liquidity filter: {len(liquid)}/{len(symbols)} symbols "
            f"above ${MIN_TURNOVER_USD / 1_000_000:.0f}M daily turnover"
        )
        symbols = liquid

    print(f"scanning {len(symbols)} symbols on {INTERVAL}...")

    plans: list[dict] = []
    above_count = 0
    sampled = 0
    failures = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(scan_one, symbol, regime, context): symbol for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                plan, above = future.result()
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the scan
                failures += 1
                print(f"  {symbol:<12} failed: {exc}")
                continue
            if above is not None:
                sampled += 1
                above_count += 1 if above else 0
            if plan:
                plans.append(plan)

    breadth = above_count / sampled if sampled else None
    if breadth is not None:
        print(f"breadth: {breadth * 100:.0f}% of {sampled} symbols above their EMA200")

    state = load_state()
    plans.sort(key=lambda item: item["symbol"])

    for plan in plans:
        plan["volume_usd"] = turnover.get(plan["symbol"][: -len("USDT")])

    found = 0
    blocked = 0

    for plan in plans:
        symbol = plan["symbol"]
        if state.get(symbol) == plan["candle"]:
            print(f"  {symbol:<12} duplicate for {plan['candle']}, skipped")
            continue

        # the market-wide and book-wide members vote here, because they need the
        # finished scan and the open book rather than one symbol's frame
        decision = committee.add_votes(
            plan["committee"],
            [
                committee.breadth(breadth, plan["side"], committee.PARAMS),
                committee.liquidity(plan["volume_usd"], MIN_TURNOVER_USD),
                committee.exposure(book["open"], plan["side"], MAX_OPEN_TRADES),
            ],
        )
        plan["decision"] = decision

        if not decision["pass"]:
            blocked += 1
            why = "، ".join(b["name"] for b in decision["blockers"])
            print(f"  {symbol:<12} BLOCKED by {why}")
            continue

        found += 1
        print(f"  {symbol:<12} SIGNAL {'LONG' if plan['side'] > 0 else 'SHORT'}"
              f" · committee {decision['approved']}/{len(decision['votes'])}")

        if do_send:
            anchors: dict[str, dict] = {}
            for chat_id, user in recipients:
                message_id = send(
                    format_message(plan, user),
                    chat_id=chat_id,
                    keyboard=SIGNAL_KEYBOARD,
                )
                if not message_id:
                    continue
                size = account.size_for(user, plan["stop_pct"])
                anchors[chat_id] = {
                    "message_id": message_id,
                    "risk_usd": round(size["risk_usd"], 2) if size else None,
                }

            # public channel copies: one generic message with the crypto tag,
            # anchored too so the close result lands under it
            for channel_id in channel_ids():
                message_id = send(
                    format_message(plan, None, tag=CRYPTO_TAG),
                    chat_id=channel_id,
                )
                if message_id:
                    anchors[channel_id] = {"message_id": message_id, "risk_usd": None}

            delivered = len(anchors)
            if delivered:
                state[symbol] = plan["candle"]
                save_state(state)
                # only a signal somebody actually received belongs in the book,
                # and it carries the anchors its result will be replied under
                papertrade.record(book, plan, anchors)
            else:
                print(f"  {symbol:<12} nobody received it, will retry next scan")
            print(f"  {symbol:<12} sent to {delivered}/{len(recipients)} user(s)")
        else:
            print(format_message(plan).replace("<b>", "").replace("</b>", ""))

    papertrade.save(book)
    write_heartbeat(len(symbols), found, regime, blocked, breadth)

    print(
        f"\nscan finished - {found} new signal(s), {blocked} blocked by the committee, "
        f"{len(symbols)} symbols checked, {failures} failed, "
        f"{len(closed)} paper trade(s) closed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
