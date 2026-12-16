"""Solana 1H bars bot: probe basket, then depth-capped momentum rotation.

Cold-start design for a 72-hour forward window with no warm-up history:
  1. Bar 0: buy a small equal-weight probe across the whole universe
     (25% of equity in total), so an immediate uptrend is not missed
     while history is still too short to rank anything.
  2. From bar 12, every 12 bars: rank symbols by a blended log-return
     momentum score (3h/6h/12h/24h, weights 1/2/2/1). Hold at most the
     top 4 whose score clears +2%; everything else is sold. A held
     symbol ranked 5th with a near-zero score is kept (hysteresis) to
     avoid paying round-trip costs on noise.
  3. Position size is capped three ways: 24.5% of equity (under the
     25% harness cap), an equal share of equity across targets, and a
     pool-depth cap so the modelled price impact of one order stays
     near 5 bps -- shallow memecoin pools are bought smaller than SOL.
     A 4%-of-equity no-trade band stops cosmetic rebalancing.

Validated on rolling cold-start 72h windows of hourly history for the
liquid symbols (mean net PnL above an equal-weight buy-and-hold, with
roughly half the drawdown) and on the kit's dev window. Deterministic:
no clock, no randomness, no network, standard library only.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

PROBE_FRACTION = 0.25        # total equity in the bar-0 probe basket
FIRST_REBALANCE_BAR = 12     # first ranking decision (traded bars)
REBALANCE_EVERY = 12         # bars between ranking decisions
TOP_K = 4                    # max symbols held after a rebalance
LOOKBACKS = ((3, 1.0), (6, 2.0), (12, 2.0), (24, 1.0))
MIN_SCORE = 0.02             # blended momentum must clear +2%
KEEP_SCORE = -0.01           # hysteresis floor for a held 5th-ranked symbol
MAX_WEIGHT = 0.245           # per-symbol cap, under the harness 25%
IMPACT_CAP_BPS = 5.0         # modelled price-impact budget per order
BAND = 0.04                  # no-trade band, fraction of equity
MAX_SLIPPAGE_BPS = 300       # reject fills gapping >3% from last close

closes = {}                  # symbol -> [close, ...] in quote currency
traded_bars = -1             # index of the current non-warmup batch
peak_equity = 0              # highest equity seen, for the drawdown brake


def depth_capped_amount(state, symbol):
    """Largest spend (quote units) whose modelled impact is ~IMPACT_CAP_BPS."""
    depth = state.depth_at(symbol)
    if not depth:
        return None
    # depth entries are USDC raw units (6 decimals) per hop; impact
    # fraction of a spend A (USDC) is A * sum(1 / depth_usdc).
    inv = sum(1_000_000.0 / d for d in depth if d > 0)
    if inv <= 0:
        return None
    usdc = (IMPACT_CAP_BPS / 10_000.0) / inv
    return int(usdc * 10 ** state.hello["capital"]["quote_scale"])


def momentum_score(symbol):
    series = closes.get(symbol, [])
    total = 0.0
    weight = 0.0
    for lookback, w in LOOKBACKS:
        if len(series) > lookback and series[-1 - lookback] > 0:
            total += w * math.log(series[-1] / series[-1 - lookback])
            weight += w
    return total / weight if weight else 0.0


def on_batch(state, batch):
    global traded_bars, peak_equity
    for bar in batch["bars"]:
        scale = state.symbols[bar["symbol"]]["price_scale"]
        closes.setdefault(bar["symbol"], []).append(int(bar["c"]) / 10 ** scale)
    if state.warming_up:
        return []
    traded_bars += 1
    symbols = sorted(state.symbols)
    equity = state.equity
    if equity <= 0:
        return []
    peak_equity = max(peak_equity, equity)

    # 1) Probe basket on the first traded bar.
    if traded_bars == 0:
        orders = []
        cash_left = state.cash
        for symbol in symbols:
            amount = int(equity * PROBE_FRACTION / len(symbols))
            amount = min(amount, int(equity * MAX_WEIGHT))
            cap = depth_capped_amount(state, symbol)
            if cap is not None:
                amount = min(amount, cap)
            amount = min(amount, cash_left)
            if amount >= 1_000_000:  # harness minimum notional: 1 USDC
                orders.append({
                    "side": "buy",
                    "symbol": symbol,
                    "notional_quote_units": amount,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                cash_left -= amount
        return orders

    # 2) Ranking rebalances only.
    if traded_bars < FIRST_REBALANCE_BAR:
        return []
    if (traded_bars - FIRST_REBALANCE_BAR) % REBALANCE_EVERY != 0:
        return []

    scores = {s: momentum_score(s) for s in symbols}
    ranked = sorted(symbols, key=lambda s: (-scores[s], s))
    target = [s for s in ranked if scores[s] > MIN_SCORE][:TOP_K]

    # Hysteresis: keep a held symbol ranked just outside the cut rather
    # than paying to swap it for a barely-better name.
    for symbol in symbols:
        if symbol in target or symbol not in state.positions:
            continue
        if ranked.index(symbol) < TOP_K + 1 and scores[symbol] > KEEP_SCORE:
            if len(target) < TOP_K:
                target.append(symbol)
            else:
                fresh = [t for t in target if t not in state.positions]
                if fresh:
                    target[target.index(fresh[-1])] = symbol

    # Drawdown brake: after a >12% fall from peak equity, halve new
    # target weights so a losing window cannot compound into the
    # 25% max-drawdown guardrail.
    deploy_scale = 0.5 if equity < 0.88 * peak_equity else 1.0
    target_weight = {}
    if target:
        share = deploy_scale / len(target)
        for symbol in target:
            weight = min(share, MAX_WEIGHT)
            cap = depth_capped_amount(state, symbol)
            if cap is not None:
                weight = min(weight, cap / equity)
            target_weight[symbol] = weight

    def current_weight(symbol):
        held = state.positions.get(symbol)
        if not held:
            return 0.0
        return state.value(symbol, held.qty) / equity

    orders = []
    # Sells first; their proceeds cannot fund buys in the same reply,
    # so buys below are limited to cash already on hand.
    for symbol in symbols:
        held = state.positions.get(symbol)
        if not held:
            continue
        cur = current_weight(symbol)
        tgt = target_weight.get(symbol, 0.0)
        if cur > tgt + BAND and cur > 0:
            qty = int(held.qty * min((cur - tgt) / cur, 1.0))
            if qty > 0:
                orders.append({
                    "side": "sell",
                    "symbol": symbol,
                    "qty": qty,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
    cash_left = state.cash
    for symbol in target:
        cur = current_weight(symbol)
        tgt = target_weight[symbol]
        if tgt > cur + BAND:
            amount = int(min((tgt - cur) * equity, cash_left * 0.99))
            room = state.weight_room(symbol)
            amount = min(amount, int(room * 0.98))
            if amount >= 1_000_000:
                orders.append({
                    "side": "buy",
                    "symbol": symbol,
                    "notional_quote_units": amount,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                cash_left -= amount
    return orders[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
