"""Plain-word descriptions of 1867 and 1822 moves (the 1830 ones are ``describe.py``'s), for the site's analysis.

A move is an engine action dict: a legal move's (``model_generic.LegalActions.wires``, the title generator's) or one
the engine logged, entities in the engine's ids (players ``base + seat``; the 1822 family's minors ``"1"``..``"30"``,
its bid-box items ``P*`` privates, ``M*`` minors, ``C*`` concessions). :class:`TitledContext` reads the names the
description needs from the position before the move (who owns a share or a train, which hex a city is on, the other
moves at the position, which say what a pass declines), so a description is always of a move at that position.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

#: What a pass declines, by another move the position offers (the first match wins).
_PASS_BY_ALTERNATIVE = (
    ("lay_tile", "Pass: lay no tile"),
    ("place_token", "Pass: place no token"),
    ("hex_token", "Pass: place no destination token"),
    ("buy_train", "Pass: buy no train"),
    ("buy_company", "Pass: buy no private"),
    ("acquire_company", "Pass: acquire no private"),
    ("merge", "Pass: no merger or acquisition"),
    ("convert", "Pass: don't convert"),
    ("bid", "Pass (no bid)"),
    ("par", "Pass"),
    ("buy_shares", "Pass"),
    ("sell_shares", "Pass"),
    ("choose", "Pass: decline the choice"),
    ("discard_train", "Pass"),
)
_DIVIDENDS = {"payout": "Pay out", "half": "Half pay", "withhold": "Withhold"}
_CHOICES = {
    # 1822
    "double": "Double their cash for the player order (P9)",
    "money": "Pay for the minor in cash",
    "one_share": "Pay for the minor with one share (and the difference in cash)",
    "two_shares": "Pay for the minor with two shares (and the difference in cash)",
    "payout": "Pay out the extra train's run",
    "half": "Half pay the extra train's run",
    "withhold": "Withhold the extra train's run",
    # 1867
    "nationalize": "Nationalize the corporation (no train)",
}


def _int(value, default=None):
    try:
        return int(str(value).split(",")[0])
    except (TypeError, ValueError):
        return default


#: Each title's money sign (Ruby's ``format_currency``): pounds for 1822, dollars elsewhere.
CURRENCY = {"1822": "£"}


def currency(title: str) -> str:
    return CURRENCY.get(str(title), "$")


def _train(name: str) -> str:
    name = str(name or "?")
    return f"an {name}" if name[:1].upper() in "AEIOU8L" or name[:2] in ("11", "18") else f"a {name}"


@dataclass
class TitledContext:
    """The names a description of a move at one position needs."""

    title: str
    base: int  # engine player id of seat 0 (seat 1 is base + 1)
    player_names: dict = field(default_factory=dict)  # seat (1-based) -> name
    company_names: dict = field(default_factory=dict)  # company sym -> its name
    corporation_names: dict = field(default_factory=dict)  # corporation sym -> its full name
    presidents: dict = field(default_factory=dict)  # corporation sym -> president's name
    company_owners: dict = field(default_factory=dict)  # company sym -> its owner's name (a player or corporation)
    legal_types: tuple = ()  # the move types the position offers
    raw: object = None  # the engine game at the position (share, train and city lookups)

    @classmethod
    def from_game(cls, raw, title: str, base: int, names: dict, legal_wires=()) -> "TitledContext":
        names = {int(k): str(v) for k, v in names.items()}
        companies = {str(c.sym): str(c.name) for c in raw.companies}
        corporations, presidents = {}, {}
        for corp in raw.corporations:
            corporations[str(corp.sym)] = str(corp.name)
            owner = str(corp.owner_id_str or "")
            kind, _, ident = owner.partition(":")
            if kind == "player" and ident.isdigit():
                presidents[str(corp.sym)] = names.get(int(ident) - base, f"Player {int(ident) - base}")
        owners = {}
        for company in raw.companies:
            kind, _, ident = str(company.owner or "").partition(":")
            if kind == "player" and ident.isdigit():
                owners[str(company.sym)] = names.get(int(ident) - base, f"Player {int(ident) - base}")
            elif ident:
                owners[str(company.sym)] = ident if not ident.isdigit() or title == "1867" else f"minor {ident}"
        types = tuple(dict.fromkeys(str(w.get("type")) for w in legal_wires))
        return cls(title, int(base), names, companies, corporations, presidents, owners, types, raw)

    # ---------------------------------------------------------------- names
    def money(self, value) -> str:
        return f"{currency(self.title)}{_int(value, 0)}"

    def player(self, engine_id) -> str:
        seat = _int(engine_id)
        if seat is None:
            return str(engine_id)
        seat -= self.base
        return self.player_names.get(seat, f"Player {seat}")

    def corporation(self, sym) -> str:
        """``LNWR``, ``minor 15``, ``BO``: the short name players use."""
        sym = str(sym)
        if self.title != "1867" and sym.isdigit():
            return f"minor {sym}"
        return sym

    def corporation_long(self, sym) -> str:
        sym = str(sym)
        name = self.corporation_names.get(sym)
        short = self.corporation(sym)
        return f"{short} ({name})" if name and name != sym else short

    def company(self, sym) -> str:
        """A company (1867's privates; the 1822 family's bid-box items: privates, minors, concessions)."""
        sym = str(sym)
        name = self.company_names.get(sym, "")
        if self.title != "1867":
            if name.startswith("CONCESSION:"):
                return f"the {name.split(':', 1)[1].strip()} concession ({sym})"
            if name.startswith("MINOR:"):
                rest = name.split(":", 1)[1].strip()
                number, _, long = rest.partition(". ")
                return f"minor {number} ({long})" if long else f"minor {rest}"
            if name:
                return f"private {name}"
            return sym
        return f"{name} ({sym})" if name and name != sym else sym

    def entity(self, action: dict) -> str:
        kind = action.get("entity_type")
        entity = action.get("entity")
        if kind == "player":
            return self.player(entity)
        if kind == "company":
            return self.company(entity)
        return self.corporation(entity)

    def actor(self, action: dict) -> str:
        """Who plays the move: a player's name, or ``LNWR (Alice)`` for a corporation (its president)."""
        kind = action.get("entity_type")
        if kind == "player":
            return self.player(action.get("entity"))
        name = self.entity(action)
        if kind == "corporation":
            president = self.presidents.get(str(action.get("entity")))
            return f"{name} ({president})" if president else name
        owner = self.company_owners.get(str(action.get("entity")))
        return f"{name} ({owner})" if owner else name

    # ---------------------------------------------------------------- lookups
    def _call(self, method: str, *args):
        fn = getattr(self.raw, method, None) if self.raw is not None else None
        if fn is None:
            return None
        try:
            return fn(*args)
        except Exception:  # noqa: BLE001 -- a lookup is decoration only
            return None

    def share_source(self, share_id: str, corporation: str) -> Optional[str]:
        prefix = "g1867" if self.title == "1867" else "g1822"
        owner = self._call(f"{prefix}_share_owner", str(share_id))
        if not owner:
            return None
        kind, _, ident = str(owner).partition(":")
        if kind == "player" and ident.isdigit():
            return self.player(ident)
        if kind == "ipo" or (kind in ("corp", "corporation") and ident == corporation):
            return "the IPO"
        if kind in ("corp", "corporation") and ident:
            return f"{self.corporation(ident)}'s treasury"
        if "market" in owner or "pool" in owner:
            return "the market"
        return None

    def train(self, train_id: str) -> tuple:
        """``(train name, owner label or None for the depot)``."""
        prefix = "g1867" if self.title == "1867" else "g1822"
        info = self._call(f"{prefix}_train_info", str(train_id))
        name, owner = (str(info[0]), str(info[1])) if info else ("", "")
        if not name:
            name = str(train_id).split("-")[0]
        if owner in ("", "depot", "bank"):
            return name, None
        kind, _, ident = owner.partition(":")
        return name, self.corporation(ident or owner)

    def city(self, city: str) -> str:
        prefix = "g1867" if self.title == "1867" else "g1822"
        ref = self._call(f"{prefix}_city_ref", str(city))
        if ref:
            return str(ref[0])
        return str(city).split("-")[0]


def describe_titled(action: dict, ctx: TitledContext, price: Optional[int] = None) -> str:
    """A move in plain words. ``price``: the move's price when it has one (else the action's own)."""
    kind = str(action.get("type", "?"))
    if price is None:
        price = action.get("price")
    entity = str(action.get("entity", ""))
    me = ctx.entity(action)
    if kind == "pass":
        for alternative, text in _PASS_BY_ALTERNATIVE:
            if alternative in ctx.legal_types:
                return text
        return "Pass"
    if kind == "bid":
        if action.get("company"):
            target = ctx.company(action["company"])
        else:
            target = ctx.corporation_long(action.get("corporation"))
            if ctx.title == "1867":
                target = f"minor {target}"
        return f"Bid {ctx.money(price)} on {target}"
    if kind == "par":
        return f"Start {ctx.corporation_long(action.get('corporation'))} at {ctx.money(action.get('share_price'))}"
    if kind in ("buy_shares", "sell_shares"):
        shares = [str(s) for s in action.get("shares") or []]
        corp = shares[0].rsplit("_", 1)[0] if shares else str(action.get("corporation") or "?")
        percent = _int(action.get("percent"), 10 * max(1, len(shares)))
        president = any(s.endswith("_0") for s in shares)
        what = (
            f"the president's share ({percent}%) of {ctx.corporation(corp)}"
            if president
            else (
                f"a {percent}% share of {ctx.corporation(corp)}"
                if len(shares) <= 1
                else f"{percent}% of {ctx.corporation(corp)}"
            )
        )
        own = action.get("entity_type") == "corporation" and entity == corp
        if kind == "buy_shares":
            if own:
                return f"Redeem {percent}% of its shares"
            source = ctx.share_source(shares[0], corp) if shares else None
            return f"Buy {what}" + (f" from {source}" if source else "")
        if own:
            at = f" at {ctx.money(action['share_price'])}" if action.get("share_price") is not None else ""
            return f"Issue {percent}% of its shares{at}"
        return f"Sell {what}"
    if kind == "lay_tile":
        tile = str(action.get("tile") or "?").split("-")[0]
        return f"Lay tile {tile} on {action.get('hex')} (rotation {_int(action.get('rotation'), 0)})"
    if kind == "place_token":
        where = ctx.city(action.get("city"))
        tokener = action.get("tokener")
        if action.get("entity_type") == "company" and tokener:
            return f"Place {ctx.corporation(tokener)}'s token on {where} (with {entity})"
        if tokener and str(tokener) != entity:
            return f"Place {ctx.corporation(tokener)}'s token on {where}"
        return f"Place a token on {where}"
    if kind == "hex_token":
        what = "destination token" if action.get("token_type") == "destination" else "token"
        return f"Place the {what} on {action.get('hex')}"
    if kind == "remove_token":
        return f"Remove the token on {ctx.city(action.get('city'))}"
    if kind == "run_routes":
        revenue = sum(_int(r.get("revenue"), 0) for r in action.get("routes") or [])
        revenue += _int(action.get("extra_revenue"), 0) or 0
        text = f"Run trains for {ctx.money(revenue)}"
        subsidy = _int(action.get("subsidy"), 0) or 0
        return text + (f" (+{ctx.money(subsidy)} subsidy)" if subsidy else "")
    if kind == "dividend":
        return _DIVIDENDS.get(str(action.get("kind")), f"Dividend: {action.get('kind')}")
    if kind == "buy_train":
        name, owner = ctx.train(action.get("train"))
        variant = action.get("variant")
        if variant and str(variant) != name:
            name = str(variant)
        exchange = action.get("exchange")
        cost = ctx.money(price)
        if exchange:
            old, _ = ctx.train(exchange)
            if str(exchange) == str(action.get("train")):
                return f"Upgrade the {old} train to {_train(name)} train for {cost}"
            return f"Trade in the {old} train for {_train(name)} train ({cost})"
        source = f" from {owner}" if owner else ""
        return f"Buy {_train(name)} train{source} for {cost}"
    if kind == "discard_train":
        name, _ = ctx.train(action.get("train"))
        return f"Discard the {name} train"
    if kind == "merge":
        other = ctx.corporation_long(action.get("corporation"))
        if ctx.title == "1867":
            return f"Merge {me} with {other}"
        return f"{me} acquires {other}"
    if kind == "convert":
        return f"Convert {me} into a major"
    if kind == "buy_company":
        return f"Buy {ctx.company(action.get('company'))} for {ctx.money(price)}"
    if kind == "acquire_company":
        return f"Acquire {ctx.company(action.get('company'))}"
    if kind == "choose":
        choice = str(action.get("choice"))
        if choice.isdigit() and ctx.title != "1867":
            return f"Attach the pullman to train {int(choice) + 1}"
        return _CHOICES.get(choice, f"Choose: {choice.replace('_', ' ')}")
    if kind == "choose_ability":
        choice = str(action.get("choice"))
        corp, _, where = choice.rpartition("_")
        if where in ("ipo", "market") and corp:
            return f"Use {entity}: buy a {corp} share from the {'IPO' if where == 'ipo' else 'market'}"
        if where in ("top", "bottom") and corp:
            return f"Use {entity}: {ctx.company(corp)}, {where}"
        return f"Use {entity}: {choice.replace('_', ' ')}"
    if kind in ("payoff_player_debt", "payoff_player_debt_partial"):
        amount = action.get("amount", price)
        return "Pay off the debt" + (f" ({ctx.money(amount)})" if amount is not None else "")
    if kind == "bankrupt":
        return "Declare bankruptcy"
    if kind == "assign":
        return f"Assign {me} to {action.get('target') or action.get('hex') or '?'}"
    return kind.replace("_", " ").capitalize()


__all__ = ["CURRENCY", "TitledContext", "currency", "describe_titled"]
