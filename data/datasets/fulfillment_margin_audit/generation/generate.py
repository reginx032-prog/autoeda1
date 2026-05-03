from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20260503
START_UTC = pd.Timestamp("2026-01-05 08:00:00")
END_UTC = pd.Timestamp("2026-04-25 18:00:00")
VALID_FROM = pd.Timestamp("2025-12-01 00:00:00")
VALID_TO = pd.Timestamp("2026-06-01 00:00:00")
ALIAS_CUTOFF = pd.Timestamp("2026-03-01 00:00:00")
PACKAGING_CUTOFF = pd.Timestamp("2026-03-10 00:00:00")

TIMEZONE_OFFSETS = {
    "TZ_PACIFIC": -8,
    "TZ_ATLANTIC": -4,
    "TZ_UTC": 0,
    "TZ_CENTRAL_EU": 1,
    "TZ_EAST_EU": 2,
}

WAREHOUSE_TIMEZONES = {
    "WH_NORTH": "TZ_CENTRAL_EU",
    "WH_SOUTH": "TZ_EAST_EU",
    "WH_WEST": "TZ_PACIFIC",
    "WH_RETURNS": "TZ_UTC",
}

SOURCE_SYSTEMS = {
    "OMS_A": "A",
    "MARKET_B": "B",
    "LEGACY_C": "C",
}

REUSED_ALIAS_SPECS = [
    ("OMS_A", "A-SHARED-11", "PROD_004", "PROD_014"),
    ("OMS_A", "A-SHARED-19", "PROD_009", "PROD_019"),
    ("MARKET_B", "B-SHARED-07", "PROD_007", "PROD_022"),
    ("MARKET_B", "B-SHARED-16", "PROD_016", "PROD_004"),
    ("LEGACY_C", "C-SHARED-03", "PROD_003", "PROD_009"),
    ("LEGACY_C", "C-SHARED-21", "PROD_021", "PROD_014"),
]

CURRENCY_RATES = {
    "USD": [1.000, 1.000, 1.000, 1.000, 1.000],
    "EUR": [1.085, 1.072, 1.101, 1.096, 1.089],
    "GBP": [1.264, 1.247, 1.279, 1.268, 1.255],
    "PLN": [0.252, 0.249, 0.257, 0.260, 0.254],
}


def _fmt(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _utc_to_local(ts: pd.Timestamp, timezone_key: str) -> str:
    return _fmt(ts + pd.Timedelta(hours=TIMEZONE_OFFSETS[timezone_key]))


def _random_utc(rng: np.random.Generator) -> pd.Timestamp:
    total_minutes = int((END_UTC - START_UTC).total_seconds() // 60)
    return START_UTC + pd.Timedelta(minutes=int(rng.integers(0, total_minutes)))


def _rate_at(currency: str, ts: pd.Timestamp) -> float:
    month_index = max(0, min(4, ts.month - 1))
    return CURRENCY_RATES[currency][month_index]


def _build_currency_rates() -> pd.DataFrame:
    rows = []
    month_starts = pd.date_range("2026-01-01", periods=5, freq="MS")
    for currency, rates in CURRENCY_RATES.items():
        for idx, start in enumerate(month_starts):
            end = start + pd.offsets.MonthBegin(1)
            rows.append(
                {
                    "currency": currency,
                    "valid_from_utc": _fmt(pd.Timestamp(start)),
                    "valid_to_utc": _fmt(pd.Timestamp(end)),
                    "usd_rate": rates[idx],
                }
            )
    return pd.DataFrame(rows)


def _build_timezone_offsets() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timezone_key": timezone_key,
                "valid_from_utc": _fmt(VALID_FROM),
                "valid_to_utc": _fmt(VALID_TO),
                "utc_offset_hours": offset,
            }
            for timezone_key, offset in TIMEZONE_OFFSETS.items()
        ]
    )


def _build_products_and_packaging(
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]], dict[tuple[str, str], list[tuple[pd.Timestamp, pd.Timestamp, int]]]]:
    product_rows = []
    packaging_rows = []
    product_meta: dict[str, dict[str, object]] = {}
    packaging_lookup: dict[tuple[str, str], list[tuple[pd.Timestamp, pd.Timestamp, int]]] = {}
    changed_products = {"PROD_004", "PROD_009", "PROD_014", "PROD_019", "PROD_022"}
    custom_packaging = {
        "PROD_003": (4, 12),
        "PROD_004": (4, 16),
        "PROD_007": (5, 20),
        "PROD_009": (5, 20),
        "PROD_014": (15, 90),
        "PROD_016": (6, 24),
        "PROD_019": (16, 96),
        "PROD_021": (5, 20),
        "PROD_022": (14, 84),
    }

    families = ["appliance", "fixture", "component", "kit", "consumable"]
    for idx in range(1, 25):
        canonical_sku = f"PROD_{idx:03d}"
        base_price_usd = round(float(rng.uniform(18, 82)), 2)
        family = families[(idx - 1) % len(families)]
        product_rows.append(
            {
                "canonical_sku": canonical_sku,
                "product_family": family,
                "base_reference_price_usd": base_price_usd,
            }
        )
        product_meta[canonical_sku] = {
            "base_price_usd": base_price_usd,
            "family": family,
            "packaging_changed": canonical_sku in changed_products,
        }

        if canonical_sku in custom_packaging:
            box_units, case_units = custom_packaging[canonical_sku]
        else:
            box_units = int(rng.choice([4, 6, 8, 10, 12]))
            case_units = box_units * int(rng.choice([3, 4, 5]))
        definitions = {"EA": 1, "BOX": box_units, "CASE": case_units}
        for uom, units in definitions.items():
            key = (canonical_sku, uom)
            packaging_lookup[key] = []
            if canonical_sku in changed_products and uom != "EA":
                later_units = units * (2 if uom == "BOX" else 3)
                periods = [
                    (VALID_FROM, PACKAGING_CUTOFF, units),
                    (PACKAGING_CUTOFF, VALID_TO, later_units),
                ]
            else:
                periods = [(VALID_FROM, VALID_TO, units)]
            for valid_from, valid_to, period_units in periods:
                packaging_rows.append(
                    {
                        "canonical_sku": canonical_sku,
                        "uom": uom,
                        "valid_from_utc": _fmt(valid_from),
                        "valid_to_utc": _fmt(valid_to),
                        "base_units_per_uom": period_units,
                    }
                )
                packaging_lookup[key].append((valid_from, valid_to, period_units))

    return (
        pd.DataFrame(product_rows),
        pd.DataFrame(packaging_rows),
        product_meta,
        packaging_lookup,
    )


def _base_units_for(
    packaging_lookup: dict[tuple[str, str], list[tuple[pd.Timestamp, pd.Timestamp, int]]],
    canonical_sku: str,
    uom: str,
    ts: pd.Timestamp,
) -> int:
    for valid_from, valid_to, units in packaging_lookup[(canonical_sku, uom)]:
        if valid_from <= ts < valid_to:
            return units
    raise ValueError(f"No packaging rule for {canonical_sku}/{uom} at {ts}")


def _build_alias_history() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    alias_rows: list[dict[str, object]] = []
    alias_meta: list[dict[str, object]] = []
    products = [f"PROD_{idx:03d}" for idx in range(1, 25)]

    for source_system, prefix in SOURCE_SYSTEMS.items():
        for idx, canonical_sku in enumerate(products, start=1):
            sku_code = f"{prefix}-SKU-{idx:04d}"
            row = {
                "source_system": source_system,
                "sku_code": sku_code,
                "canonical_sku": canonical_sku,
                "valid_from_utc": _fmt(VALID_FROM),
                "valid_to_utc": _fmt(VALID_TO),
            }
            alias_rows.append(row)
            alias_meta.append({**row, "alias_kind": "stable"})

    for source_system, sku_code, old_sku, new_sku in REUSED_ALIAS_SPECS:
        for canonical_sku, valid_from, valid_to in [
            (old_sku, VALID_FROM, ALIAS_CUTOFF),
            (new_sku, ALIAS_CUTOFF, VALID_TO),
        ]:
            row = {
                "source_system": source_system,
                "sku_code": sku_code,
                "canonical_sku": canonical_sku,
                "valid_from_utc": _fmt(valid_from),
                "valid_to_utc": _fmt(valid_to),
            }
            alias_rows.append(row)
            alias_meta.append({**row, "alias_kind": "reused"})

    return pd.DataFrame(alias_rows), alias_meta


def _choose_alias(
    rng: np.random.Generator,
    alias_meta: list[dict[str, object]],
    source_system: str,
    canonical_sku: str,
    order_utc: pd.Timestamp,
) -> tuple[str, bool]:
    valid_aliases = [
        row
        for row in alias_meta
        if row["source_system"] == source_system
        and row["canonical_sku"] == canonical_sku
        and pd.Timestamp(row["valid_from_utc"]) <= order_utc < pd.Timestamp(row["valid_to_utc"])
    ]
    reused_aliases = [row for row in valid_aliases if row["alias_kind"] == "reused"]
    if reused_aliases and rng.random() < 0.38:
        chosen = reused_aliases[int(rng.integers(0, len(reused_aliases)))]
    else:
        chosen = valid_aliases[int(rng.integers(0, len(valid_aliases)))]
    return str(chosen["sku_code"]), chosen["alias_kind"] == "reused"


def generate_data(output_path: str) -> None:
    """This algorithm works as follows:
    1. Build deterministic reference tables for timezones, currencies, products,
       packaging rules, and temporal SKU aliases.
    2. Generate orders and order lines where local timestamps and reused SKU codes
       must be resolved before a canonical product can be known.
    3. Generate invoices, shipment allocations, cost lots, returns, and invoice
       adjustments at different grains to create row explosion traps.
    4. Inject synthetic leakage and decoy records, including reversed corrections
       and rejected returns, without exposing any answer marker in the dataset.
    5. Persist all tables as CSV files with stable row order.
    """
    rng = np.random.default_rng(SEED)
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build deterministic reference tables.
    timezone_offsets = _build_timezone_offsets()
    warehouses = pd.DataFrame(
        [
            {"warehouse_id": warehouse_id, "warehouse_timezone": timezone_key}
            for warehouse_id, timezone_key in WAREHOUSE_TIMEZONES.items()
        ]
    )
    currency_rates = _build_currency_rates()
    products, product_packaging, product_meta, packaging_lookup = _build_products_and_packaging(rng)
    sku_alias_history, alias_meta = _build_alias_history()

    lots: list[dict[str, object]] = []
    for idx in range(1, 181):
        currency = str(rng.choice(["USD", "EUR", "GBP", "PLN"], p=[0.38, 0.24, 0.14, 0.24]))
        lots.append(
            {
                "inventory_lot_id": f"LOT_{idx:04d}",
                "lot_received_at_utc": _fmt(START_UTC - pd.Timedelta(days=int(rng.integers(3, 45)))),
                "unit_cost_per_base": round(float(rng.uniform(3.0, 13.0)), 2),
                "cost_currency": currency,
                "lot_note": "standard",
            }
        )

    # 2. Generate orders and order lines with local timestamps.
    orders: list[dict[str, object]] = []
    order_lines: list[dict[str, object]] = []
    line_meta: dict[str, dict[str, object]] = {}
    order_meta: dict[str, dict[str, object]] = {}
    product_ids = list(product_meta.keys())
    timezone_keys = list(TIMEZONE_OFFSETS.keys())
    source_system_ids = list(SOURCE_SYSTEMS.keys())

    line_counter = 1
    for order_idx in range(1, 281):
        order_id = f"ORD_{order_idx:05d}"
        order_utc = _random_utc(rng)
        timezone_key = str(rng.choice(timezone_keys, p=[0.18, 0.14, 0.18, 0.32, 0.18]))
        order_status = str(rng.choice(["COMPLETE", "CANCELLED"], p=[0.94, 0.06]))
        customer_region = str(rng.choice(["north", "south", "west", "central"]))
        orders.append(
            {
                "order_id": order_id,
                "customer_region": customer_region,
                "customer_timezone": timezone_key,
                "ordered_at_local": _utc_to_local(order_utc, timezone_key),
                "order_status": order_status,
            }
        )
        order_meta[order_id] = {
            "order_utc": order_utc,
            "timezone_key": timezone_key,
            "order_status": order_status,
        }

        for _ in range(int(rng.integers(1, 5))):
            order_line_id = f"OL_{line_counter:06d}"
            canonical_sku = str(rng.choice(product_ids))
            source_system = str(rng.choice(source_system_ids, p=[0.42, 0.36, 0.22]))
            sku_code, used_reused_alias = _choose_alias(
                rng,
                alias_meta,
                source_system,
                canonical_sku,
                order_utc,
            )
            ordered_uom = str(rng.choice(["EA", "BOX", "CASE"], p=[0.54, 0.34, 0.12]))
            ordered_qty = int(rng.integers(1, 16 if ordered_uom == "EA" else 5))
            price_currency = str(rng.choice(["USD", "EUR", "GBP", "PLN"], p=[0.42, 0.25, 0.13, 0.20]))
            units = _base_units_for(packaging_lookup, canonical_sku, ordered_uom, order_utc)
            unit_price = (
                float(product_meta[canonical_sku]["base_price_usd"])
                * units
                * float(rng.uniform(0.93, 1.18))
                / _rate_at(price_currency, order_utc)
            )
            line_status = "ACTIVE" if order_status == "COMPLETE" and rng.random() > 0.025 else "CANCELLED"
            order_lines.append(
                {
                    "order_line_id": order_line_id,
                    "order_id": order_id,
                    "source_system": source_system,
                    "sku_code": sku_code,
                    "ordered_qty": ordered_qty,
                    "ordered_uom": ordered_uom,
                    "unit_price": round(unit_price, 2),
                    "price_currency": price_currency,
                    "line_status": line_status,
                }
            )
            line_meta[order_line_id] = {
                "order_id": order_id,
                "order_utc": order_utc,
                "canonical_sku": canonical_sku,
                "used_reused_alias": used_reused_alias,
                "ordered_qty": ordered_qty,
                "ordered_uom": ordered_uom,
                "line_status": line_status,
            }
            line_counter += 1

    # 3. Generate invoices, shipments, allocations, returns, and adjustments.
    shipments: list[dict[str, object]] = []
    shipment_meta: dict[str, dict[str, object]] = {}
    shipment_allocations: list[dict[str, object]] = []
    invoices: list[dict[str, object]] = []
    invoice_lines: list[dict[str, object]] = []
    invoice_line_by_order_line: dict[str, str] = {}
    invoice_adjustments: list[dict[str, object]] = []
    return_events: list[dict[str, object]] = []

    shipment_counter = 1
    allocation_counter = 1
    invoice_counter = 1
    invoice_line_counter = 1
    adjustment_counter = 1
    return_counter = 1

    lines_by_order: dict[str, list[dict[str, object]]] = {}
    for line in order_lines:
        lines_by_order.setdefault(str(line["order_id"]), []).append(line)

    for order in orders:
        order_id = str(order["order_id"])
        order_utc = pd.Timestamp(order_meta[order_id]["order_utc"])
        order_complete = order["order_status"] == "COMPLETE"

        order_shipments: list[str] = []
        for _ in range(int(rng.choice([1, 2], p=[0.74, 0.26]))):
            shipment_id = f"SHP_{shipment_counter:06d}"
            warehouse_id = str(rng.choice(list(WAREHOUSE_TIMEZONES.keys())))
            ship_utc = order_utc + pd.Timedelta(days=int(rng.integers(1, 12)), hours=int(rng.integers(0, 18)))
            status = str(rng.choice(["SHIPPED", "CANCELLED"], p=[0.93, 0.07])) if order_complete else "CANCELLED"
            shipments.append(
                {
                    "shipment_id": shipment_id,
                    "order_id": order_id,
                    "warehouse_id": warehouse_id,
                    "shipped_at_local": _utc_to_local(ship_utc, WAREHOUSE_TIMEZONES[warehouse_id]),
                    "shipment_status": status,
                }
            )
            shipment_meta[shipment_id] = {
                "ship_utc": ship_utc,
                "warehouse_id": warehouse_id,
                "shipment_status": status,
            }
            order_shipments.append(shipment_id)
            shipment_counter += 1

        invoice_id = f"INV_{invoice_counter:06d}"
        invoice_utc = order_utc + pd.Timedelta(days=int(rng.integers(1, 8)), hours=int(rng.integers(0, 12)))
        invoice_timezone = str(order_meta[order_id]["timezone_key"])
        invoice_status = str(rng.choice(["POSTED", "VOID"], p=[0.96, 0.04])) if order_complete else "VOID"
        invoices.append(
            {
                "invoice_id": invoice_id,
                "order_id": order_id,
                "invoice_timezone": invoice_timezone,
                "invoice_at_local": _utc_to_local(invoice_utc, invoice_timezone),
                "invoice_status": invoice_status,
            }
        )
        invoice_counter += 1

        for line in lines_by_order.get(order_id, []):
            order_line_id = str(line["order_line_id"])
            meta = line_meta[order_line_id]
            canonical_sku = str(meta["canonical_sku"])
            if line["line_status"] == "ACTIVE":
                allocation_count = int(rng.choice([1, 2, 3], p=[0.58, 0.33, 0.09]))
                for _ in range(allocation_count):
                    shipment_id = str(rng.choice(order_shipments))
                    ship_utc = pd.Timestamp(shipment_meta[shipment_id]["ship_utc"])
                    shipped_uom = str(rng.choice(["EA", "BOX", "CASE"], p=[0.62, 0.30, 0.08]))
                    if shipped_uom == "EA":
                        shipped_qty = int(rng.integers(1, 18))
                    else:
                        shipped_qty = int(rng.integers(1, 5))
                    shipment_allocations.append(
                        {
                            "allocation_id": f"ALLOC_{allocation_counter:07d}",
                            "shipment_id": shipment_id,
                            "order_line_id": order_line_id,
                            "inventory_lot_id": str(rng.choice([lot["inventory_lot_id"] for lot in lots])),
                            "shipped_qty": shipped_qty,
                            "shipped_uom": shipped_uom,
                        }
                    )
                    allocation_counter += 1

            invoice_line_id = f"IL_{invoice_line_counter:07d}"
            invoice_line_by_order_line[order_line_id] = invoice_line_id
            base_units = (
                int(line["ordered_qty"])
                * _base_units_for(packaging_lookup, canonical_sku, str(line["ordered_uom"]), pd.Timestamp(meta["order_utc"]))
            )
            revenue_usd = base_units * float(product_meta[canonical_sku]["base_price_usd"]) * float(rng.uniform(0.82, 1.22))
            discount_usd = revenue_usd * float(rng.choice([0.00, 0.03, 0.07, 0.12], p=[0.50, 0.24, 0.18, 0.08]))
            tax_usd = (revenue_usd - discount_usd) * float(rng.choice([0.06, 0.08, 0.10]))
            currency = str(line["price_currency"])
            fx = _rate_at(currency, invoice_utc)
            invoice_lines.append(
                {
                    "invoice_line_id": invoice_line_id,
                    "invoice_id": invoice_id,
                    "order_line_id": order_line_id,
                    "gross_amount": round((revenue_usd + tax_usd) / fx, 2),
                    "discount_amount": round(discount_usd / fx, 2),
                    "tax_amount": round(tax_usd / fx, 2),
                    "currency": currency,
                }
            )
            invoice_line_counter += 1

            for _ in range(int(rng.choice([0, 1, 2], p=[0.68, 0.24, 0.08]))):
                adjustment_utc = invoice_utc + pd.Timedelta(days=int(rng.integers(1, 15)))
                adjustment_currency = str(rng.choice(["USD", "EUR", "GBP", "PLN"]))
                signed_usd = float(rng.normal(0, 32))
                adjustment_timezone = str(rng.choice(timezone_keys))
                invoice_adjustments.append(
                    {
                        "adjustment_id": f"ADJ_{adjustment_counter:07d}",
                        "invoice_line_id": invoice_line_id,
                        "adjustment_kind": str(rng.choice(["price_correction", "manual_credit", "late_fee"])),
                        "signed_amount": round(signed_usd / _rate_at(adjustment_currency, adjustment_utc), 2),
                        "currency": adjustment_currency,
                        "adjustment_timezone": adjustment_timezone,
                        "created_at_local": _utc_to_local(adjustment_utc, adjustment_timezone),
                        "is_reversed": int(rng.random() < 0.18),
                    }
                )
                adjustment_counter += 1

    allocation_by_id = {str(row["allocation_id"]): row for row in shipment_allocations}
    for allocation in shipment_allocations:
        if rng.random() > 0.16:
            continue
        line = line_meta[str(allocation["order_line_id"])]
        processed_utc = pd.Timestamp(line["order_utc"]) + pd.Timedelta(days=int(rng.integers(8, 35)))
        return_currency = str(rng.choice(["USD", "EUR", "GBP", "PLN"], p=[0.40, 0.25, 0.15, 0.20]))
        return_timezone = str(rng.choice(timezone_keys))
        canonical_sku = str(line["canonical_sku"])
        refund_usd = (
            float(product_meta[canonical_sku]["base_price_usd"])
            * int(allocation["shipped_qty"])
            * float(rng.uniform(0.4, 1.1))
        )
        return_events.append(
            {
                "return_id": f"RET_{return_counter:07d}",
                "allocation_id": allocation["allocation_id"],
                "returned_qty": int(rng.integers(1, max(2, int(allocation["shipped_qty"]) + 1))),
                "returned_uom": allocation["shipped_uom"],
                "refund_amount": round(refund_usd / _rate_at(return_currency, processed_utc), 2),
                "refund_currency": return_currency,
                "return_timezone": return_timezone,
                "processed_at_local": _utc_to_local(processed_utc, return_timezone),
                "return_status": str(rng.choice(["ACCEPTED", "REJECTED"], p=[0.78, 0.22])),
            }
        )
        return_counter += 1

    shipped_allocations_by_line: dict[str, list[dict[str, object]]] = {}
    for allocation in shipment_allocations:
        shipment_status = shipment_meta[str(allocation["shipment_id"])]["shipment_status"]
        if shipment_status == "SHIPPED":
            shipped_allocations_by_line.setdefault(str(allocation["order_line_id"]), []).append(allocation)

    posted_invoice_lines = {
        str(line["order_line_id"]): str(line["invoice_line_id"])
        for line in invoice_lines
        for invoice in invoices
        if invoice["invoice_id"] == line["invoice_id"] and invoice["invoice_status"] == "POSTED"
    }
    candidate_lines = [
        order_line_id
        for order_line_id, meta in line_meta.items()
        if meta["line_status"] == "ACTIVE"
        and order_meta[str(meta["order_id"])]["order_status"] == "COMPLETE"
        and order_line_id in posted_invoice_lines
        and len(shipped_allocations_by_line.get(order_line_id, [])) >= 2
    ]
    def _shuffle_unique(items: list[str]) -> list[str]:
        unique_items = list(dict.fromkeys(str(item) for item in items))
        rng.shuffle(unique_items)
        return unique_items

    def _take(pool: list[str], count: int, used: set[str]) -> list[str]:
        if count <= 0:
            return []
        picked: list[str] = []
        for line_id in pool:
            if line_id in used:
                continue
            picked.append(line_id)
            used.add(line_id)
            if len(picked) == count:
                break
        if len(picked) != count:
            raise ValueError("Not enough candidate lines to create trap groups.")
        return picked

    def _allocation_base_units(order_line_id: str, allocation: dict[str, object]) -> int:
        shipment_id = str(allocation["shipment_id"])
        shipped_at = pd.Timestamp(shipment_meta[shipment_id]["ship_utc"])
        canonical_sku = str(line_meta[order_line_id]["canonical_sku"])
        units = _base_units_for(
            packaging_lookup,
            canonical_sku,
            str(allocation["shipped_uom"]),
            shipped_at,
        )
        return int(allocation["shipped_qty"]) * units

    def _force_allocation_cost(
        order_line_id: str,
        allocation_index: int,
        lot_id: str,
        target_cost_usd: float,
        shipped_uom: str | None = None,
        shipped_qty: int | None = None,
        cost_currency: str | None = None,
    ) -> None:
        allocation = shipped_allocations_by_line[order_line_id][
            allocation_index % len(shipped_allocations_by_line[order_line_id])
        ]
        if shipped_uom is not None:
            allocation["shipped_uom"] = shipped_uom
        if shipped_qty is not None:
            allocation["shipped_qty"] = shipped_qty
        shipment_id = str(allocation["shipment_id"])
        shipped_at = pd.Timestamp(shipment_meta[shipment_id]["ship_utc"])
        base_units = max(1, _allocation_base_units(order_line_id, allocation))
        if cost_currency is None:
            cost_currency = str(rng.choice(["EUR", "GBP", "PLN"]))
        lots.append(
            {
                "inventory_lot_id": lot_id,
                "lot_received_at_utc": _fmt(
                    pd.Timestamp(line_meta[order_line_id]["order_utc"])
                    - pd.Timedelta(days=17 + allocation_index)
                ),
                "unit_cost_per_base": round(
                    (target_cost_usd / base_units) / _rate_at(cost_currency, shipped_at),
                    2,
                ),
                "cost_currency": cost_currency,
                "lot_note": "standard",
            }
        )
        allocation["inventory_lot_id"] = lot_id

    def _add_adjustment(
        order_line_id: str,
        amount_usd: float,
        day_offset: int,
        is_reversed: int,
    ) -> None:
        nonlocal adjustment_counter
        invoice_line_id = invoice_line_by_order_line[order_line_id]
        adjustment_utc = pd.Timestamp(line_meta[order_line_id]["order_utc"]) + pd.Timedelta(days=day_offset)
        adjustment_currency = str(rng.choice(["USD", "EUR", "GBP", "PLN"]))
        adjustment_timezone = str(rng.choice(timezone_keys))
        invoice_adjustments.append(
            {
                "adjustment_id": f"ADJ_{adjustment_counter:07d}",
                "invoice_line_id": invoice_line_id,
                "adjustment_kind": "manual_credit",
                "signed_amount": round(amount_usd / _rate_at(adjustment_currency, adjustment_utc), 2),
                "currency": adjustment_currency,
                "adjustment_timezone": adjustment_timezone,
                "created_at_local": _utc_to_local(adjustment_utc, adjustment_timezone),
                "is_reversed": is_reversed,
            }
        )
        adjustment_counter += 1

    def _add_return(
        order_line_id: str,
        allocation_index: int,
        refund_usd: float,
        day_offset: int,
        status: str,
    ) -> None:
        nonlocal return_counter
        allocation = shipped_allocations_by_line[order_line_id][
            allocation_index % len(shipped_allocations_by_line[order_line_id])
        ]
        processed_utc = pd.Timestamp(line_meta[order_line_id]["order_utc"]) + pd.Timedelta(days=day_offset)
        refund_currency = str(rng.choice(["USD", "EUR", "GBP", "PLN"]))
        refund_timezone = str(rng.choice(timezone_keys))
        return_events.append(
            {
                "return_id": f"RET_{return_counter:07d}",
                "allocation_id": allocation["allocation_id"],
                "returned_qty": max(1, int(allocation["shipped_qty"])),
                "returned_uom": allocation["shipped_uom"],
                "refund_amount": round(refund_usd / _rate_at(refund_currency, processed_utc), 2),
                "refund_currency": refund_currency,
                "return_timezone": refund_timezone,
                "processed_at_local": _utc_to_local(processed_utc, refund_timezone),
                "return_status": status,
            }
        )
        return_counter += 1

    def _add_invoice_line(order_line_id: str, amount_usd: float) -> None:
        nonlocal invoice_line_counter
        source_line = next(
            line for line in invoice_lines if str(line["order_line_id"]) == order_line_id
        )
        invoice_lines.append(
            {
                "invoice_line_id": f"IL_{invoice_line_counter:07d}",
                "invoice_id": source_line["invoice_id"],
                "order_line_id": order_line_id,
                "gross_amount": round(amount_usd, 2),
                "discount_amount": 0.0,
                "tax_amount": 0.0,
                "currency": "USD",
            }
        )
        invoice_line_counter += 1

    invoice_by_id = {str(invoice["invoice_id"]): invoice for invoice in invoices}

    def _inflate_invoice_tax(order_line_id: str, tax_usd: float) -> None:
        source_line = next(
            line for line in invoice_lines if str(line["order_line_id"]) == order_line_id
        )
        invoice = invoice_by_id[str(source_line["invoice_id"])]
        invoice_utc = pd.Timestamp(line_meta[order_line_id]["order_utc"])
        currency = str(source_line["currency"])
        if "invoice_at_local" in invoice:
            local_ts = pd.Timestamp(str(invoice["invoice_at_local"]))
            offset = TIMEZONE_OFFSETS[str(invoice["invoice_timezone"])]
            invoice_utc = local_ts - pd.Timedelta(hours=offset)
        tax_delta = round(tax_usd / _rate_at(currency, invoice_utc), 2)
        source_line["gross_amount"] = round(float(source_line["gross_amount"]) + tax_delta, 2)
        source_line["tax_amount"] = round(float(source_line["tax_amount"]) + tax_delta, 2)

    order_lookup = {str(order["order_id"]): order for order in orders}
    order_line_lookup = {str(line["order_line_id"]): line for line in order_lines}
    invoices_by_order: dict[str, list[dict[str, object]]] = {}
    for invoice in invoices:
        invoices_by_order.setdefault(str(invoice["order_id"]), []).append(invoice)
    shipments_by_order: dict[str, list[dict[str, object]]] = {}
    for shipment in shipments:
        shipments_by_order.setdefault(str(shipment["order_id"]), []).append(shipment)
    invoice_lines_by_order_line: dict[str, list[dict[str, object]]] = {}
    for invoice_line in invoice_lines:
        invoice_lines_by_order_line.setdefault(
            str(invoice_line["order_line_id"]),
            [],
        ).append(invoice_line)

    def _line_invoice_ids(order_line_id: str) -> set[str]:
        return {
            str(invoice_line["invoice_line_id"])
            for invoice_line in invoice_lines_by_order_line.get(order_line_id, [])
        }

    def _line_allocation_ids(order_line_id: str) -> set[str]:
        return {
            str(allocation["allocation_id"])
            for allocation in shipment_allocations
            if str(allocation["order_line_id"]) == order_line_id
        }

    def _neutralize_existing_line_noise(order_line_id: str) -> None:
        invoice_line_ids = _line_invoice_ids(order_line_id)
        allocation_ids = _line_allocation_ids(order_line_id)
        for adjustment in invoice_adjustments:
            if str(adjustment["invoice_line_id"]) in invoice_line_ids:
                adjustment["signed_amount"] = 0.0
                adjustment["is_reversed"] = 1
        for return_event in return_events:
            if str(return_event["allocation_id"]) in allocation_ids:
                return_event["refund_amount"] = 0.0
                return_event["return_status"] = "REJECTED"

    def _controlled_line_clock(
        order_line_id: str,
        source_system: str,
        sku_code: str,
        canonical_sku: str,
        order_utc: pd.Timestamp,
        order_timezone: str,
        invoice_utc: pd.Timestamp,
        invoice_timezone: str,
        ship_utc: pd.Timestamp,
        warehouse_id: str,
    ) -> None:
        order_line = order_line_lookup[order_line_id]
        order_id = str(order_line["order_id"])
        order_line["source_system"] = source_system
        order_line["sku_code"] = sku_code
        order_line["ordered_qty"] = 1
        order_line["ordered_uom"] = "CASE"
        order_line["line_status"] = "ACTIVE"

        line_meta[order_line_id].update(
            {
                "order_utc": order_utc,
                "canonical_sku": canonical_sku,
                "used_reused_alias": True,
                "ordered_qty": 1,
                "ordered_uom": "CASE",
                "line_status": "ACTIVE",
            }
        )

        order_lookup[order_id].update(
            {
                "customer_timezone": order_timezone,
                "ordered_at_local": _utc_to_local(order_utc, order_timezone),
                "order_status": "COMPLETE",
            }
        )
        order_meta[order_id].update(
            {
                "order_utc": order_utc,
                "timezone_key": order_timezone,
                "order_status": "COMPLETE",
            }
        )

        for invoice in invoices_by_order[order_id]:
            invoice.update(
                {
                    "invoice_timezone": invoice_timezone,
                    "invoice_at_local": _utc_to_local(invoice_utc, invoice_timezone),
                    "invoice_status": "POSTED",
                }
            )
        for shipment in shipments_by_order[order_id]:
            shipment.update(
                {
                    "warehouse_id": warehouse_id,
                    "shipped_at_local": _utc_to_local(ship_utc, WAREHOUSE_TIMEZONES[warehouse_id]),
                    "shipment_status": "SHIPPED",
                }
            )
            shipment_meta[str(shipment["shipment_id"])].update(
                {
                    "ship_utc": ship_utc,
                    "warehouse_id": warehouse_id,
                    "shipment_status": "SHIPPED",
                }
            )

    def _invoice_utc_for(invoice: dict[str, object]) -> pd.Timestamp:
        return pd.Timestamp(str(invoice["invoice_at_local"])) - pd.Timedelta(
            hours=TIMEZONE_OFFSETS[str(invoice["invoice_timezone"])]
        )

    def _set_invoice_line_economics(
        order_line_id: str,
        net_revenue_usd: float,
        tax_usd: float,
        currency: str,
        discount_usd: float = 0.0,
    ) -> None:
        source_line = invoice_lines_by_order_line[order_line_id][0]
        invoice = invoice_by_id[str(source_line["invoice_id"])]
        invoice_utc = _invoice_utc_for(invoice)
        fx = _rate_at(currency, invoice_utc)
        source_line["currency"] = currency
        source_line["gross_amount"] = round(
            (net_revenue_usd + discount_usd + tax_usd) / fx,
            2,
        )
        source_line["discount_amount"] = round(discount_usd / fx, 2)
        source_line["tax_amount"] = round(tax_usd / fx, 2)
        order_line_lookup[order_line_id]["price_currency"] = currency

    line_count_by_order: dict[str, int] = {}
    for line in order_lines:
        line_count_by_order[str(line["order_id"])] = line_count_by_order.get(str(line["order_id"]), 0) + 1
    single_line_candidates = [
        order_line_id
        for order_line_id in candidate_lines
        if line_count_by_order[str(line_meta[order_line_id]["order_id"])] == 1
    ]

    controlled_used: set[str] = set()
    controlled_pool = _shuffle_unique(single_line_candidates)
    controlled_target_lines = _take(controlled_pool, 7, controlled_used)
    controlled_alias_decoy_lines = _take(controlled_pool, 7, controlled_used)

    target_alias_specs = [
        ("OMS_A", "A-SHARED-11", "PROD_014"),
        ("OMS_A", "A-SHARED-19", "PROD_019"),
        ("MARKET_B", "B-SHARED-07", "PROD_022"),
        ("MARKET_B", "B-SHARED-16", "PROD_004"),
        ("LEGACY_C", "C-SHARED-03", "PROD_009"),
        ("LEGACY_C", "C-SHARED-21", "PROD_014"),
        ("MARKET_B", "B-SHARED-07", "PROD_022"),
    ]
    alias_decoy_specs = [
        ("OMS_A", "A-SHARED-11", "PROD_004"),
        ("OMS_A", "A-SHARED-19", "PROD_009"),
        ("MARKET_B", "B-SHARED-07", "PROD_007"),
        ("LEGACY_C", "C-SHARED-03", "PROD_003"),
        ("LEGACY_C", "C-SHARED-21", "PROD_021"),
        ("MARKET_B", "B-SHARED-07", "PROD_007"),
        ("LEGACY_C", "C-SHARED-21", "PROD_021"),
    ]
    target_order_base = pd.Timestamp("2026-03-09 22:50:00")
    target_ship_base = pd.Timestamp("2026-03-10 00:20:00")
    for idx, order_line_id in enumerate(controlled_target_lines):
        source_system, sku_code, canonical_sku = target_alias_specs[idx]
        order_utc = target_order_base + pd.Timedelta(minutes=idx * 8)
        _neutralize_existing_line_noise(order_line_id)
        _controlled_line_clock(
            order_line_id,
            source_system,
            sku_code,
            canonical_sku,
            order_utc,
            "TZ_PACIFIC",
            order_utc + pd.Timedelta(hours=2),
            "TZ_PACIFIC",
            target_ship_base + pd.Timedelta(minutes=idx * 9),
            "WH_WEST",
        )
        _set_invoice_line_economics(
            order_line_id,
            6100 + idx * 130,
            160 + idx * 12,
            ["GBP", "PLN", "EUR", "GBP", "PLN", "EUR", "GBP"][idx],
        )

    alias_order_base = pd.Timestamp("2026-02-28 23:30:00")
    alias_ship_base = pd.Timestamp("2026-03-10 00:45:00")
    for idx, order_line_id in enumerate(controlled_alias_decoy_lines):
        source_system, sku_code, canonical_sku = alias_decoy_specs[idx]
        order_utc = alias_order_base + pd.Timedelta(minutes=idx * 3)
        _neutralize_existing_line_noise(order_line_id)
        _controlled_line_clock(
            order_line_id,
            source_system,
            sku_code,
            canonical_sku,
            order_utc,
            "TZ_CENTRAL_EU",
            pd.Timestamp("2026-03-01 00:08:00") + pd.Timedelta(minutes=idx * 5),
            "TZ_PACIFIC",
            alias_ship_base + pd.Timedelta(minutes=idx * 7),
            "WH_WEST",
        )
        _set_invoice_line_economics(
            order_line_id,
            3450 + idx * 95,
            120,
            ["PLN", "GBP", "EUR", "PLN", "GBP", "EUR", "PLN"][idx],
        )

    high_ratio_shared_codes = {
        "A-SHARED-11",
        "A-SHARED-19",
        "B-SHARED-07",
        "C-SHARED-21",
    }
    reused_candidates = [
        order_line_id for order_line_id in candidate_lines if line_meta[order_line_id]["used_reused_alias"]
    ]
    post_cutoff_reused = [
        order_line_id
        for order_line_id in reused_candidates
        if pd.Timestamp(line_meta[order_line_id]["order_utc"]) >= ALIAS_CUTOFF
    ]
    high_ratio_post_cutoff_reused = [
        order_line_id
        for order_line_id in post_cutoff_reused
        if str(order_line_lookup[order_line_id]["sku_code"]) in high_ratio_shared_codes
    ]
    pre_cutoff_reused = [
        order_line_id
        for order_line_id in reused_candidates
        if pd.Timestamp(line_meta[order_line_id]["order_utc"]) < ALIAS_CUTOFF
    ]
    packaging_candidates = [
        order_line_id
        for order_line_id in candidate_lines
        if product_meta[str(line_meta[order_line_id]["canonical_sku"])]["packaging_changed"]
    ]
    post_packaging_candidates = [
        order_line_id
        for order_line_id in packaging_candidates
        if any(
            pd.Timestamp(shipment_meta[str(allocation["shipment_id"])]["ship_utc"])
            >= PACKAGING_CUTOFF
            for allocation in shipped_allocations_by_line[order_line_id]
        )
    ]
    pre_packaging_candidates = [
        order_line_id
        for order_line_id in packaging_candidates
        if any(
            pd.Timestamp(shipment_meta[str(allocation["shipment_id"])]["ship_utc"])
            < PACKAGING_CUTOFF
            for allocation in shipped_allocations_by_line[order_line_id]
        )
    ]

    used_lines: set[str] = set(controlled_target_lines + controlled_alias_decoy_lines)
    target_lines = controlled_target_lines
    temporal_decoy_lines = controlled_alias_decoy_lines
    packaging_decoy_lines = _take(
        _shuffle_unique(pre_packaging_candidates + packaging_candidates),
        7,
        used_lines,
    )
    remaining_pool = _shuffle_unique([line_id for line_id in candidate_lines if line_id not in used_lines])
    reversed_decoy_lines = _take(remaining_pool, 8, used_lines)
    rejected_return_decoy_lines = _take(remaining_pool, 8, used_lines)
    row_explosion_decoy_lines = _take(remaining_pool, 8, used_lines)

    # 4. Inject leakage and decoys without adding answer markers to the data.
    target_costs_usd = [16600, 15400, 14300, 13200, 12600, 12000, 11400]
    target_credits_usd = [540, 590, 640, 690, 740, 790, 840]
    target_refunds_usd = [360, 400, 440, 480, 520, 560, 600]
    tax_trap_usd = [10800, 10350, 9900, 9450, 9000, 8550, 8100]
    for idx, order_line_id in enumerate(target_lines, start=1):
        _inflate_invoice_tax(order_line_id, tax_trap_usd[idx - 1])
        allocation_count = len(shipped_allocations_by_line[order_line_id])
        for allocation_index in range(allocation_count):
            _force_allocation_cost(
                order_line_id,
                allocation_index,
                (
                    f"LOT_{180 + idx:04d}"
                    if allocation_index == 0
                    else f"LOT_{3000 + idx * 10 + allocation_index:04d}"
                ),
                target_costs_usd[idx - 1] if allocation_index == 0 else 45 + idx * 6,
                shipped_uom="CASE" if allocation_index == 0 else "EA",
                shipped_qty=1,
                cost_currency=["GBP", "PLN", "EUR", "GBP", "PLN", "EUR", "GBP"][idx - 1],
            )
        _add_adjustment(
            order_line_id,
            -target_credits_usd[idx - 1],
            18 + idx,
            0,
        )
        _add_return(
            order_line_id,
            -1,
            target_refunds_usd[idx - 1],
            24 + idx,
            "ACCEPTED",
        )

    for idx, order_line_id in enumerate(temporal_decoy_lines, start=1):
        allocation_count = len(shipped_allocations_by_line[order_line_id])
        for allocation_index in range(allocation_count):
            _force_allocation_cost(
                order_line_id,
                allocation_index,
                (
                    f"LOT_{210 + idx:04d}"
                    if allocation_index == 0
                    else f"LOT_{3200 + idx * 10 + allocation_index:04d}"
                ),
                2450 + idx * 95 if allocation_index == 0 else 35 + idx * 4,
                shipped_uom="CASE" if allocation_index == 0 else "EA",
                shipped_qty=1,
                cost_currency=["PLN", "GBP", "EUR", "PLN", "GBP", "EUR", "PLN"][idx - 1],
            )

    for idx, order_line_id in enumerate(packaging_decoy_lines, start=1):
        _force_allocation_cost(
            order_line_id,
            0,
            f"LOT_{220 + idx:04d}",
            1300 + idx * 80,
            shipped_uom="CASE",
            shipped_qty=1,
        )

    for idx, order_line_id in enumerate(reversed_decoy_lines, start=1):
        _add_adjustment(order_line_id, -(9800 + idx * 880), 11 + idx, 1)

    for idx, order_line_id in enumerate(rejected_return_decoy_lines, start=1):
        _add_return(order_line_id, 0, 9800 + idx * 920, 19 + idx, "REJECTED")

    for idx, order_line_id in enumerate(row_explosion_decoy_lines, start=1):
        allocation_count = len(shipped_allocations_by_line[order_line_id])
        for _ in range(7):
            _add_invoice_line(order_line_id, 1050 + idx * 55)
        for allocation_index in range(min(4, allocation_count)):
            _force_allocation_cost(
                order_line_id,
                allocation_index,
                f"LOT_{3400 + idx * 10 + allocation_index:04d}",
                1900 + idx * 95,
            )
            _add_return(
                order_line_id,
                allocation_index,
                180 + idx * 18,
                29 + idx + allocation_index,
                "ACCEPTED",
            )

    # 5. Persist all tables as CSV files with stable row order.
    tables = {
        "timezone_offsets": timezone_offsets,
        "warehouses": warehouses.sort_values("warehouse_id", kind="mergesort"),
        "currency_rates": currency_rates.sort_values(["currency", "valid_from_utc"], kind="mergesort"),
        "product_catalog": products.sort_values("canonical_sku", kind="mergesort"),
        "product_packaging": product_packaging.sort_values(
            ["canonical_sku", "uom", "valid_from_utc"],
            kind="mergesort",
        ),
        "sku_alias_history": sku_alias_history.sort_values(
            ["source_system", "sku_code", "valid_from_utc"],
            kind="mergesort",
        ),
        "inventory_lots": pd.DataFrame(lots).sort_values("inventory_lot_id", kind="mergesort"),
        "orders": pd.DataFrame(orders).sort_values("order_id", kind="mergesort"),
        "order_lines": pd.DataFrame(order_lines).sort_values("order_line_id", kind="mergesort"),
        "shipments": pd.DataFrame(shipments).sort_values("shipment_id", kind="mergesort"),
        "shipment_allocations": pd.DataFrame(shipment_allocations).sort_values("allocation_id", kind="mergesort"),
        "invoices": pd.DataFrame(invoices).sort_values("invoice_id", kind="mergesort"),
        "invoice_lines": pd.DataFrame(invoice_lines).sort_values("invoice_line_id", kind="mergesort"),
        "invoice_adjustments": pd.DataFrame(invoice_adjustments).sort_values("adjustment_id", kind="mergesort"),
        "return_events": pd.DataFrame(return_events).sort_values("return_id", kind="mergesort"),
    }

    for table_name, frame in tables.items():
        frame.to_csv(output_dir / f"{table_name}.csv", index=False)


if __name__ == "__main__":
    generate_data(output_path="..")
