from __future__ import annotations

from pathlib import Path

import pandas as pd


DATASET_ID = "fulfillment_margin_audit"
TABLE_NAMES = [
    "orders",
    "order_lines",
    "sku_alias_history",
    "product_catalog",
    "product_packaging",
    "shipments",
    "shipment_allocations",
    "inventory_lots",
    "invoices",
    "invoice_lines",
    "invoice_adjustments",
    "return_events",
    "warehouses",
    "timezone_offsets",
    "currency_rates",
]


def _load_tables(data_folder: str) -> dict[str, pd.DataFrame]:
    dataset_path = Path(data_folder)
    return {name: pd.read_csv(dataset_path / f"{name}.csv") for name in TABLE_NAMES}


def _add_utc_timestamp(
    frame: pd.DataFrame,
    offsets: pd.DataFrame,
    local_col: str,
    timezone_col: str,
    output_col: str,
) -> pd.DataFrame:
    result = frame.copy()
    result["_row_id"] = range(len(result))
    merged = result.merge(
        offsets,
        left_on=timezone_col,
        right_on="timezone_key",
        how="left",
        suffixes=("", "_offset"),
    )
    merged[local_col] = pd.to_datetime(merged[local_col])
    merged["valid_from_utc"] = pd.to_datetime(merged["valid_from_utc"])
    merged["valid_to_utc"] = pd.to_datetime(merged["valid_to_utc"])
    merged[output_col] = merged[local_col] - pd.to_timedelta(
        merged["utc_offset_hours"],
        unit="h",
    )
    matched = merged[
        (merged["valid_from_utc"] <= merged[output_col])
        & (merged[output_col] < merged["valid_to_utc"])
    ].copy()
    _assert_one_match(
        matched,
        "_row_id",
        len(result),
        f"timezone conversion for {local_col}",
    )
    return matched.drop(
        columns=[
            "_row_id",
            "timezone_key",
            "valid_from_utc",
            "valid_to_utc",
            "utc_offset_hours",
        ]
    )


def _temporal_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: list[str],
    time_col: str,
    description: str,
) -> pd.DataFrame:
    left_copy = left.copy()
    left_copy["_row_id"] = range(len(left_copy))
    right_copy = right.copy()
    right_copy["valid_from_utc"] = pd.to_datetime(right_copy["valid_from_utc"])
    right_copy["valid_to_utc"] = pd.to_datetime(right_copy["valid_to_utc"])
    merged = left_copy.merge(right_copy, on=on, how="left", suffixes=("", "_lookup"))
    matched = merged[
        (merged["valid_from_utc"] <= merged[time_col])
        & (merged[time_col] < merged["valid_to_utc"])
    ].copy()
    _assert_one_match(matched, "_row_id", len(left_copy), description)
    return matched.drop(columns=["_row_id", "valid_from_utc", "valid_to_utc"])


def _assert_one_match(
    frame: pd.DataFrame,
    row_col: str,
    expected_rows: int,
    description: str,
) -> None:
    counts = frame.groupby(row_col).size()
    has_missing_rows = len(counts) != expected_rows
    has_duplicate_rows = not counts.empty and (counts.min() != 1 or counts.max() != 1)
    if has_missing_rows or counts.empty or has_duplicate_rows:
        raise ValueError(f"Expected exactly one match per row for {description}.")


def _fx_to_usd(
    frame: pd.DataFrame,
    rates: pd.DataFrame,
    currency_col: str,
    time_col: str,
    amount_col: str,
    output_col: str,
) -> pd.DataFrame:
    rates_for_join = rates.rename(columns={"currency": currency_col})
    converted = _temporal_join(
        frame,
        rates_for_join,
        [currency_col],
        time_col,
        f"FX lookup for {amount_col}",
    )
    converted[output_col] = converted[amount_col] * converted["usd_rate"]
    return converted.drop(columns=["usd_rate"])


def _prepare_timestamps(tables: dict[str, pd.DataFrame]) -> None:
    offsets = tables["timezone_offsets"]
    tables["orders"] = _add_utc_timestamp(
        tables["orders"],
        offsets,
        "ordered_at_local",
        "customer_timezone",
        "ordered_at_utc",
    )
    shipments = tables["shipments"].merge(tables["warehouses"], on="warehouse_id", how="left")
    tables["shipments"] = _add_utc_timestamp(
        shipments,
        offsets,
        "shipped_at_local",
        "warehouse_timezone",
        "shipped_at_utc",
    )
    tables["invoices"] = _add_utc_timestamp(
        tables["invoices"],
        offsets,
        "invoice_at_local",
        "invoice_timezone",
        "invoice_at_utc",
    )
    tables["invoice_adjustments"] = _add_utc_timestamp(
        tables["invoice_adjustments"],
        offsets,
        "created_at_local",
        "adjustment_timezone",
        "created_at_utc",
    )
    tables["return_events"] = _add_utc_timestamp(
        tables["return_events"],
        offsets,
        "processed_at_local",
        "return_timezone",
        "processed_at_utc",
    )


def _eligible_lines(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = tables["orders"]
    order_lines = tables["order_lines"]
    invoices = tables["invoices"]
    invoice_lines = tables["invoice_lines"]
    shipments = tables["shipments"]
    allocations = tables["shipment_allocations"]

    posted_invoice_lines = invoice_lines.merge(
        invoices[invoices["invoice_status"] == "POSTED"][["invoice_id"]],
        on="invoice_id",
        how="inner",
    )[["order_line_id"]].drop_duplicates()

    shipped_lines = allocations.merge(
        shipments[shipments["shipment_status"] == "SHIPPED"][["shipment_id"]],
        on="shipment_id",
        how="inner",
    )[["order_line_id"]].drop_duplicates()

    eligible = order_lines.merge(
        orders[orders["order_status"] == "COMPLETE"][["order_id", "ordered_at_utc"]],
        on="order_id",
        how="inner",
    )
    eligible = eligible[eligible["line_status"] == "ACTIVE"].copy()
    eligible = eligible.merge(posted_invoice_lines, on="order_line_id", how="inner")
    eligible = eligible.merge(shipped_lines, on="order_line_id", how="inner")

    return _temporal_join(
        eligible,
        tables["sku_alias_history"],
        ["source_system", "sku_code"],
        "ordered_at_utc",
        "SKU alias lookup",
    )


def _invoice_revenue(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    invoice_lines = tables["invoice_lines"]
    posted_invoices = tables["invoices"][tables["invoices"]["invoice_status"] == "POSTED"]
    revenue = invoice_lines.merge(
        posted_invoices[["invoice_id", "invoice_at_utc"]],
        on="invoice_id",
        how="inner",
    )
    revenue["net_amount"] = (
        revenue["gross_amount"] - revenue["discount_amount"] - revenue["tax_amount"]
    )
    revenue = _fx_to_usd(
        revenue,
        tables["currency_rates"],
        "currency",
        "invoice_at_utc",
        "net_amount",
        "invoice_revenue_usd",
    )
    return _sum_by_line(revenue, "invoice_revenue_usd")


def _invoice_adjustments(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    adjustments = tables["invoice_adjustments"]
    active_adjustments = adjustments[adjustments["is_reversed"] == 0].copy()
    active_adjustments = active_adjustments.merge(
        tables["invoice_lines"][["invoice_line_id", "order_line_id"]],
        on="invoice_line_id",
        how="inner",
    )
    active_adjustments = _fx_to_usd(
        active_adjustments,
        tables["currency_rates"],
        "currency",
        "created_at_utc",
        "signed_amount",
        "adjustments_usd",
    )
    return _sum_by_line(active_adjustments, "adjustments_usd")


def _return_refunds(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    accepted_returns = tables["return_events"]
    accepted_returns = accepted_returns[accepted_returns["return_status"] == "ACCEPTED"].copy()
    accepted_returns = accepted_returns.merge(
        tables["shipment_allocations"][["allocation_id", "order_line_id"]],
        on="allocation_id",
        how="inner",
    )
    accepted_returns = _fx_to_usd(
        accepted_returns,
        tables["currency_rates"],
        "refund_currency",
        "processed_at_utc",
        "refund_amount",
        "refunds_usd",
    )
    return _sum_by_line(accepted_returns, "refunds_usd")


def _shipment_costs(
    tables: dict[str, pd.DataFrame],
    eligible: pd.DataFrame,
) -> pd.DataFrame:
    shipped_allocations = tables["shipment_allocations"].merge(
        tables["shipments"][tables["shipments"]["shipment_status"] == "SHIPPED"][
            ["shipment_id", "shipped_at_utc"]
        ],
        on="shipment_id",
        how="inner",
    )
    shipped_allocations = shipped_allocations.merge(
        eligible[["order_line_id", "canonical_sku"]],
        on="order_line_id",
        how="inner",
    )

    packaging = tables["product_packaging"].rename(columns={"uom": "shipped_uom"})
    shipped_allocations = _temporal_join(
        shipped_allocations,
        packaging,
        ["canonical_sku", "shipped_uom"],
        "shipped_at_utc",
        "packaging lookup",
    )
    shipped_allocations["shipped_base_units"] = (
        shipped_allocations["shipped_qty"] * shipped_allocations["base_units_per_uom"]
    )

    costs = shipped_allocations.merge(
        tables["inventory_lots"],
        on="inventory_lot_id",
        how="inner",
    )
    costs["cost_amount"] = costs["shipped_base_units"] * costs["unit_cost_per_base"]
    costs = _fx_to_usd(
        costs,
        tables["currency_rates"],
        "cost_currency",
        "shipped_at_utc",
        "cost_amount",
        "cost_usd",
    )
    return _sum_by_line(costs, "cost_usd")


def _sum_by_line(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return (
        frame.groupby("order_line_id", as_index=False)[value_col]
        .sum()
        .sort_values("order_line_id", kind="mergesort")
    )


def solve(data_folder: str) -> list[str]:
    tables = _load_tables(data_folder)
    _prepare_timestamps(tables)

    eligible = _eligible_lines(tables)
    invoice_revenue = _invoice_revenue(tables)
    adjustments = _invoice_adjustments(tables)
    refunds = _return_refunds(tables)
    costs = _shipment_costs(tables, eligible)

    result = eligible[["order_line_id"]].drop_duplicates()
    for component in [invoice_revenue, adjustments, refunds, costs]:
        result = result.merge(component, on="order_line_id", how="left")
    result = result.fillna(
        {
            "invoice_revenue_usd": 0.0,
            "adjustments_usd": 0.0,
            "refunds_usd": 0.0,
            "cost_usd": 0.0,
        }
    )
    result["margin_usd"] = (
        result["invoice_revenue_usd"]
        + result["adjustments_usd"]
        - result["refunds_usd"]
        - result["cost_usd"]
    ).round(2)

    return (
        result.sort_values(["margin_usd", "order_line_id"], kind="mergesort")
        .head(7)["order_line_id"]
        .tolist()
    )


if __name__ == "__main__":
    dataset_path = Path(__file__).resolve().parents[2] / "datasets" / DATASET_ID
    print(solve(str(dataset_path)))
