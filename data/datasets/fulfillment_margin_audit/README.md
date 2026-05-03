# Fulfillment margin audit dataset

This dataset is fully synthetic and generated deterministically.

To regenerate the CSV files, run the generation script from its own directory:

```bash
cd data/datasets/fulfillment_margin_audit/generation
python generate.py
```

The script writes one CSV file per table one level above the generation
directory.

The dataset models fragmented order fulfillment. The hard parts are temporal
SKU aliases, local-to-UTC timestamp conversion, temporal packaging conversions,
foreign currency conversion, and aggregation before joining line-level invoices,
shipment allocations, returns, and invoice adjustments. Several controlled
boundary cases are mixed into the random background data so that using the
wrong event time, including reversed or rejected events, or double-counting
multi-grain rows materially changes the ranked result.
