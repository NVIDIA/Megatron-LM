# Irregular multichannel observations

Run preparation from the repository root with Python 3.12+ and NumPy.
Download the ZIP for Georges Hebrail and Alice Berard's *Individual Household Electric Power
Consumption* dataset (CC BY 4.0). The preparer checks the archive, original member and
raw excerpt before converting any observations. [UCI dataset and license](https://doi.org/10.24432/C58K54)

```sh
python -m examples.timeseries.prepare --source-format uci-household \
  --source /path/to/household.zip --output /tmp/power-measured
python -m examples.timeseries.prepare --source-format uci-household --irregular \
  --source /path/to/household.zip --output /tmp/power-multirate
```

The excerpt runs from 23 April through 6 May 2007 (local civil time). The training,
validation and test periods start on 23 April, 30 April and 3 May. The 64-minute
histories have a five-minute-ahead active-power outcome in the same split.
Missing measurements retain an explicit observed bit. Both profiles add a binary
indicator for positive sub-metering 2 with its source's family ID. The irregular
profile retains voltage on minute residues 0, 1 and 4 modulo 7, and sub-metering 1
on residue 0 modulo 11. Availability at acquisition is an example assumption.

```python
from examples.timeseries.data import TemporalDataset

data = TemporalDataset("/tmp/power-measured/manifest.json")
first = data[0]
print(first.window.window_id, first.events.value[first.events.observed][:5])
```

## Supplying another source

Use `--source-format events-v1 --source DIRECTORY`. Provide the following files.

- `registry.json` declares `major: 1`, `time_unit: "us"`, ordered flag IDs,
  canonical units and channels. Each channel has an integer channel and modality ID,
  label, canonical unit, kind (continuous or binary), presentation (waveform or event),
  role (target, past_only, known_future or static), derivation family and source identity.
  Convert input units and align source clocks before preparation.
- `windows.jsonl` contains one JSON object per window with dataset_id, entity_id,
  encounter_id (may be empty), record_id, window_id, a_us, b_us, origin_us and split
  (train, validation or test). Histories include a_us and exclude b_us. Supply a window
  entry even when it has no events. By default every entity belongs to exactly one split.
  For a single timeline, `splits.json` may declare mode `chronological` and integer
  `intervals` indexed by split.
- `events.csv` contains the header below. Add `flag_known.ID,flag_value.ID` for each
  registered flag. Write integer microseconds and 0/1 booleans. A missing value or
  unknown availability time may be blank. An observed binary value must equal 0 or 1.
  Distinct sequence numbers denote distinct observations. An exact retransmission
  coalesces. Model input selection can impose a stricter as-of revision policy.
- Optional `availability.csv` has columns dataset_id, record_id, channel_id, start_us,
  end_us, state, issued_us and source_seq. States are available, unavailable and unknown.
  An empty issue time or a revision issued after the origin is ineligible.

```csv
dataset_id,entity_id,encounter_id,record_id,channel_id,event_time_us,available_time_known,available_time_us,source_seq,observed,value
example,meter,,record,1,0,1,0,0,1,0
example,meter,,record,1,60000000,0,,1,0,
```

Publication uses same-filesystem hard links and directory fsync on a local POSIX
filesystem. Each output directory identifies one immutable version. Repeating a successful
publication with identical inputs converges on the same manifest. Choose a new output
directory for changed data. The reader verifies every referenced digest on open. Forecast
labels are written separately to `labels.json`, bound to the published manifest digest.
The neutral CSV importer currently holds the unsorted input in memory during canonicalization.

Run the offline tests with the real ZIP provisioned locally.

```sh
MEGATRON_UCI_HOUSEHOLD_ZIP=/path/to/household.zip python -m pytest \
  --confcutdir=tests/unit_tests/temporal_jepa tests/unit_tests/temporal_jepa/test_data.py
```
