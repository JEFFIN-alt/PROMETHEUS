# Architectural amendment 003 | CHRONOS temporal intelligence

Engineering Review 007 approves CHRONOS as a future roadmap extension. Implementation requires a separate milestone. The original master specification and earlier amendments retain their historical meaning.

## Mission and task scope

MISSION TITAN will study Remaining Useful Life (RUL) prediction from multivariate sensor histories in NASA C-MAPSS turbofan degradation data. Other future tasks include time-series regression, forecasting, sequence classification and temporal anomaly detection. Candidate families include 1D CNNs, LSTM, GRU, TCN, temporal Transformers and evolved hybrid temporal architectures. Deployment efficiency must be measured on an identified target with a defined window shape, precision and benchmark protocol.

## Scientific contracts before implementation

Define stable engine, trajectory, cycle and window identities, channel names and units, sampling times, feature order, missing-value policy and raw content encoding. Version window length, stride, horizon, padding/masks, censoring, RUL construction and any target clipping. Separate engines before generating windows. Prevent overlapping windows or related engine histories from crossing selection boundaries. Preserve chronological prediction cutoffs, fit preprocessing only on eligible training observations and retain the official test boundary. Define regression target dtype, shape and units, plus evaluation aggregation by window or engine. Version RMSE, MAE and the NASA asymmetric scoring formula including sign convention and evaluated prediction point.

## Integration with the common engine

MEMORY owns versioned dataset, split, scientific, runtime and compatibility records. Its digest keys, canonical payloads, runs, attempts, events and fencing can accommodate new temporal manifest schemas without replacing the relational core. The current dataset writer requires integer class indices. Image geometry, class maps, 2D model factories, image batch checks, cross-entropy and accuracy belong to the current classification implementation. The current splitter handles individual sample IDs and has no engine-group or temporal cutoff guarantee. A future task/adapter should add typed continuous targets, sequence input/target metadata, entity-group assignments, stable derived window membership, temporal loss and metrics, and task-appropriate model factories. Version and test these contracts alongside the existing readers. Test unseen-engine separation, chronological causality, train-only transforms, target alignment and hand-calculated metrics before using mission results.

Use HIVE for orchestration, DARWIN for architecture evolution, PHOENIX for tuning, GUARDIAN for resource admission, SENTINEL for dataset quality and leakage checks, ATLAS for target measurements, INSIGHT for error analysis and EXPORT for model packaging. These are integration directions for their respective approved future implementations. CHRONOS extends the shared research engine.

## Optional research proposal

ORACLE is an exploratory proposal only. Its purpose, evidence requirements, costs and privacy boundaries would require separate review. An LLM or paid API must remain optional. Core experiments, verification and deployment must remain usable independently.
