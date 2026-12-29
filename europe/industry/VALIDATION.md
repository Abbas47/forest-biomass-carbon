# Verification

- All **47 package tests passed**, including census recovery, exact constant-residual bias correction, rejection of invalid samples, geometry conservation, unknown flag handling and target-independent quality weights.
- All 16 new CatBoost development fits completed: two geometry candidates and two weighting candidates across the same four spatial folds. Every 25,588-row OOF candidate table is complete, finite and has unique source IDs.
- Comparison uses the same country/fold RMSE definition as the retained model. All four conditional spatial-block bootstrap intervals include zero; v0.2 artifacts remain unchanged. No new assessment-based model selection occurred.
- Joined metadata has 36,642 unique source IDs; 33,380 matched and 3,262 remain unmatched. The joined file SHA256 matches the provenance record. All 202 raw flag values of 255 decode to unknown.
- The packaged quality-weight helper exactly reproduces the executed uncertainty/lag formula on development data. The original target is unchanged. Package and experiment sources compile.
- 1,000 sampling replicates per budget were completed at 60, 120 and 240 total records. These test sampling inference over existing records, not field accuracy or geographic representativeness.
- AGBref source archive MD5 was verified; coverage/quality gate rejected direct footprint validation.

Frozen v0.2 point-model assessment numbers are retained only as context. The new corrections were tested on development folds; the estimator demonstration uses existing assessment records as its explicitly defined finite collection. No fresh independent validation data were obtained.
