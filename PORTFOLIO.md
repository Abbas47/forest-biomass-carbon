# Portfolio positioning

Suggested repository name: `forest-biomass-carbon`

Suggested description: “Satellite biomass estimation with spatial validation, CNN–CatBoost fusion, uncertainty audits and sampling-based inventory inference.”

Suggested topics: `remote-sensing`, `earth-observation`, `geospatial`, `biomass`, `forest-carbon`, `pytorch`, `catboost`, `uncertainty-quantification`, `spatial-cross-validation`.

## CV or project summary

Built a reproducible satellite biomass pipeline combining Sentinel-2, radar and a compact CNN–CatBoost ensemble; reduced RMSE by 8.8% against a matched baseline on 8,233 reserved spatial observations, with disclosed reference and assessment limitations. Added spatial leakage controls, conditional uncertainty audits, reference-metadata recovery and 47 software tests.

Investigated four data-correction variants and retained the original model when gains were inconclusive. Implemented a stratified prediction-assisted estimator that reduced mean-estimation RMSE by 21.3% in repeated sampling of existing GEDI records; independent field validation remains future work.

## Interview discussion

Explain why spatial validation differs from random patch splitting, why GEDI reference uncertainty matters, why apparently correct overall interval coverage can fail in dense forests, and why an inventory estimate needs probability sampling. Discuss the negative experiments and what evidence would justify the next data investment.

Describe this as an independent research/engineering project, not a peer-reviewed result, state-of-the-art benchmark, Europe-wide inventory service or verified carbon-credit product. Its value for a PhD application is a clear research question and honest analysis; its engineering value is reproducible geospatial preparation, working inference and validation.
