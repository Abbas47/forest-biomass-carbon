# Forest biomass from satellite images

How much wood stands in a forest, worked out from satellite images? This project estimates aboveground biomass in
parts of Austria and Greece from Sentinel-2, ALOS PALSAR-2 radar and terrain, and checks where the estimates can and
cannot be trusted.

The model is a small neural network that I trained from scratch, averaged with CatBoost. On 8,233 test spots its
error is **8.8% lower** than a tree model trained on the same data. In dense forest it is still far off.

![Error and uncertainty of the models](europe/research/comparison.png)

## Results

| | Tree model | This model |
|---|---:|---:|
| Typical error (RMSE) | 66.55 Mg/ha | **60.72 Mg/ha** |
| Mean absolute error | 48.12 Mg/ha | **41.92 Mg/ha** |

- **The average hides the worst cases.** The 90% ranges contain the reference value 90.4% of the time overall. But of the
  14 Greek spots above 400 Mg/ha, they contain none.
- **Cleaning the reference data did not help.** I recovered missing quality information for 33,380 of 36,642 spots
  and tried four corrections. The best changed the error from 67.09 to 67.07 Mg/ha, so I kept the original model.
- **For an average over many spots, the model helps more.** With 120 sampled records, using the model lowered the error of
  the mean from 7.32 to 5.76 Mg/ha. This was tested on the existing records, not in a new forest.
- **It does not travel well.** An [earlier version](PILOT.md) tested in Nepal, which it had never seen, had an error of
  118.90 Mg/ha and explained almost none of the variation (R² 0.04).

**Two things to know about these numbers.** The reference values are GEDI laser estimates, not field measurements. And I
had used the 8,233 test spots once before, to set the uncertainty ranges of an earlier model. They played no part in
training, choosing or calibrating this one, but they are not a completely fresh test.

## How it works

```mermaid
flowchart LR
    A[Sentinel-2, radar, terrain] --> B[Split into separate areas]
    B --> C[Small CNN + CatBoost]
    C --> D[Test and set ranges]
    D --> E[Biomass and its uncertainty]
```

1. **Split by area.** 25,588 spots for training and choosing the model, 2,821 for the uncertainty ranges and 8,233 for
   the test. Spots in different groups are more than 2 km apart.
2. **Train two models.** The network sees image patches. CatBoost sees summary values, location and season. Their
   average did best in four rounds of testing on held-out areas.
3. **Set the ranges** on spots that neither model was trained on.

The model uses location, so it fills gaps between known areas. That says nothing about the rest of Europe.

## Run the example

Python 3.11 or newer; a CPU is enough.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev,research]'

python -m biomass_carbon.research_predict \
  --features europe/research/example_features.csv \
  --patches europe/research/example_patches.npy \
  --output run-output/example_predictions.csv

python -m pytest -q
```

This runs the saved model on eight real spots. The [expected output](europe/research/example_expected_predictions.csv)
is in the repository. The model files are Python objects, so only load them from a copy you trust.

To train again you need about 6.9 GB of source images. The steps are in the
[research report](europe/research/README.md#reproduce), and the data-cleaning and sampling tests are in
[experiments/industry](experiments/industry/README.md).

## Limits

- **Dense forest is underestimated.** Do not use this for carbon accounting of a single forest.
- **10 m pixels are not 10 m accuracy.** A GEDI spot is about 25 m wide.
- **Carbon stock is not a carbon credit.** Carbon here is biomass times 0.47. Change over time, soil and roots are not covered.
- **No field plots.** Independent plots or airborne laser data would be the next thing to add.

## More detail

- [Model and test report](europe/research/README.md) and [checks](europe/research/VALIDATION.md)
- [Reference data, corrections and sampling](europe/industry/README.md)
- [First version and the Nepal test](PILOT.md)

## Data and licence

My code is [MIT](LICENSE). The AGBD data and everything made from it, including the trained models, are
**CC BY-NC 4.0**, so not for commercial use. See [DATA_LICENSE.md](DATA_LICENSE.md).

- Sialelli, G., Peters, T., Wegner, J. D. and Schindler, K. (2025). [AGBD: A Global-scale Biomass Dataset](https://doi.org/10.5194/isprs-annals-X-G-2025-829-2025). [AGBD-Lite](https://huggingface.co/datasets/prs-eth/AGBD-Lite), [AGBD_raw](https://huggingface.co/datasets/prs-eth/AGBD_raw).
- Carbon fraction: [IPCC 2006 Guidelines, Volume 4, Chapter 4](https://www.ipcc-nggip.iges.or.jp/public/2006gl/pdf/4_Volume4/V4_04_Ch4_Forest_Land.pdf).

Related: [forest height](https://github.com/Abbas47/forest-height-ml) and
[super-resolution for tree maps](https://github.com/Abbas47/sentinel-sr-benchmark).
