# factory-heat-tracker

Tracks how hot a factory runs, using free Landsat satellite images, and tests whether that heat says anything about the company's revenue before it is reported.

![Simulated site heat over time](docs/heat.gif)

> **The pictures and numbers here come from a simulated steelworks**, stored in the same format as Landsat data. The real-data downloader is included and tested against sample files, but has not yet been run against the live service.

## Run it

```bash
pip install -e .
factory-heat-tracker demo              # simulated site with a real link to revenue
factory-heat-tracker demo --unlinked   # revenue is random: the test should find nothing
```

With real satellite data (no account or key needed):

```bash
pip install -e ".[live]"
factory-heat-tracker fetch sites/gary-works.json --start 2018-01-01 --end 2025-12-31
factory-heat-tracker analyse sites/gary-works.json --revenue revenue.csv
```

`revenue.csv` needs two columns, `quarter_end` and `revenue`. To add a site, copy the JSON file and change the box and outline. The Gary Works outline is hand-drawn and approximate.

## How it works

1. Convert each thermal image to kelvin and mask cloud, shadow and snow.
2. Subtract the median of the land around the site on the same day. This removes weather and most of the season.
3. Average the heat above background inside the site. Scenes with under 60% of the site visible are dropped.
4. Compare each quarter with the same quarter a year earlier.
5. Forecast revenue growth using only earlier quarters, and compare with always guessing the past average.
6. Shuffle the heat data 2,000 times to see how often luck does as well.

## Demo results

| Revenue is... | Correlation | Skill over past average | Shuffle test |
|---|---|---|---|
| driven by activity | 0.95 | 91% | p < 0.001 |
| random | -0.01 | -49% | p = 0.99 |

![Heat index and forecast](docs/index.png)

These show the method finds a link when one exists and stays quiet when it does not. They say nothing about how strong the link is for a real company, where it is likely to be far weaker.

## Limits

- Landsat 8 and 9 together pass about once every 8 days, and clouds remove many of those scenes.
- One plant is rarely a whole company, and prices move revenue as well as volume does.
- Each quarter is one data point, so even eight years is a small sample.

## Tests

`pip install -e ".[dev,live]" && pytest`

Not investment advice.
