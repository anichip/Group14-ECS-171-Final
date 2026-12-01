# Tuning race demo

Open `index.html` directly in a browser (double-click). It works offline: no server, no internet, no libraries.

- **Start race / Space**: animates all three tuners through the 500-epoch budget.
- **Slider**: scrub to any point in the race.
- **Distance**: x-axis in epochs or wall-clock minutes.
- **Race**: average of seeds 0-2, or a single seed's run.
- Hover the chart for exact values; "Show the numbers as a table" lists every seed.

The data comes from the saved results CSVs. After re-running any method, regenerate it with:

```
python demo/build_data.py
```
