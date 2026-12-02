# SECOORA Radial QC and Total Vectors

A Streamlit app for IOOS ERDDAP radial data from FIT, FAU, UM/UMiami, and USF. It offers two views:

- **Individual radial QC:** look up available radial file times for one radar/date, fetch one selected radial file, calculate QC, and plot speed-scaled radial arrows.
- **Hourly total vectors:** select multiple radar datasets and a UTC center hour. The app looks up timestamps first, fetches radial files only in the center hour's ±30-minute window, applies the same QC settings to every contributing radial observation, then calculates and plots UWLS total vectors. It can optionally show crossing angles and exclude PRIMARY-fail radial observations before the vector solve.

Both workflows query ERDDAP tableDAP rows. The app does not download or modify source `.ruv` files and does not write to ERDDAP.

## Run locally on Windows

1. Install Python 3.10 or newer.
2. Open PowerShell in this folder.
3. Create and activate a virtual environment, then install the dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   streamlit run app.py
   ```

The app opens in a browser. For individual QC, select an operator, radar, and date, find available radial file times, then select one radial file. For total vectors, select two or more radar datasets, choose the UTC center hour, and find the available radials.

## Tunable QC and vector settings

The QC settings are shared by both workflows:

- Q202 warning and failure speeds
- Q203 invalid VFLG bit mask
- Q205 velocity difference, range and bearing neighborhood scales, neighborhood radius, and minimum neighbors
- Q206 warning and failure velocity differences and maximum time gap
- PRIM flag codes: 1 = Pass · 2 = Not evaluated · 3 = Suspect · 4 = Fail

Total-vector controls include grid spacing, radial search radius, radial and total speed limits, minimum contributing observations, minimum radar count, maximum HDOP, fail-radial exclusion, crossing-angle overlay and proximity, and separate radial/vector arrow scales.

The **IOOS HFRNet 2 km (USEGC)** and **6 km (USEGC)** presets use published US East Coast and Gulf product processing metadata: 2/6 km grid spacing, 3/10 km search radius, 300 cm/s radial and total speed limits, at least 3 radials from 2 sites, and maximum HDOP 1.25. This app uses its own exploratory grid placement, so its vector results are not a bit-for-bit reproduction of NOAA’s production grid.

Regional QC presets set Q202 and Q205 to the documented Gulf Stream or shelf-water thresholds. Q206 remains an exploratory local calculation.

Q201 cannot be evaluated because ERDDAP tableDAP rows do not include the source LLUV header. Q205 and Q206 are local exploratory implementations and may differ from an operational QARTOD pipeline. Q206 compares only matching range/bearing bins between files; bins without a prior-file match remain not evaluated. The hourly vectors are exploratory UWLS estimates from the available radial rows.

## Data retrieval behavior

- The app queries distinct timestamps first; it does not download all rows for the day or hour just to list times.
- Individual QC fetches the selected radial file. It fetches one preceding radial file when Q206 or PRIMARY needs temporal comparison.
- The vector view fetches radial files only in the selected one-hour window (±30 minutes). If Q206/PRIMARY is selected, it also fetches the immediately preceding available radial file per radar for comparison.
- ERDDAP's `distinct()` query returns a small timestamp list, although the ERDDAP server may still need to scan source rows to produce it. Data responses are cached in the app process for five minutes.

## Streamlit Community Cloud

Put `app.py`, `ioos_erddap_radial_viewer.py`, and `requirements.txt` at the root of a GitHub repository. Deploy `app.py` as the entrypoint from Community Cloud. The server needs outbound HTTPS access to `hfradar.ioos.us`. Streamlit Community Cloud handles the runtime and web server; no separate VM or domain is required for an initial public trial.

## Credits

- [NOAA IOOS HFRNet](https://github.com/ioos/hfrnet-rtv) for the published HFRNet vector-processing parameters used by the USEGC presets.
- [HFRadarPy](https://github.com/rowg/HFRadarPy) for the HF-radar processing library and examples informing this viewer.
