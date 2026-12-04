# S&P 500 membership cache

`sp500_membership.csv` is a point-in-time membership table.

- Fetched on **2026-11-30**.
- Current constituents: <https://en.wikipedia.org/wiki/List_of_S%26P_500_companies>
- Dated additions and removals: <https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500>
- `start` and `end` are inclusive calendar dates. An empty `end` means the name was still a member on the fetch date.
- `start_known` is false when the changes table records a removal but not the earlier addition. Those names are treated as members from the beginning of the table until `end`. The reconstructed index still has about 500 members on sample dates from 2016 onward; names with an unknown start are not a hidden second index.
- `sector` and `cik` on the current constituent table come from Wikipedia's GICS column. Removed companies usually have neither in that table.
- `sic_sectors.csv` fills the blank historical sectors from the SEC submissions `sic` field (https://data.sec.gov/submissions/ and https://www.sec.gov/include/ticker.txt). The sector name is this project's SIC-to-GICS-like map in `src/universe/sic.py`, not an official GICS assignment. Tickers with no CIK or an unmapped SIC stay blank and are counted.
- `yahoo_ticker` replaces `.` with `-` (for example `BRK.B` becomes `BRK-B`).

Raw SEC companyfacts JSON is cached under `data/edgar/` and is gitignored.
