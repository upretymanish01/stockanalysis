# S&P 500 membership cache

`sp500_membership.csv` is a point-in-time membership table.

- Fetched on **2026-11-30**.
- Current constituents: <https://en.wikipedia.org/wiki/List_of_S%26P_500_companies>
- Dated additions and removals: <https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500>
- `start` and `end` are inclusive calendar dates. An empty `end` means the name was still a member on the fetch date.
- `start_known` is false when the changes table records a removal but not the earlier addition. Those names are treated as members from the beginning of the table until `end`. The reconstructed index still has about 500 members on sample dates from 2016 onward; names with an unknown start are not a hidden second index.
- `sector` and `cik` come from the current constituent table. Removed companies usually have neither. They remain in this file and are excluded from the sector study for that reason.
- `yahoo_ticker` replaces `.` with `-` (for example `BRK.B` becomes `BRK-B`).

Raw SEC companyfacts JSON is cached under `data/edgar/` and is gitignored.
