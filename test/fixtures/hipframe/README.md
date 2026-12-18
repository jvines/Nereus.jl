# Hipparcos IAD fixtures

HIP 107122 original ESA 1997 IAD (`H107122-1997.html`): retrieved from
https://hipparcos-tools.cosmos.esa.int/cgi-bin/HIPcatalogueSearch.pl?hipiId=107122
on 2026-12-07; the full per-star record, including IH headers and IA10
FAST/NDAC correlations. Re-fetching during the revised implementation returned
the same record. Only accepted uppercase F/N rows are used.

`H107122-2007.d` is the HIP 107122 record from ESA's
`ResRec_JavaTool_2014` van Leeuwen re-reduction bundle, used by the existing
2007 loader. Kept locally so reduction tests require no network or bundle
extraction. These records contain measurements, not frame calibrations.
